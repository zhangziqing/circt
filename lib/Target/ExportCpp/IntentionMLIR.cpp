// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "IntentionIR.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/Intention/IntentionOps.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"

using namespace circt;
using namespace circt::ExportCpp;
using namespace mlir;
using llvm::Expected;
using llvm::StringRef;

static EntryLayout layout(Type type) {
  auto value = EntryLayout::get(type);
  assert(succeeded(value) && "verified Intention logical type");
  return std::move(*value);
}
unsigned ExportCpp::intentionWidth(Value value) {
  return *firrtl::getBitWidth(cast<firrtl::FIRRTLBaseType>(value.getType()));
}
uint64_t IntentionOperation::getId() const {
  return operation->getAttrOfType<IntegerAttr>("id").getInt();
}
intention::FunctionOp IntentionOperation::getFunction() const {
  auto callee = operation->getAttrOfType<FlatSymbolRefAttr>("callee");
  if (!callee)
    return {};
  return cast<intention::FunctionOp>(
      SymbolTable::lookupSymbolIn(operation->getParentOp(), callee));
}
LogicalResult ExportCpp::resolveIntentionBodies(ModuleOp module,
                                                StringRef directory,
                                                IntentionImporter import) {
  auto result = module.walk([&](intention::FunctionOp function) {
    auto source = function.getSourceFile();
    if (!source)
      return WalkResult::advance();
    if (!function.getBody().front().empty()) {
      function.emitOpError("cannot specify source_file beside a FIRRTL body");
      return WalkResult::interrupt();
    }
    llvm::SmallString<256> path(*source);
    if (!llvm::sys::path::is_absolute(path)) {
      path = directory;
      llvm::sys::path::append(path, *source);
    }
    auto file = llvm::MemoryBuffer::getFile(path);
    if (!file) {
      function.emitOpError("cannot read callback source ")
          << path << ": " << file.getError().message();
      return WalkResult::interrupt();
    }
    auto imported = import((*file)->getBuffer());
    if (!imported)
      return WalkResult::interrupt();
    auto circuits = imported->getOps<firrtl::CircuitOp>();
    if (!llvm::hasSingleElement(circuits) ||
        imported->getBody()->getOperations().size() != 1) {
      function.emitOpError(
          "callback source must contain exactly one FIRRTL circuit");
      return WalkResult::interrupt();
    }
    (*circuits.begin())
        ->moveBefore(&function.getBody().front(),
                     function.getBody().front().end());
    function->removeAttr("source_file");
    return WalkResult::advance();
  });
  return result.wasInterrupted() ? failure() : verify(module);
}

Expected<std::vector<IntentionIR>> ExportCpp::readIntentionIR(ModuleOp module) {
  if (failed(verify(module)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "invalid Intention IR");
  std::vector<IntentionIR> models;
  llvm::DenseSet<uint64_t> ids;
  for (auto storage : module.getOps<intention::StorageOp>()) {
    if (!ids.insert(storage.getId()).second) {
      storage.emitOpError("duplicate Storage identity");
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "duplicate Storage identity");
    }
    IntentionIR model;
    model.operation = storage;
    model.id = storage.getId();
    model.entries = storage.getEntries();
    model.initialized = storage.getInitialized();
    model.entry = layout(storage.getEntry());
    for (auto item : llvm::enumerate(storage.getInitial()))
      for (auto attr : cast<ArrayAttr>(item.value())) {
        auto field = cast<DictionaryAttr>(attr);
        auto member = intentionMember(model.entry, field.getAs<ArrayAttr>("path"));
        llvm::SmallString<64> decimal;
        field.getAs<IntegerAttr>("value").getValue().toStringUnsigned(decimal);
        model.resets.push_back(
            {unsigned(item.index()), member, decimal.str().str()});
      }
    for (auto function :
         storage.getBody().front().getOps<intention::FunctionOp>()) {
      if (function.getBody().front().empty()) {
        function.emitOpError("unresolved callback source_file");
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                       "unresolved Storage callback");
      }
      IntentionFunction callback;
      callback.id = function.getId();
      callback.module = function.getModuleName().str();
      callback.ir = ModuleOp::create(function.getLoc());
      callback.ir->getBody()->push_back(
          function.getBody().front().front().clone());
      for (auto input : function.getInputs())
        callback.inputs.push_back(layout(cast<TypeAttr>(input).getValue()));
      callback.output = layout(function.getOutput());
      model.functions.push_back(std::move(callback));
    }
    for (auto &op : storage.getBody().front()) {
      if (isa<intention::FunctionOp>(op))
        continue;
      if (isa<intention::SignalOp, intention::ConstantOp>(op))
        continue;
      IntentionOperation operation;
      operation.operation = &op;
      operation.path = op.getAttrOfType<ArrayAttr>("field_path");
      auto operands = op.getOperands();
      if (isa<intention::WriteOp, intention::WriteFieldOp, intention::UpdateOp,
              intention::UpdateFieldOp, intention::CamWriteOp>(op)) {
        operands = operands.drop_front();
      }
      if (isa<intention::ReadOp, intention::ReadFieldOp, intention::WriteOp,
              intention::WriteFieldOp>(op)) {
        operation.index = operands.front();
        operands = operands.drop_front();
      }
      if (isa<intention::WriteOp, intention::WriteFieldOp,
              intention::CamWriteOp>(op)) {
        operation.value = operands.front();
        operands = operands.drop_front();
      }
      if (auto query = dyn_cast<intention::CamQueryOp>(op)) {
        if (query.getHasEnable())
          operands = operands.drop_front();
      }
      operation.parameters.append(operands.begin(), operands.end());
      model.operations.push_back(std::move(operation));
    }
    models.push_back(std::move(model));
  }
  std::map<uint64_t, const IntentionFunction *> functions;
  for (auto &model : models)
    for (auto &callback : model.functions) {
      auto [found, inserted] = functions.emplace(callback.id, &callback);
      bool compatible =
          inserted || (found->second->module == callback.module &&
                       found->second->output.type == callback.output.type &&
                       found->second->inputs.size() == callback.inputs.size());
      if (!inserted && compatible)
        for (auto [previous, current] :
             llvm::zip(found->second->inputs, callback.inputs))
          compatible &= previous.type == current.type;
      if (!inserted &&
          (!compatible || !OperationEquivalence::isEquivalentTo(
                              *found->second->ir, *callback.ir,
                              OperationEquivalence::IgnoreLocations))) {
        model.operation.emitOpError("conflicting global Storage function");
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                       "conflicting Storage callback");
      }
    }
  llvm::sort(models, [](auto &a, auto &b) { return a.id < b.id; });
  return models;
}
