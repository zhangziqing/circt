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
static std::string fieldPath(ArrayAttr path) {
  std::string result;
  if (path)
    for (auto step : path) {
      if (auto name = dyn_cast<StringAttr>(step))
        result += "." + name.getValue().str();
      else
        result +=
            "[" +
            std::to_string(cast<IntegerAttr>(step).getValue().getZExtValue()) +
            "]";
    }
  return result;
}
static uint64_t identity(Value value) {
  auto id = intention::getValueId(value);
  assert(id && "verified Intention value identity");
  return *id;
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
        auto member = intentionMember(
            model.entry, fieldPath(field.getAs<ArrayAttr>("path")));
        llvm::SmallString<64> decimal;
        field.getAs<IntegerAttr>("value").getValue().toStringUnsigned(decimal);
        model.resets.push_back(
            {unsigned(item.index()), member, decimal.str().str()});
      }
    for (auto function :
         storage.getBody().front().getOps<intention::FunctionOp>()) {
      auto callback = readCapturedFunction(function);
      if (!callback)
        return callback.takeError();
      model.functions.push_back(std::move(*callback));
    }
    for (auto &op : storage.getBody().front()) {
      if (isa<intention::FunctionOp>(op))
        continue;
      for (auto value : op.getResults())
        model.values.emplace(identity(value), layout(value.getType()));
      if (isa<intention::SignalOp, intention::ConstantOp>(op))
        continue;
      IntentionOperation operation;
      operation.id = op.getAttrOfType<IntegerAttr>("id").getInt();
      operation.path = fieldPath(op.getAttrOfType<ArrayAttr>("field_path"));
      auto operands = op.getOperands();
      if (isa<intention::ReadOp>(op))
        operation.kind = "ReadOp";
      if (isa<intention::ReadFieldOp>(op))
        operation.kind = "ReadFieldOp";
      if (isa<intention::WriteOp>(op))
        operation.kind = "WriteOp";
      if (isa<intention::WriteFieldOp>(op))
        operation.kind = "WriteFieldOp";
      if (isa<intention::UpdateOp>(op))
        operation.kind = "UpdateOp";
      if (isa<intention::UpdateFieldOp>(op))
        operation.kind = "UpdateFieldOp";
      if (isa<intention::ForeachOp>(op))
        operation.kind = "ForeachOp";
      if (isa<intention::ForeachFieldOp>(op))
        operation.kind = "ForeachFieldOp";
      if (isa<intention::CamWriteOp>(op))
        operation.kind = "CamWriteOp";
      if (isa<intention::CamQueryOp>(op))
        operation.kind = "CamQueryOp";
      if (isa<intention::WriteOp, intention::WriteFieldOp, intention::UpdateOp,
              intention::UpdateFieldOp, intention::CamWriteOp>(op)) {
        operation.guard = identity(operands.front());
        operands = operands.drop_front();
      }
      if (isa<intention::ReadOp, intention::ReadFieldOp, intention::WriteOp,
              intention::WriteFieldOp>(op)) {
        operation.index = identity(operands.front());
        operands = operands.drop_front();
      }
      if (isa<intention::WriteOp, intention::WriteFieldOp,
              intention::CamWriteOp>(op)) {
        operation.value = identity(operands.front());
        operands = operands.drop_front();
      }
      if (auto callee = op.getAttrOfType<FlatSymbolRefAttr>("callee")) {
        auto callback = cast<intention::FunctionOp>(
            SymbolTable::lookupSymbolIn(storage, callee));
        operation.function = callback.getId();
      }
      if (auto query = dyn_cast<intention::CamQueryOp>(op)) {
        operation.query = query.getQuery().str();
        operation.maxHits = query.getMaxHits();
        if (query.getHasEnable())
          operands = operands.drop_front();
      }
      for (auto operand : operands)
        operation.parameters.push_back(identity(operand));
      for (auto result : op.getResults())
        operation.results.push_back(identity(result));
      model.operations.push_back(std::move(operation));
    }
    models.push_back(std::move(model));
  }
  std::map<uint64_t, const CapturedFunction *> functions;
  for (auto &model : models)
    for (auto &callback : model.functions) {
      auto [found, inserted] = functions.emplace(callback.id, &callback);
      if (!inserted && !isEquivalentCapturedFunction(*found->second, callback)) {
        model.operation.emitOpError("conflicting global Storage function");
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                       "conflicting Storage callback");
      }
    }
  llvm::sort(models, [](auto &a, auto &b) { return a.id < b.id; });
  return models;
}
