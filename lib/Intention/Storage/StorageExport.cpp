// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Emitter.h"
#include "IntentionAnalysis.h"
#include "IntentionIR.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Target/ExportCpp.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/ToolOutputFile.h"
#include <limits>
#include <set>
#include <tuple>

using namespace circt;
using namespace circt::ExportCpp;
using namespace llvm;
using namespace mlir;

static Expected<std::vector<IntentionBridge>>
prepareIntentionInterfaces(const IntentionIR &storage);

LogicalResult ExportCpp::exportStorageCallbackImpl(ModuleOp module,
                                                   raw_ostream &os) {
  auto entry = getCppEntry(module);
  if (failed(entry))
    return failure();
  std::string generatedCode;
  raw_string_ostream generatedOS(generatedCode);
  if (failed(ExportCpp::exportCpp(module, generatedOS)))
    return failure();
  if (!entry->fields.empty() &&
      failed(emitStorageColumnsFunction(module, *entry, generatedOS)))
    return failure();
  os << generatedOS.str();
  return success();
}

LogicalResult ExportCpp::exportCppLayout(ModuleOp module,
                                         llvm::raw_ostream &os) {
  auto analysis = analyzeIntention(module);
  if (failed(analysis))
    return failure();
  return emitStorageLayout(analysis->entry, analysis->name,
                           planPhysicalLayout(*analysis), os);
}

static Expected<std::map<std::string, std::string>>
compileIntentionIR(ArrayRef<IntentionIR> models, IntentionCompiler compile,
                   ModuleOp design, bool batchReads) {
  std::map<std::string, std::string> files;
  std::map<uint64_t, const CapturedFunction *> functions;
  std::set<uint64_t> predicates;
  std::vector<std::vector<IntentionBridge>> interfaces;
  for (auto &s : models) {
    auto prepared = prepareIntentionInterfaces(s);
    if (!prepared)
      return prepared.takeError();
    for (auto &bridge : *prepared)
      files[bridge.name + ".sv"] = emitIntentionBridge(bridge, bridge.name);
    interfaces.push_back(std::move(*prepared));
    for (auto &op : s.operations)
      if (op.kind == "CamWriteOp" || op.kind == "CamQueryOp")
        predicates.insert(op.function);
    for (auto &f : s.functions)
      functions.emplace(f.id, &f);
    auto analysis = analyzeIntention(s);
    if (failed(analysis))
      return createStringError(inconvertibleErrorCode(),
                               "Storage analysis failed");
    std::string layout;
    raw_string_ostream layoutOS(layout);
    if (failed(emitStorageLayout(analysis->entry, analysis->name,
                                 planPhysicalLayout(*analysis), layoutOS)))
      return createStringError(inconvertibleErrorCode(),
                               "Storage layout emission failed");
    files["storage_layout_" + std::to_string(s.id) + ".hpp"] =
        std::move(layout);
  }
  if (design &&
      failed(composeIntention(design, models, interfaces, batchReads)))
    return createStringError(inconvertibleErrorCode(),
                             "Storage circuit composition failed");
  for (auto &item : functions) {
    auto &f = *item.second;
    auto predicate = predicates.count(f.id);
    auto source = compile(*f.ir, predicate ? IntentionCompileKind::Predicate
                                           : IntentionCompileKind::Function);
    if (!source)
      return source.takeError();
    auto path = "storage_functions/function_" + std::to_string(f.id) + ".hpp";
    files[path] = std::move(*source);
  }
  if (!functions.empty())
    files["storage_functions.hpp"] =
        intentionFunctionBindings(functions, predicates);
  files["storage_dpi.cpp"] = intentionExecutionCpp(models, interfaces);
  std::string runtime;
  raw_string_ostream runtimeStream(runtime);
  emitIntentionRuntime(runtimeStream);
  files["storage.hpp"] = std::move(runtime);
  return std::move(files);
}

Expected<IntentionArtifacts> circt::ExportCpp::compileCppStorage(
    ModuleOp module, StringRef sourceDirectory, IntentionCompiler compile,
    IntentionImporter import, ModuleOp design, bool batchReads) {
  if (failed(verify(module)))
    return createStringError(inconvertibleErrorCode(), "invalid Intention IR");
  std::map<std::string, std::string> files;
  auto bridges = module.getOps<intention::BridgeOp>();
  if (!bridges.empty()) {
    if (design)
      return createStringError(
          inconvertibleErrorCode(),
          "Storage composition requires Storage contracts");
    if (!llvm::hasSingleElement(bridges) ||
        module.getBody()->getOperations().size() != 1)
      return createStringError(inconvertibleErrorCode(),
                               "a bridge request must be the only operation");
    auto request = *bridges.begin();
    auto bridge = readIntentionBridge(request);
    if (!bridge)
      return bridge.takeError();
    files[bridge->name + ".sv"] = emitIntentionBridge(*bridge, bridge->name);
    OpBuilder builder(module.getContext());
    request->setAttr("name", builder.getStringAttr(bridge->name));
    request->setAttr("words", builder.getI64IntegerAttr(bridge->packing.words));
    SmallVector<int64_t> widths, offsets;
    for (auto field : bridge->packing.fields) {
      widths.push_back(field.width);
      offsets.push_back(field.offset);
    }
    request->setAttr("field_widths", builder.getDenseI64ArrayAttr(widths));
    request->setAttr("field_offsets", builder.getDenseI64ArrayAttr(offsets));
    request->setAttrs(builder.getDictionaryAttr(
        {builder.getNamedAttr("kind", request.getKindAttr()),
         builder.getNamedAttr("storage", request.getStorageAttr()),
         builder.getNamedAttr("name", request->getAttr("name")),
         builder.getNamedAttr("words", request->getAttr("words")),
         builder.getNamedAttr("field_widths", request->getAttr("field_widths")),
         builder.getNamedAttr("field_offsets",
                              request->getAttr("field_offsets"))}));
    raw_string_ostream stream(files["bridge.mlir"]);
    module.print(stream, OpPrintingFlags().enableDebugInfo());
  } else {
    for (auto &op : *module.getBody())
      if (!isa<intention::StorageOp>(op)) {
        op.emitError("expected captured Intention Storage contract");
        return createStringError(inconvertibleErrorCode(),
                                 "invalid Storage compilation input");
      }
    if (failed(resolveIntentionBodies(module, sourceDirectory, import)))
      return createStringError(inconvertibleErrorCode(),
                               "Storage callback import failed");
    auto models = readIntentionIR(module);
    if (!models)
      return models.takeError();
    auto compiled = compileIntentionIR(*models, compile, design, batchReads);
    if (!compiled)
      return compiled.takeError();
    files = std::move(*compiled);
    raw_string_ostream stream(files["intention.mlir"]);
    module.print(stream, OpPrintingFlags().enableDebugInfo());
  }
  return files;
}

LogicalResult circt::ExportCpp::exportCppStorage(ModuleOp module,
                                                 StringRef directory,
                                                 StringRef sourceDirectory,
                                                 IntentionCompiler compile,
                                                 IntentionImporter import) {
  if (directory.empty())
    return module.emitError("Storage compilation requires --cpp-storage-dir");
  auto files = compileCppStorage(module, sourceDirectory, compile, import);
  if (!files)
    return module.emitError(toString(files.takeError()));
  return intention::writeIntentionArtifacts(module, directory, *files);
}

static std::vector<IntentionPort>
intentionCyclePorts(const IntentionIR &storage) {
  std::vector<IntentionPort> ports{{"reset", 1}};
  unsigned index = 0;
  for (auto &op : storage.operations)
    if (op.kind == "WriteOp" || op.kind == "WriteFieldOp") {
      auto suffix = std::to_string(index++);
      ports.push_back({"guard_" + suffix, 1});
      ports.push_back({"index_" + suffix, storage.values.at(op.index).width});
      ports.push_back({"value_" + suffix, storage.values.at(op.value).width});
    }
  for (auto &op : storage.operations) {
    auto suffix = std::to_string(op.id);
    if (op.kind == "UpdateOp" || op.kind == "UpdateFieldOp" ||
        op.kind == "CamWriteOp")
      ports.push_back({"function_guard_" + suffix, 1});
    if (op.kind == "CamWriteOp" || op.kind == "UpdateOp" ||
        op.kind == "UpdateFieldOp") {
      for (unsigned i = 0; i < op.parameters.size(); ++i)
        ports.push_back(
            {"function_parameter_" + suffix + "_" + std::to_string(i),
             storage.values.at(op.parameters[i]).width});
      if (op.kind == "CamWriteOp")
        ports.push_back(
            {"function_value_" + suffix, storage.values.at(op.value).width});
    }
  }
  return orderCyclePorts(std::move(ports));
}

static Expected<std::vector<IntentionBridge>>
prepareIntentionInterfaces(const IntentionIR &storage) {
  std::vector<IntentionBridge> requests;
  std::vector<int64_t> reads;
  for (auto &op : storage.operations) {
    IntentionBridge bridge;
    bridge.storage = storage.id;
    bridge.op = op.id;
    if (op.kind == "ReadOp" || op.kind == "ReadFieldOp") {
      if (reads.size() == unsigned(std::numeric_limits<int>::max()))
        return createStringError(inconvertibleErrorCode(),
                                 "Storage read batch count overflow");
      bridge.kind = op.kind == "ReadOp" ? "read" : "read_field";
      bridge.width = intentionMember(storage.entry, op.path).width;
      reads.push_back(bridge.width);
    } else if (op.kind == "ForeachOp" || op.kind == "ForeachFieldOp" ||
               op.kind == "CamQueryOp") {
      bridge.kind = "query";
      bridge.function = op.function;
      bridge.overflow = op.query == "ReadMatches";
      for (auto id : op.parameters)
        bridge.parameters.push_back(storage.values.at(id).width);
      for (auto id : op.results)
        bridge.results.push_back(storage.values.at(id).width);
    } else
      continue;
    requests.push_back(std::move(bridge));
  }
  if (!reads.empty()) {
    IntentionBridge bridge;
    bridge.storage = storage.id;
    bridge.kind = "batch";
    bridge.count = reads.size();
    bridge.width = storage.entry.width;
    bridge.results = std::move(reads);
    requests.push_back(std::move(bridge));
  }
  IntentionBridge cycle;
  cycle.storage = storage.id;
  cycle.kind = "cycle";
  cycle.ports = intentionCyclePorts(storage);
  if (storage.initialized)
    cycle.guards.push_back("reset");
  unsigned write = 0;
  for (auto &op : storage.operations)
    if (op.kind == "WriteOp" || op.kind == "WriteFieldOp")
      cycle.guards.push_back("guard_" + std::to_string(write++));
  for (auto &op : storage.operations)
    if (op.kind == "UpdateOp" || op.kind == "UpdateFieldOp" ||
        op.kind == "CamWriteOp")
      cycle.guards.push_back("function_guard_" + std::to_string(op.id));
  requests.push_back(std::move(cycle));
  for (auto &bridge : requests) {
    auto prepared = prepareIntentionBridge(std::move(bridge));
    if (!prepared)
      return prepared.takeError();
    bridge = std::move(*prepared);
  }
  return requests;
}
