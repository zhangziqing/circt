//===- StorageExport.cpp - Storage compilation and export orchestration ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Storage/StorageInternals.h"
#include "circt/Target/ExportCpp.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace circt;
using namespace circt::intention;
using namespace llvm;
using namespace mlir;

LogicalResult circt::intention::exportStorageCallbackImpl(ModuleOp module,
                                                          raw_ostream &os) {
  auto entry = getStorageEntry(module);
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

LogicalResult circt::intention::exportStorageLayoutImpl(ModuleOp module,
                                                        raw_ostream &os) {
  auto analysis = analyzeStorage(module);
  if (failed(analysis))
    return failure();
  return emitStorageLayout(analysis->entry, analysis->name,
                           planStoragePhysicalLayout(*analysis), os);
}

static Expected<IntentionArtifacts>
compileStorageModels(ArrayRef<StorageModel> models, IntentionCompiler compile,
                     ModuleOp design, bool batchReads) {
  IntentionArtifacts files;
  std::map<uint64_t, const CapturedFunction *> functions;
  std::set<uint64_t> predicates;
  std::vector<std::vector<StorageBridge>> interfaces;
  for (const auto &s : models) {
    auto prepared = prepareStorageInterfaces(s);
    if (!prepared)
      return prepared.takeError();
    for (const auto &bridge : *prepared)
      files[bridge.name + ".sv"] = emitStorageBridgeSV(bridge, bridge.name);
    interfaces.push_back(std::move(*prepared));
    for (const auto &op : s.operations)
      if (op.kind == StorageOpKind::CamWrite ||
          op.kind == StorageOpKind::CamQuery)
        predicates.insert(op.function);
    for (const auto &f : s.functions)
      functions.emplace(f.id, &f);
    auto analysis = analyzeStorage(s);
    if (failed(analysis))
      return createStringError(inconvertibleErrorCode(),
                               "Storage analysis failed");
    std::string layout;
    raw_string_ostream layoutOS(layout);
    if (failed(emitStorageLayout(analysis->entry, analysis->name,
                                 planStoragePhysicalLayout(*analysis),
                                 layoutOS)))
      return createStringError(inconvertibleErrorCode(),
                               "Storage layout emission failed");
    files["storage_layout_" + std::to_string(s.id) + ".hpp"] =
        std::move(layout);
  }
  if (design &&
      failed(composeStorageContracts(design, models, interfaces, batchReads)))
    return createStringError(inconvertibleErrorCode(),
                             "Storage circuit composition failed");
  for (const auto &item : functions) {
    const auto &f = *item.second;
    bool predicate = predicates.count(f.id);
    auto source = compile(*f.ir, predicate ? IntentionCompileKind::Predicate
                                           : IntentionCompileKind::Function);
    if (!source)
      return source.takeError();
    auto path = "storage_functions/function_" + std::to_string(f.id) + ".hpp";
    files[path] = std::move(*source);
  }
  if (!functions.empty())
    files["storage_functions.hpp"] =
        emitStorageFunctionBindings(functions, predicates);
  files["storage_dpi.cpp"] = emitStorageExecutionCpp(models, interfaces);
  std::string runtime;
  raw_string_ostream runtimeStream(runtime);
  emitStorageRuntime(runtimeStream);
  files["storage.hpp"] = std::move(runtime);
  return std::move(files);
}

Expected<IntentionArtifacts> circt::intention::compileStorageContracts(
    ModuleOp module, StringRef sourceDirectory, IntentionCompiler compile,
    IntentionImporter import, ModuleOp design, bool batchReads) {
  if (failed(verify(module)))
    return createStringError(inconvertibleErrorCode(), "invalid Intention IR");
  IntentionArtifacts files;
  auto bridges = module.getOps<BridgeOp>();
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
    auto bridge = readStorageBridge(request);
    if (!bridge)
      return bridge.takeError();
    files[bridge->name + ".sv"] = emitStorageBridgeSV(*bridge, bridge->name);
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
      if (!isa<StorageOp>(op)) {
        op.emitError("expected captured Intention Storage contract");
        return createStringError(inconvertibleErrorCode(),
                                 "invalid Storage compilation input");
      }
    if (failed(resolveIntentionBodies(module, sourceDirectory, import)))
      return createStringError(inconvertibleErrorCode(),
                               "Storage callback import failed");
    auto models = readStorageModels(module);
    if (!models)
      return models.takeError();
    auto compiled = compileStorageModels(*models, compile, design, batchReads);
    if (!compiled)
      return compiled.takeError();
    files = std::move(*compiled);
    raw_string_ostream stream(files["intention.mlir"]);
    module.print(stream, OpPrintingFlags().enableDebugInfo());
  }
  return files;
}

LogicalResult circt::intention::exportStorageContracts(
    ModuleOp module, StringRef directory, StringRef sourceDirectory,
    IntentionCompiler compile, IntentionImporter import) {
  if (directory.empty())
    return module.emitError("Storage compilation requires --cpp-storage-dir");
  auto files = compileStorageContracts(module, sourceDirectory, compile, import);
  if (!files)
    return module.emitError(toString(files.takeError()));
  return writeIntentionArtifacts(module, directory, *files);
}
