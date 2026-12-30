//===- StorageExport.cpp - Storage compilation and export orchestration ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Storage/StorageInternals.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Target/ExportCpp.h"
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

LogicalResult circt::intention::exportStorageCallback(ModuleOp module,
                                                      raw_ostream &os) {
  auto entry = getStorageEntry(module);
  if (failed(entry))
    return failure();
  auto function = ExportCpp::findSingleCppModule(module);
  if (failed(function))
    return failure();
  std::string generatedCode;
  raw_string_ostream generatedOS(generatedCode);
  if (failed(ExportCpp::exportCpp(*function, generatedOS)))
    return failure();
  if (!entry->fields.empty()) {
    auto &body = function->getBody().front();
    if (body.getNumArguments() == 0 ||
        entry->width !=
            cast<IntegerType>(body.getArgument(0).getType()).getWidth())
      return module.emitError(
          "column emission requires a complete Entry layout");
    if (failed(emitStorageColumnsFunction(*function, *entry, generatedOS)))
      return failure();
  }
  os << generatedOS.str();
  return success();
}

LogicalResult circt::intention::exportStorageLayout(ModuleOp module,
                                                    raw_ostream &os) {
  auto analysis = analyzeStorage(module);
  if (failed(analysis))
    return failure();
  emitStorageLayout(analysis->entry, analysis->name,
                    planStoragePhysicalLayout(*analysis), os);
  return success();
}

static FailureOr<IntentionArtifacts>
compileStorageModels(ArrayRef<StorageModel> models, IntentionCompiler compile,
                     ModuleOp design, bool batchReads) {
  IntentionArtifacts files;
  std::map<uint64_t, const CapturedFunction *> functions;
  std::set<uint64_t> predicates;
  std::vector<std::vector<StorageBridge>> interfaces;
  for (const auto &s : models) {
    auto prepared = prepareStorageInterfaces(s);
    if (failed(prepared))
      return failure();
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
      return failure();
    std::string layout;
    raw_string_ostream layoutOS(layout);
    emitStorageLayout(analysis->entry, analysis->name,
                      planStoragePhysicalLayout(*analysis), layoutOS);
    files["storage_layout_" + std::to_string(s.id) + ".hpp"] =
        std::move(layout);
  }
  if (design &&
      failed(composeStorageContracts(design, models, interfaces, batchReads)))
    return failure();
  for (const auto &item : functions) {
    const auto &f = *item.second;
    bool predicate = predicates.count(f.id);
    auto source = compile(*f.ir, predicate ? IntentionCompileKind::Predicate
                                           : IntentionCompileKind::Function);
    if (failed(source))
      return failure();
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
  return files;
}

FailureOr<IntentionArtifacts> circt::intention::compileStorageContracts(
    ModuleOp module, StringRef sourceDirectory, IntentionCompiler compile,
    IntentionImporter import, ModuleOp design, bool batchReads) {
  if (failed(verify(module)))
    return failure();
  for (auto &op : *module.getBody())
    if (!isa<StorageOp>(op))
      return op.emitError("expected captured Intention Storage contract");
  if (failed(resolveIntentionBodies(module, sourceDirectory, import)))
    return failure();
  auto models = readStorageModels(module);
  if (failed(models))
    return failure();
  auto compiled = compileStorageModels(*models, compile, design, batchReads);
  if (failed(compiled))
    return failure();
  IntentionArtifacts files = std::move(*compiled);
  raw_string_ostream stream(files["intention.mlir"]);
  module.print(stream, OpPrintingFlags().enableDebugInfo());
  return files;
}
