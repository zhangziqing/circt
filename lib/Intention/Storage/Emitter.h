// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_EMITTER_H
#define CIRCT_EXPORTCPP_EMITTER_H

#include "IntentionAnalysis.h"
#include "IntentionIR.h"
#include "IntentionInternals.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include <set>

namespace mlir {
class ModuleOp;
}
namespace circt::hw {
class HWModuleOp;
}
namespace circt::ExportCpp {
using intention::CapturedFunction;
using intention::expandWidePorts;
using intention::formatCppDpiArguments;
using intention::formatCppWideAliases;
using intention::formatSvDpiArguments;
using intention::formatSvDpiValues;
using intention::IntentionPort;
using intention::IntentionResultField;
using intention::IntentionResultPacking;

struct IntentionBridge {
  std::string kind, name, symbol;
  IntentionResultPacking packing;
  std::vector<IntentionPort> arguments;
  int64_t storage = 0, op = 0, function = 0;
  int64_t width = 0, count = 0;
  bool overflow = false;
  std::vector<int64_t> parameters, results;
  std::vector<IntentionPort> ports;
  std::vector<std::string> guards;

  /// Return the logical SV module ports, including control and result ports.
  /// The DPI arguments separately describe their expanded C ABI.
  std::vector<IntentionPort> getModulePorts() const;
};

mlir::LogicalResult
composeIntention(mlir::ModuleOp design, llvm::ArrayRef<IntentionIR> models,
                 llvm::ArrayRef<std::vector<IntentionBridge>> interfaces,
                 bool batchReads);

std::string emitIntentionBridge(const IntentionBridge &bridge,
                                llvm::StringRef name);
llvm::Expected<IntentionBridge> readIntentionBridge(intention::BridgeOp request);
llvm::Expected<IntentionBridge> prepareIntentionBridge(IntentionBridge bridge);
std::vector<IntentionPort> orderCyclePorts(std::vector<IntentionPort> ports);

std::string intentionQueryCpp(const IntentionIR &storage,
                              const IntentionOperation &operation,
                              const IntentionBridge &bridge);
std::string
intentionExecutionCpp(llvm::ArrayRef<IntentionIR> models,
                      llvm::ArrayRef<std::vector<IntentionBridge>> interfaces);

void emitIntentionRuntime(llvm::raw_ostream &os);
std::string intentionFunctionBindings(
    const std::map<uint64_t, const CapturedFunction *> &functions,
    const std::set<uint64_t> &predicates);
mlir::LogicalResult emitStorageColumnsFunction(mlir::ModuleOp module,
                                               const EntryLayout &entry,
                                               llvm::raw_ostream &os);
mlir::LogicalResult emitStorageLayout(const EntryLayout &entry,
                                      llvm::StringRef name,
                                      const PhysicalLayout &layout,
                                      llvm::raw_ostream &os);

llvm::Expected<IntentionArtifacts>
compileCppStorage(mlir::ModuleOp module, llvm::StringRef sourceDirectory,
                  IntentionCompiler compile, IntentionImporter import,
                  mlir::ModuleOp design = {}, bool batchReads = false);
mlir::LogicalResult exportCppStorage(mlir::ModuleOp module,
                                     llvm::StringRef directory,
                                     llvm::StringRef sourceDirectory,
                                     IntentionCompiler compile,
                                     IntentionImporter import);
mlir::LogicalResult exportCppLayout(mlir::ModuleOp module,
                                    llvm::raw_ostream &os);
mlir::LogicalResult prepareCppEntry(mlir::ModuleOp module);
mlir::LogicalResult exportStorageCallbackImpl(mlir::ModuleOp module,
                                              llvm::raw_ostream &os);
mlir::LogicalResult exportCppPredicate(mlir::ModuleOp module,
                                       llvm::raw_ostream &os,
                                       bool disableFilter = false);
} // namespace circt::ExportCpp
#endif
