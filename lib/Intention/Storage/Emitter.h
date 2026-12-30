// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_EMITTER_H
#define CIRCT_EXPORTCPP_EMITTER_H

#include "IntentionAnalysis.h"
#include "IntentionIR.h"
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

struct IntentionPort {
  std::string name;
  unsigned width;
  bool output = false;
  std::string source{};
  unsigned offset = 0, bits = 0;
};
struct IntentionResultField {
  unsigned width, offset;
};
struct IntentionResultPacking {
  std::vector<IntentionResultField> fields;
  unsigned words = 0;
  explicit IntentionResultPacking(llvm::ArrayRef<unsigned> widths = {});
};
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
std::string intentionCppArguments(llvm::ArrayRef<IntentionPort> ports);
std::string intentionCppAliases(llvm::ArrayRef<IntentionPort> ports,
                                llvm::ArrayRef<IntentionPort> arguments);

std::string intentionQueryCpp(const IntentionIR &storage,
                              const IntentionOperation &operation,
                              const IntentionBridge &bridge);
std::string
intentionExecutionCpp(llvm::ArrayRef<IntentionIR> models,
                      llvm::ArrayRef<std::vector<IntentionBridge>> interfaces);

void emitIntentionRuntime(llvm::raw_ostream &os);
std::string intentionFunctionBindings(
    const std::map<uint64_t, const IntentionFunction *> &functions,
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
mlir::LogicalResult writeCppStorage(mlir::ModuleOp module,
                                    llvm::StringRef directory,
                                    const IntentionArtifacts &files);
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
