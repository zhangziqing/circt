// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_EMITTER_H
#define CIRCT_EXPORTCPP_EMITTER_H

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

struct IntentionAnalysis;

struct LayoutGroup {
  llvm::SmallVector<unsigned> fields;
  unsigned width;
  int64_t cost;
};

/// Physical decisions computed once, before C++ emission.
struct PhysicalLayout {
  llvm::SmallVector<LayoutGroup> groups;
  llvm::SmallVector<unsigned> groupOf, shifts;
};

PhysicalLayout planPhysicalLayout(const IntentionAnalysis &analysis);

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
void emitBitsRuntime(llvm::raw_ostream &os);
mlir::LogicalResult emitFunction(mlir::ModuleOp module, llvm::raw_ostream &os,
                                 const EntryLayout *entry = nullptr);
mlir::LogicalResult emitFunction(hw::HWModuleOp module, llvm::raw_ostream &os,
                                 const EntryLayout *entry = nullptr);
mlir::LogicalResult emitIntention(const EntryLayout &entry,
                                  llvm::StringRef name,
                                  const PhysicalLayout &layout,
                                  llvm::raw_ostream &os);
} // namespace circt::ExportCpp
#endif
