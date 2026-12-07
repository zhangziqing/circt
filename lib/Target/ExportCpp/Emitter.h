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

struct StoragePort {
  std::string name;
  unsigned width;
  bool output = false;
  std::string source{};
  unsigned offset = 0, bits = 0;
};
struct StorageResultField {
  unsigned width, offset;
};
struct StorageResultPacking {
  std::vector<StorageResultField> fields;
  unsigned words = 0;
  explicit StorageResultPacking(llvm::ArrayRef<unsigned> widths = {});
};
struct StorageBridge {
  std::string kind, name, symbol;
  StorageResultPacking packing;
  std::vector<StoragePort> arguments;
  int64_t storage = 0, op = 0, function = 0;
  int64_t width = 0, count = 0;
  bool overflow = false;
  std::vector<int64_t> parameters, results;
  std::vector<StoragePort> ports;
  std::vector<std::string> guards;
};

std::string emitStorageBridge(const StorageBridge &bridge,
                              llvm::StringRef name);
std::string storageCppArguments(llvm::ArrayRef<StoragePort> ports);
std::string storageCppAliases(llvm::ArrayRef<StoragePort> ports,
                              llvm::ArrayRef<StoragePort> arguments);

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

std::string storageQueryCpp(const IntentionIR &storage,
                            const IntentionOperation &operation,
                            const StorageBridge &bridge);
std::string
storageExecutionCpp(llvm::ArrayRef<IntentionIR> models,
                    llvm::ArrayRef<std::vector<StorageBridge>> interfaces);

void emitStorageRuntime(llvm::raw_ostream &os);
std::string storageFunctionBindings(
    const std::map<uint64_t, const IntentionFunction *> &functions,
    const std::set<uint64_t> &predicates);
void emitBitsRuntime(llvm::raw_ostream &os);
mlir::LogicalResult emitFunction(mlir::ModuleOp module, llvm::raw_ostream &os,
                                 const EntryLayout *entry = nullptr);
mlir::LogicalResult emitFunction(hw::HWModuleOp module, llvm::raw_ostream &os,
                                 const EntryLayout *entry = nullptr);
mlir::LogicalResult emitStorage(const EntryLayout &entry, llvm::StringRef name,
                                const PhysicalLayout &layout,
                                llvm::raw_ostream &os);
} // namespace circt::ExportCpp
#endif
