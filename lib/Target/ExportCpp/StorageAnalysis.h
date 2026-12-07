// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_STORAGE_ANALYSIS_H
#define CIRCT_EXPORTCPP_STORAGE_ANALYSIS_H
#include "Entry.h"
#include "llvm/ADT/DenseMap.h"
#include <optional>
#include <set>

namespace circt::ExportCpp {
// Only complete representable conjunctive factors may be discharged.
class PredicateAnalysis {
public:
  PredicateAnalysis(mlir::Value entry, const EntrySchema &schema);
  bool dependsOnEntry(mlir::Value value);
  std::optional<unsigned> entryBit(mlir::Value value, unsigned bit = 0);
  bool representable(mlir::Value value);
  void collect(mlir::Value value);
  llvm::SmallVector<mlir::Value> factors;

protected:
  std::set<unsigned> eligibleBits;

private:
  mlir::Value entry;
  llvm::DenseMap<mlir::Value, bool> dependencies;
};

struct FieldAccess {
  std::set<unsigned> reads, writes, computes;
  bool uncertain = false;
};
struct StorageAnalysis {
  EntrySchema entry;
  std::string name;
  llvm::SmallVector<FieldAccess> accesses;
};
int64_t storageCost(llvm::ArrayRef<unsigned> group,
                    const StorageAnalysis &analysis);
struct StorageDescriptor;
mlir::FailureOr<StorageAnalysis> analyzeStorage(mlir::ModuleOp module);
mlir::FailureOr<StorageAnalysis>
analyzeStorage(const StorageDescriptor &storage);
} // namespace circt::ExportCpp
#endif
