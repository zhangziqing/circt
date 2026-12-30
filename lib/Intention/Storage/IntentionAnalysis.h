// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_INTENTION_ANALYSIS_H
#define CIRCT_EXPORTCPP_INTENTION_ANALYSIS_H
#include "Entry.h"
#include "llvm/ADT/DenseMap.h"
#include <optional>
#include <set>

namespace circt::ExportCpp {
// Only complete representable conjunctive factors may be discharged.
class PredicateAnalysis {
public:
  PredicateAnalysis(mlir::Value entry, const EntryLayout &schema);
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
struct IntentionAnalysis {
  EntryLayout entry;
  std::string name;
  llvm::SmallVector<FieldAccess> accesses;
};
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
int64_t intentionCost(llvm::ArrayRef<unsigned> group,
                      const IntentionAnalysis &analysis);
struct StorageModel;
mlir::FailureOr<IntentionAnalysis> analyzeIntention(mlir::ModuleOp module);
mlir::FailureOr<IntentionAnalysis>
analyzeIntention(const StorageModel &storage);
PhysicalLayout planPhysicalLayout(const IntentionAnalysis &analysis);
} // namespace circt::ExportCpp
#endif
