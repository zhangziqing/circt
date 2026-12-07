// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_STORAGE_ANALYSIS_H
#define CIRCT_EXPORTCPP_STORAGE_ANALYSIS_H
#include "Entry.h"
#include <set>

namespace circt::ExportCpp {
struct FieldAccess {
  std::set<unsigned> reads, writes, computes;
  bool uncertain = false;
};
struct StorageAnalysis {
  EntrySchema entry;
  std::string name;
  llvm::SmallVector<FieldAccess> accesses;
};
int64_t storageCost(llvm::ArrayRef<unsigned> group, const StorageAnalysis &analysis);
mlir::FailureOr<StorageAnalysis> analyzeStorage(mlir::ModuleOp module);
} // namespace circt::ExportCpp
#endif
