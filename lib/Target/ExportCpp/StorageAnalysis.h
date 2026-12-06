// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_STORAGE_ANALYSIS_H
#define CIRCT_EXPORTCPP_STORAGE_ANALYSIS_H
#include "Entry.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "mlir/IR/BuiltinOps.h"
#include <set>

namespace circt::ExportCpp {
struct FieldAccess {
  std::set<unsigned> reads, writes, computes;
  bool indexed = false;
  bool uncertain = false;
};
struct StorageAnalysis {
  EntrySchema entry;
  std::string name;
  llvm::SmallVector<FieldAccess> accesses;
};
mlir::FailureOr<StorageAnalysis> analyzeStorage(mlir::ModuleOp module);
} // namespace circt::ExportCpp
#endif
