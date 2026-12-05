// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_CPP_LAYOUT_ANALYSIS_H
#define CIRCT_CPP_LAYOUT_ANALYSIS_H
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "mlir/IR/BuiltinOps.h"
#include <set>

namespace circt::ExportCpp {
struct LayoutField {
  std::string path;
  firrtl::FIRRTLBaseType type;
  unsigned offset, width;
  std::set<unsigned> reads, writes, computes;
  bool indexed = false;
  bool uncertain = false;
};
struct LayoutAnalysis {
  firrtl::FIRRTLBaseType entry;
  std::string name;
  llvm::SmallVector<LayoutField> fields;
};
mlir::FailureOr<LayoutAnalysis> analyzeCppLayout(mlir::ModuleOp module);
} // namespace circt::ExportCpp
#endif
