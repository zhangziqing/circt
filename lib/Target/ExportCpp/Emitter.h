// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_EMITTER_H
#define CIRCT_EXPORTCPP_EMITTER_H

#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

namespace circt::ExportCpp {
struct EntrySchema;
struct LayoutPlan;

mlir::LogicalResult emitStorage(const EntrySchema &entry, llvm::StringRef name,
                                const LayoutPlan &layout,
                                llvm::raw_ostream &os);
} // namespace circt::ExportCpp
#endif
