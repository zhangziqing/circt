// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_EMITTER_H
#define CIRCT_EXPORTCPP_EMITTER_H

#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
class ModuleOp;
}
namespace circt::hw {
class HWModuleOp;
}
namespace circt::ExportCpp {
struct EntrySchema;
struct LayoutPlan;

void emitBitsRuntime(llvm::raw_ostream &os);
mlir::LogicalResult emitFunction(mlir::ModuleOp module, llvm::raw_ostream &os,
                                const EntrySchema *entry = nullptr);
mlir::LogicalResult emitFunction(hw::HWModuleOp module, llvm::raw_ostream &os,
                                const EntrySchema *entry = nullptr);
mlir::LogicalResult emitNativeFunction(hw::HWModuleOp module,
                                      llvm::raw_ostream &os,
                                      const EntrySchema *entry);

mlir::LogicalResult emitStorage(const EntrySchema &entry, llvm::StringRef name,
                               const LayoutPlan &layout,
                               llvm::raw_ostream &os);
} // namespace circt::ExportCpp
#endif
