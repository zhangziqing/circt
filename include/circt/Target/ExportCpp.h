//===- ExportCpp.h - Restricted C++ function emitter ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_TARGET_EXPORTCPP_H
#define CIRCT_TARGET_EXPORTCPP_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include "circt/Dialect/HW/HWOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

namespace circt {
namespace ExportCpp {

/// Emit a self-contained C++17 function for a single, pure, scalar HW module.
/// The supported integer width is 1 through 64 bits for ports and
/// intermediates.
mlir::LogicalResult exportCpp(mlir::ModuleOp module, llvm::raw_ostream &os);

/// Shared bit-vector runtime, also used by generated storage layouts.
void exportCppRuntime(llvm::raw_ostream &os);
mlir::LogicalResult exportCppLayout(mlir::ModuleOp module, llvm::raw_ostream &os);
mlir::LogicalResult exportCppBits(hw::HWModuleOp module, llvm::raw_ostream &os,
                                 llvm::ArrayRef<unsigned> fields = {});

/// Preserve the Entry type in IR and introduce its packed compatibility port
/// before standard FIRRTL lowering. No external layout description is needed.
mlir::LogicalResult prepareCppEntry(mlir::ModuleOp module);
mlir::LogicalResult
getCppEntryWidths(mlir::ModuleOp module,
                  llvm::SmallVectorImpl<unsigned> &fieldWidths);

/// Emit a callable that reads fields from columns.field<FieldID>(index).
mlir::LogicalResult exportCppColumns(mlir::ModuleOp module,
                                     llvm::raw_ostream &os,
                                     llvm::ArrayRef<unsigned> fieldWidths);

/// Emit a predicate callable. Candidate filtering and full-scan fallback are
/// selected by generated C++, not by a metadata protocol with the frontend.
mlir::LogicalResult exportCppPredicate(mlir::ModuleOp module,
                                       llvm::raw_ostream &os,
                                       llvm::ArrayRef<unsigned> columnWidths,
                                       bool disableFilter = false);

} // namespace ExportCpp
} // namespace circt

#endif // CIRCT_TARGET_EXPORTCPP_H
