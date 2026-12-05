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
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

namespace circt {
namespace ExportCpp {

/// Emit a self-contained C++17 function for a single, pure, scalar HW module.
/// The supported integer width is 1 through 64 bits for ports and
/// intermediates.
mlir::LogicalResult exportCpp(mlir::ModuleOp module, llvm::raw_ostream &os);

/// Preserve the Entry type in IR and introduce its packed compatibility port
/// before standard FIRRTL lowering. No external layout description is needed.
mlir::LogicalResult prepareCppEntry(mlir::ModuleOp module);
mlir::LogicalResult
getCppEntryWidths(mlir::ModuleOp module,
                  llvm::SmallVectorImpl<unsigned> &fieldWidths);

/// Validate a complete, versioned layout for the first scalar input. Field IDs
/// follow the leaf order; offsets describe only the packed compatibility ABI.
mlir::LogicalResult
parseCppEntryLayout(mlir::ModuleOp module, llvm::StringRef text,
                    llvm::SmallVectorImpl<unsigned> &fieldWidths);

/// Emit a callable that reads fields from columns.field<FieldID>(index).
mlir::LogicalResult exportCppColumns(mlir::ModuleOp module,
                                     llvm::raw_ostream &os,
                                     llvm::ArrayRef<unsigned> fieldWidths);

/// Emit a predicate and a capacity-independent, versioned bitmap execution
/// plan. The caller identifies the Entry port and eligible one-bit layout
/// offsets.
mlir::LogicalResult
exportCppPredicate(mlir::ModuleOp module, llvm::raw_ostream &os,
                   llvm::raw_ostream &planOS, unsigned entryInput,
                   llvm::ArrayRef<unsigned> fieldBits,
                   llvm::ArrayRef<unsigned> columnWidths = {},
                   llvm::StringRef layoutText = "");

} // namespace ExportCpp
} // namespace circt

#endif // CIRCT_TARGET_EXPORTCPP_H
