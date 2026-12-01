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
#include "llvm/Support/raw_ostream.h"

namespace circt {
namespace ExportCpp {

/// Emit a self-contained C++17 function for a single, pure, scalar HW module.
/// The supported integer width is 1 through 64 bits for ports and intermediates.
mlir::LogicalResult exportCpp(mlir::ModuleOp module, llvm::raw_ostream &os);

} // namespace ExportCpp
} // namespace circt

#endif // CIRCT_TARGET_EXPORTCPP_H
