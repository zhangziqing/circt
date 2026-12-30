//===- CallbackEmitter.h - Pure HW/Comb to C++17 emitter --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_TARGET_EXPORTCPP_CALLBACKEMITTER_H
#define CIRCT_TARGET_EXPORTCPP_CALLBACKEMITTER_H

#include "circt/Target/ExportCpp.h"

namespace circt::ExportCpp {

/// Emit a pure C++17 function (or customized callable via \p arg0Hook) for a
/// single `hw.module`.
mlir::LogicalResult
emitCallbackFunction(hw::HWModuleOp module, llvm::raw_ostream &os,
                     const CallbackArg0Hook *arg0Hook = nullptr);

/// Validate \p module contains one `hw.module` and emit its C++17 function.
mlir::LogicalResult
emitCallbackFunction(mlir::ModuleOp module, llvm::raw_ostream &os,
                     const CallbackArg0Hook *arg0Hook = nullptr);

} // namespace circt::ExportCpp

#endif // CIRCT_TARGET_EXPORTCPP_CALLBACKEMITTER_H
