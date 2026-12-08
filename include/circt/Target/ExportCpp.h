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
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

namespace circt {
namespace ExportCpp {

/// Emit a self-contained C++17 function for a single, pure HW module. Wide
/// values use the shared Bits runtime; existing narrow signatures are retained.
/// Preserved Entry inputs also receive a callable using logical field access.
mlir::LogicalResult exportCpp(mlir::ModuleOp module, llvm::raw_ostream &os);

enum class IntentionCompileKind { Function, Predicate };
using IntentionCompiler = llvm::function_ref<llvm::Expected<std::string>(
    mlir::ModuleOp, IntentionCompileKind)>;
using IntentionImporter =
    llvm::function_ref<mlir::OwningOpRef<mlir::ModuleOp>(llvm::StringRef)>;

/// Compile captured Storage programs into an artifact bundle, or prepare a
/// logical bridge request wrapped in a "bridge" member through the same ABI.
mlir::LogicalResult exportCppStorage(llvm::StringRef input,
                                     llvm::raw_ostream &os,
                                     IntentionCompiler compile,
                                     mlir::MLIRContext &context,
                                     IntentionImporter import);

/// Compatibility entry point for standalone logical bridge requests.
mlir::LogicalResult exportCppStorageABI(llvm::StringRef input,
                                        llvm::raw_ostream &os,
                                        mlir::MLIRContext &context);

/// Emit the shared layout and state for a Storage context.
mlir::LogicalResult exportCppLayout(mlir::ModuleOp module,
                                    llvm::raw_ostream &os);

/// Preserve the Entry type in IR and introduce its packed compatibility port
/// before standard FIRRTL lowering. No external layout description is needed.
mlir::LogicalResult prepareCppEntry(mlir::ModuleOp module);

/// Emit a predicate callable. Candidate filtering and full-scan fallback are
/// selected by generated C++, not by a metadata protocol with the frontend.
mlir::LogicalResult exportCppPredicate(mlir::ModuleOp module,
                                       llvm::raw_ostream &os,
                                       bool disableFilter = false);

} // namespace ExportCpp
} // namespace circt

#endif // CIRCT_TARGET_EXPORTCPP_H
