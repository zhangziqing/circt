//===- Compiler.h - Public Intention compiler entrypoints -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_INTENTION_COMPILER_H
#define CIRCT_INTENTION_COMPILER_H

#include "circt/Intention/Artifacts.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"
#include <string>

namespace circt::intention {

/// Callback compilation mode requested by an Intention domain backend.
enum class IntentionCompileKind { Function, Predicate };

/// Lower and emit a captured FIRRTL callback circuit into C++17 source.
using IntentionCompiler = llvm::function_ref<llvm::Expected<std::string>(
    mlir::ModuleOp, IntentionCompileKind)>;

/// Import an external FIRRTL callback source buffer into a fresh MLIR module.
using IntentionImporter =
    llvm::function_ref<mlir::OwningOpRef<mlir::ModuleOp>(llvm::StringRef)>;

/// Compile captured Intention contracts in memory, ready for publication after
/// lowering. Resolves callback bodies and records bridge metadata in \p module.
/// A supplied \p design receives FIRRTL bridge instances and their connections.
/// Both IR modules are modified in place; failure may leave partial edits.
llvm::Expected<IntentionArtifacts>
compileIntention(mlir::ModuleOp module, llvm::StringRef sourceDirectory,
                 IntentionCompiler compile, IntentionImporter import,
                 mlir::ModuleOp design = {}, bool batchReads = false);

/// Compile captured Intention contracts and write artifacts under \p directory.
mlir::LogicalResult exportIntention(mlir::ModuleOp module,
                                    llvm::StringRef directory,
                                    llvm::StringRef sourceDirectory,
                                    IntentionCompiler compile,
                                    IntentionImporter import);

/// Emit the shared C++ layout and grouped state template for a Storage context.
mlir::LogicalResult exportStorageLayout(mlir::ModuleOp module,
                                        llvm::raw_ostream &os);

/// Preserve the Storage Entry type in IR and introduce its packed compatibility
/// port before standard FIRRTL lowering.
mlir::LogicalResult prepareStorageEntry(mlir::ModuleOp module);

/// Emit a C++17 callback and, when a Storage Entry schema is preserved on
/// \p module, its column-backed `struct columns_<Name>` callable.
mlir::LogicalResult exportStorageCallback(mlir::ModuleOp module,
                                          llvm::raw_ostream &os);

/// Emit a Storage predicate callable with optional candidate bitmask filtering.
mlir::LogicalResult exportStoragePredicate(mlir::ModuleOp module,
                                           llvm::raw_ostream &os,
                                           bool disableFilter = false);

} // namespace circt::intention

#endif // CIRCT_INTENTION_COMPILER_H
