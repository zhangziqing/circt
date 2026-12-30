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
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"
#include <map>
#include <string>

namespace circt {
namespace hw {
class HWModuleOp;
} // namespace hw

namespace ExportCpp {

/// Optional customization hook allowing a domain emitter (such as Storage
/// column-backed callables) to override how argument 0 is passed and sliced
/// without coupling ExportCpp to domain-specific layouts.
class CallbackArg0Hook {
public:
  virtual ~CallbackArg0Hook() = default;
  virtual bool needsCstddef() const { return false; }
  virtual void emitPrefix(llvm::raw_ostream &os, llvm::StringRef moduleName,
                          llvm::StringRef returnType) const = 0;
  virtual void emitSuffix(llvm::raw_ostream &os) const {}
  virtual std::string emitArg0Value(unsigned width, bool useBits) const = 0;
  virtual void emitArg0Extract(unsigned lowBit, unsigned resultWidth,
                               bool useBits,
                               llvm::raw_ostream &expr) const = 0;
};

/// Locate and validate the single top-level `hw.module` eligible for C++
/// emission in \p module.
mlir::FailureOr<hw::HWModuleOp> findSingleCppModule(mlir::ModuleOp module);

/// Native scalar integer width used by generated C++ and DPI interfaces.
inline constexpr unsigned nativeIntegerWidth = 64;

/// Return the number of 64-bit words required to hold \p width bits.
inline unsigned bitWords(unsigned width) { return (width + 63) / 64; }

/// Format a C++ bitmask expression covering the low \p width bits (1..64).
std::string maskForWidth(unsigned width);

/// Format the `intention::Bits<W>` C++ type name for \p width bits.
std::string bitsType(unsigned width);

/// Return the C++ ABI value type for \p width bits (`std::uint64_t` or
/// `intention::Bits<W>`).
std::string abiType(unsigned width);

/// Return true if \p name is safe to emit as a standalone C++ identifier.
bool isCppIdentifier(llvm::StringRef name);

/// Emit the shared header-only `intention::Bits` C++ runtime.
void emitBitsRuntime(llvm::raw_ostream &os);

/// Emit a self-contained C++17 function for a single, pure HW module. Wide
/// values use the shared Bits runtime; existing narrow signatures are retained.
/// Preserved Entry inputs also receive a callable using logical field access.
mlir::LogicalResult exportCpp(mlir::ModuleOp module, llvm::raw_ostream &os);

enum class IntentionCompileKind { Function, Predicate };
using IntentionCompiler = llvm::function_ref<llvm::Expected<std::string>(
    mlir::ModuleOp, IntentionCompileKind)>;
using IntentionImporter =
    llvm::function_ref<mlir::OwningOpRef<mlir::ModuleOp>(llvm::StringRef)>;

using IntentionArtifacts = std::map<std::string, std::string>;

/// Compile Storage artifacts in memory, ready for publication after lowering.
/// Resolve callback bodies and record bridge metadata in \p module. A supplied
/// \p design receives FIRRTL bridge instances and their connections. Both IR
/// modules are modified in place; failure may leave partial modifications.
llvm::Expected<IntentionArtifacts>
compileCppStorage(mlir::ModuleOp module, llvm::StringRef sourceDirectory,
                  IntentionCompiler compile, IntentionImporter import,
                  mlir::ModuleOp design = {}, bool batchReads = false);

/// Write previously compiled Storage artifacts below \p directory. All files
/// are compiled before this function is called; a write failure can leave a
/// subset of the artifacts on disk.
mlir::LogicalResult writeCppStorage(mlir::ModuleOp module,
                                    llvm::StringRef directory,
                                    const IntentionArtifacts &files);

/// Compile existing IntentionIR contracts represented by Intention dialect ops.
/// Source callback files are resolved into FIRRTL regions before analysis.
/// Artifacts are written directly to directory after successful compilation.
mlir::LogicalResult exportCppStorage(mlir::ModuleOp module,
                                     llvm::StringRef directory,
                                     llvm::StringRef sourceDirectory,
                                     IntentionCompiler compile,
                                     IntentionImporter import);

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
