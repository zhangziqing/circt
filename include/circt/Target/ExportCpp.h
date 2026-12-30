//===- ExportCpp.h - Pure HW/Comb to C++17 exporter -------------*- C++ -*-===//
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
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include <string>

namespace circt {
namespace hw {
class HWModuleOp;
} // namespace hw

namespace ExportCpp {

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

/// Emit a self-contained C++17 function (or customized callable via \p arg0Hook)
/// for a single, pure `hw.module`. Wide values use the shared Bits runtime;
/// narrow signatures use `std::uint64_t`.
mlir::LogicalResult exportCpp(mlir::ModuleOp module, llvm::raw_ostream &os,
                              const CallbackArg0Hook *arg0Hook = nullptr);

/// Emit a self-contained C++17 function (or customized callable via \p arg0Hook)
/// for \p module.
mlir::LogicalResult exportCpp(hw::HWModuleOp module, llvm::raw_ostream &os,
                              const CallbackArg0Hook *arg0Hook = nullptr);

} // namespace ExportCpp
} // namespace circt

#endif // CIRCT_TARGET_EXPORTCPP_H
