//===- IntentionOps.h - Intention dialect operations ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_INTENTION_INTENTIONOPS_H
#define CIRCT_DIALECT_INTENTION_INTENTIONOPS_H

#include "circt/Dialect/Intention/IntentionDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include <optional>

namespace circt::firrtl {
class CircuitOp;
class FModuleOp;
} // namespace circt::firrtl

#define GET_OP_CLASSES
#include "circt/Dialect/Intention/Intention.h.inc"

namespace circt::intention {

/// Return true if \p type is a passive FIRRTL logical type with a known
/// positive bit width that fits in a signed 32-bit integer.
bool isLogicalType(mlir::Type type);

/// Return the packed bit width of a passive FIRRTL logical type, or nullopt if
/// the width is unknown or non-positive.
std::optional<int64_t> getLogicalBitWidth(mlir::Type type);

/// Return true if \p attr is a valid signal binding dictionary compatible with
/// \p type (either exact type match or packed UInt of the same width).
bool isValidSignalBinding(mlir::Attribute attr, mlir::Type type);

/// Return the target path string from a signal binding dictionary, or empty if
/// missing.
llvm::StringRef getSignalTarget(mlir::DictionaryAttr signal);

/// Return the declared FIRRTL type from a signal binding dictionary, or null
/// if missing.
mlir::Type getSignalType(mlir::DictionaryAttr signal);

/// Return the owner instance path prefix (before '>') of a signal binding.
llvm::StringRef getSignalOwnerPath(mlir::DictionaryAttr signal);

/// Return true if \p name is a valid callback module identifier.
bool isValidCallbackIdentifier(llvm::StringRef name);

/// Resolve a static FIRRTL bundle/vector field path. Null means invalid.
mlir::Type getFieldType(mlir::Type type, mlir::ArrayAttr path);

/// Return the single FIRRTL circuit nested inside \p function, or null if
/// external or malformed.
firrtl::CircuitOp getCallbackCircuit(FunctionOp function);

/// Return the single FIRRTL module nested inside \p function, or null if
/// external or malformed.
firrtl::FModuleOp getCallbackModule(FunctionOp function);

/// Return the captured numeric value identity for \p value (from SignalOp,
/// ConstantOp, or an op's result_ids attribute), or nullopt if unavailable.
std::optional<int64_t> getValueId(mlir::Value value);

/// Return an explicit instance_path attribute on \p op, if present.
std::optional<llvm::StringRef> getInstancePath(mlir::Operation *op);

} // namespace circt::intention

#endif // CIRCT_DIALECT_INTENTION_INTENTIONOPS_H
