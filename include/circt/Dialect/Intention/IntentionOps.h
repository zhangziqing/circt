// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_DIALECT_INTENTION_INTENTIONOPS_H
#define CIRCT_DIALECT_INTENTION_INTENTIONOPS_H
#include "circt/Dialect/Intention/IntentionDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
namespace circt::intention {
/// Resolve an existing IntentionIR static field path. Null means invalid.
mlir::Type getFieldType(mlir::Type type, mlir::ArrayAttr path);
} // namespace circt::intention
#define GET_OP_CLASSES
#include "circt/Dialect/Intention/Intention.h.inc"
#endif
