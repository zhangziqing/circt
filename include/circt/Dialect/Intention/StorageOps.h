//===- StorageOps.h - Storage domain Intention IR queries -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_INTENTION_STORAGEOPS_H
#define CIRCT_DIALECT_INTENTION_STORAGEOPS_H

#include "circt/Dialect/Intention/IntentionOps.h"

namespace circt::intention {

/// Return true if \p op is one of the ordered Storage domain operations nested
/// inside a StorageOp.
bool isStorageOperation(mlir::Operation *op);

/// Return true if \p op is a Storage read operation (ReadOp or ReadFieldOp).
bool isStorageReadOp(mlir::Operation *op);

/// Return true if \p op is a direct Storage write operation (WriteOp or
/// WriteFieldOp).
bool isStorageWriteOp(mlir::Operation *op);

/// Return true if \p op targets a specific field path (ReadFieldOp,
/// WriteFieldOp, UpdateFieldOp, or ForeachFieldOp).
bool isStorageFieldOp(mlir::Operation *op);

/// Return true if \p op invokes a captured callback inside a StorageOp.
bool isStorageCallbackOp(mlir::Operation *op);

/// Return true if \p op is a combinational Storage query (ForeachOp,
/// ForeachFieldOp, or CamQueryOp).
bool isStorageQueryOp(mlir::Operation *op);

/// Return the hardware owner instance path for \p storage, preferring its
/// explicit instance_path attribute and falling back to its clock binding.
llvm::StringRef getStorageOwnerPath(StorageOp storage);

/// Resolve a Storage-local callback symbol inside \p storage.
FunctionOp lookupStorageFunction(StorageOp storage,
                                 mlir::FlatSymbolRefAttr callee);

/// Return the optional field_path attribute attached to a Storage operation.
mlir::ArrayAttr getStorageFieldPath(mlir::Operation *op);

} // namespace circt::intention

#endif // CIRCT_DIALECT_INTENTION_STORAGEOPS_H
