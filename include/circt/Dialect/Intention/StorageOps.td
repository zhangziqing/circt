//===- StorageOps.td - Storage domain Intention operations -*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_INTENTION_STORAGEOPS_TD
#define CIRCT_DIALECT_INTENTION_STORAGEOPS_TD

include "circt/Dialect/Intention/IntentionDialect.td"
include "mlir/IR/SymbolInterfaces.td"

def StorageOp : IntentionOp<"storage", [Symbol, SymbolTable, IsolatedFromAbove,
    SingleBlock, NoRegionArguments, NoTerminator]> {
  let summary = "A captured Intention Storage instance";
  let description = [{
    Reads and callbacks observe committed state. Ordered writes construct next
    state, and clock-sampled active-high reset has the existing publication
    priority.
  }];
  let arguments = (ins SymbolNameAttr:$sym_name, I64Attr:$id, I64Attr:$entries,
    TypeAttr:$entry, StrAttr:$packing, DictionaryAttr:$clock,
    DictionaryAttr:$reset, BoolAttr:$synchronous, BoolAttr:$active_high,
    BoolAttr:$initialized, ArrayAttr:$initial,
    OptionalAttr<StrAttr>:$instance_path);
  let regions = (region SizedRegion<1>:$body);
  let hasRegionVerifier = 1;
}

class StorageOperation<string name, dag args, dag outputArgs = (outs)> :
    IntentionOp<name, [HasParent<"StorageOp">]> {
  let arguments = !con((ins I64Attr:$id, I64Attr:$ordinal), args);
  let results = outputArgs;
}

class StorageRead<string name, dag extra = (ins)> : StorageOperation<name,
    !con((ins AnyType:$index, DenseI64ArrayAttr:$result_ids,
         ArrayAttr:$result_signals), extra), (outs AnyType:$value)>;
def ReadOp : StorageRead<"read">;
def ReadFieldOp : StorageRead<"read_field", (ins ArrayAttr:$field_path)>;
def WriteOp : StorageOperation<"write",
    (ins AnyType:$guard, AnyType:$index, AnyType:$value)>;
def WriteFieldOp : StorageOperation<"write_field",
    (ins AnyType:$guard, AnyType:$index, AnyType:$value,
         ArrayAttr:$field_path)>;

class StorageUpdate<string name, dag extra = (ins)> : StorageOperation<name,
    !con((ins AnyType:$guard, Variadic<AnyType>:$parameters,
         FlatSymbolRefAttr:$callee), extra)>;
def UpdateOp : StorageUpdate<"update">;
def UpdateFieldOp : StorageUpdate<"update_field", (ins ArrayAttr:$field_path)>;
class StorageForeach<string name, dag extra = (ins)> : StorageOperation<name,
    !con((ins Variadic<AnyType>:$parameters, FlatSymbolRefAttr:$callee,
         DenseI64ArrayAttr:$result_ids, ArrayAttr:$result_signals), extra),
    (outs Variadic<AnyType>:$values)>;
def ForeachOp : StorageForeach<"foreach">;
def ForeachFieldOp : StorageForeach<"foreach_field", (ins ArrayAttr:$field_path)>;
def CamWriteOp : StorageOperation<"cam_write",
    (ins AnyType:$guard, AnyType:$value, Variadic<AnyType>:$parameters,
         FlatSymbolRefAttr:$callee, ArrayAttr:$field_path)>;
def CamQueryOp : StorageOperation<"cam_query",
    (ins Variadic<AnyType>:$inputs, FlatSymbolRefAttr:$callee,
         StrAttr:$query, I64Attr:$max_hits, BoolAttr:$has_enable,
         DenseI64ArrayAttr:$result_ids, ArrayAttr:$result_signals),
    (outs Variadic<AnyType>:$values)>;

def BridgeOp : IntentionOp<"bridge"> {
  let summary = "An existing logical Storage SV bridge request";
  let arguments = (ins StrAttr:$kind, I64Attr:$storage);
}

#endif // CIRCT_DIALECT_INTENTION_STORAGEOPS_TD
