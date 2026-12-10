// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_DIALECT_INTENTION
#define CIRCT_DIALECT_INTENTION

include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"

def IntentionDialect : Dialect {
  let name = "intention";
  let cppNamespace = "::circt::intention";
  let dependentDialects = ["::circt::firrtl::FIRRTLDialect"];
  let summary = "Captured Storage contracts and their FIRRTL implementations";
  let description = [{
    This dialect carries the existing IntentionIR boundary contract. Logical
    data uses passive FIRRTL types with known positive widths. Bundle fields
    use FIRRTL order; vectors use element zero as the least significant element.
    The packing convention is chisel-asUInt-lsb-first-v1.

    Reads and callbacks observe committed state. Ordered writes construct next
    state, and clock-sampled active-high reset has the existing publication
    priority. Operations conservatively retain unknown effects: SSA dependencies
    do not authorize reordering Storage operations or changing cycle boundaries.
    Callback computation remains FIRRTL, rather than another expression language.
  }];
  let usePropertiesForAttributes = 0;
}

class IntentionOp<string name, list<Trait> traits = []> :
    Op<IntentionDialect, name, traits>;

def StorageOp : IntentionOp<"storage", [Symbol, SymbolTable, IsolatedFromAbove,
    SingleBlock, NoRegionArguments, NoTerminator]> {
  let summary = "A captured IntentionIR Storage instance";
  let arguments = (ins SymbolNameAttr:$sym_name, I64Attr:$id, I64Attr:$entries,
    TypeAttr:$entry, StrAttr:$packing, DictionaryAttr:$clock,
    DictionaryAttr:$reset, BoolAttr:$synchronous, BoolAttr:$active_high,
    BoolAttr:$initialized, ArrayAttr:$initial,
    OptionalAttr<StrAttr>:$instance_path);
  let regions = (region SizedRegion<1>:$body);
  let hasRegionVerifier = 1;
}

def FunctionOp : IntentionOp<"function", [Symbol, HasParent<"StorageOp">,
    IsolatedFromAbove, SingleBlock, NoRegionArguments, NoTerminator]> {
  let summary = "An existing captured callback with a FIRRTL circuit body";
  let arguments = (ins SymbolNameAttr:$sym_name, I64Attr:$id,
    StrAttr:$module_name, ArrayAttr:$inputs, TypeAttr:$output,
    OptionalAttr<StrAttr>:$source_file);
  let regions = (region SizedRegion<1>:$body);
  let hasRegionVerifier = 1;
}

def SignalOp : IntentionOp<"signal", [HasParent<"StorageOp">]> {
  let summary = "A captured source signal with its original FIRRTL binding";
  let arguments = (ins I64Attr:$id, DictionaryAttr:$signal);
  let results = (outs AnyType:$value);
  let hasVerifier = 1;
}

def ConstantOp : IntentionOp<"constant", [HasParent<"StorageOp">]> {
  let summary = "A captured constant bit pattern";
  let arguments = (ins I64Attr:$id, APIntAttr:$bits);
  let results = (outs AnyType:$value);
  let hasVerifier = 1;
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

def BridgeReadOp : IntentionOp<"bridge_read"> {
  let summary = "A scalar Storage read bridge request";
  let arguments = (ins I64Attr:$storage, I64Attr:$op, I64Attr:$width);
  let hasVerifier = 1;
}

def BridgeReadFieldOp : IntentionOp<"bridge_read_field"> {
  let summary = "A field Storage read bridge request";
  let arguments = (ins I64Attr:$storage, I64Attr:$op, I64Attr:$width);
  let hasVerifier = 1;
}

def BridgeBatchOp : IntentionOp<"bridge_batch"> {
  let summary = "A batched Storage read bridge request";
  let arguments = (ins I64Attr:$storage, DenseI64ArrayAttr:$widths);
  let hasVerifier = 1;
}

def BridgeQueryOp : IntentionOp<"bridge_query"> {
  let summary = "A captured function query bridge request";
  let arguments = (ins I64Attr:$storage, I64Attr:$op, I64Attr:$function,
    DenseI64ArrayAttr:$parameters, DenseI64ArrayAttr:$results,
    BoolAttr:$overflow);
  let hasVerifier = 1;
}

def BridgeCycleOp : IntentionOp<"bridge_cycle"> {
  let summary = "A Storage cycle bridge request";
  let arguments = (ins I64Attr:$storage, ArrayAttr:$ports, ArrayAttr:$guards);
  let hasVerifier = 1;
}

#endif
