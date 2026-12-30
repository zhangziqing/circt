//===- IntentionOps.td - Shared Intention operations -------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_INTENTION_INTENTIONOPS_TD
#define CIRCT_DIALECT_INTENTION_INTENTIONOPS_TD

include "circt/Dialect/Intention/IntentionDialect.td"
include "mlir/IR/SymbolInterfaces.td"

def FunctionOp : IntentionOp<"function", [Symbol, IsolatedFromAbove,
    SingleBlock, NoRegionArguments, NoTerminator]> {
  let summary = "A captured Intention callback with a FIRRTL circuit body";
  let arguments = (ins SymbolNameAttr:$sym_name, I64Attr:$id,
    StrAttr:$module_name, ArrayAttr:$inputs, TypeAttr:$output,
    OptionalAttr<StrAttr>:$source_file);
  let regions = (region SizedRegion<1>:$body);
  let hasRegionVerifier = 1;
}

def SignalOp : IntentionOp<"signal"> {
  let summary = "A captured source signal with its original FIRRTL binding";
  let arguments = (ins I64Attr:$id, DictionaryAttr:$signal);
  let results = (outs AnyType:$value);
  let hasVerifier = 1;
}

def ConstantOp : IntentionOp<"constant"> {
  let summary = "A captured constant bit pattern";
  let arguments = (ins I64Attr:$id, APIntAttr:$bits);
  let results = (outs AnyType:$value);
  let hasVerifier = 1;
}

#endif // CIRCT_DIALECT_INTENTION_INTENTIONOPS_TD
