//===- IntentionDialect.td - Intention dialect definition --*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_INTENTION_INTENTIONDIALECT_TD
#define CIRCT_DIALECT_INTENTION_INTENTIONDIALECT_TD

include "mlir/IR/OpBase.td"

def IntentionDialect : Dialect {
  let name = "intention";
  let cppNamespace = "::circt::intention";
  let dependentDialects = ["::circt::firrtl::FIRRTLDialect"];
  let summary = "Captured Intention contracts and their FIRRTL implementations";
  let description = [{
    This dialect carries captured hardware-software Intention contracts. Logical
    data uses passive FIRRTL types with known positive widths. Bundle fields
    use FIRRTL order; vectors use element zero as the least significant element.
    The packing convention is chisel-asUInt-lsb-first-v1.

    Shared operations represent captured signals, constants, and FIRRTL
    callbacks. Domain-specific operations, such as Storage contracts and their
    nested operations, retain their own structure and verifiers. Operations
    conservatively retain unknown effects so SSA dependencies do not authorize
    reordering stateful operations or changing cycle boundaries.
  }];
  let usePropertiesForAttributes = 0;
}

class IntentionOp<string name, list<Trait> traits = []> :
    Op<IntentionDialect, name, traits>;

#endif // CIRCT_DIALECT_INTENTION_INTENTIONDIALECT_TD
