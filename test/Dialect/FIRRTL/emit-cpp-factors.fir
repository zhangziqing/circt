; RUN: split-file %s %t
; RUN: firtool --emit-cpp --cpp-predicate %t/unsafe.fir | FileCheck %s --check-prefix=UNSAFE
; RUN: firtool --emit-cpp --cpp-predicate %t/negative.fir | FileCheck %s --check-prefix=NEGATIVE
; RUN: firtool --emit-cpp --cpp-predicate %t/constant.fir | FileCheck %s --check-prefix=CONSTANT
; RUN: firtool --emit-cpp --cpp-predicate %t/query.fir | FileCheck %s --check-prefix=QUERY
; RUN: firtool --emit-cpp --cpp-predicate %t/name.fir | FileCheck %s --check-prefix=NAME
; UNSAFE-NOT: _residual
; UNSAFE: using predicate_UnsafeOr = columns_UnsafeOr;
; NEGATIVE: return all &
; NEGATIVE-SAME: current.template column<1>()
; NEGATIVE: struct predicate_Negative : columns_Negative_residual
; CONSTANT: return all & Mask{};
; CONSTANT: struct predicate_ConstantFalse : columns_ConstantFalse_residual
; QUERY: const Mask query0 = QueryOnly_query0
; QUERY: return all & query0;
; NAME: using predicate_Predicate_ = columns_Predicate_;

;--- unsafe.fir
FIRRTL version 3.3.0
circuit UnsafeOr :
  module UnsafeOr :
    input entry : {active : UInt<1>, ready : UInt<1>, value : UInt<6>}
    input query : UInt<8>
    output result : UInt<1>
    node packed = cat(cat(entry.active, entry.ready), entry.value)
    connect result, or(and(entry.active, eq(packed, query)), entry.ready)

;--- negative.fir
FIRRTL version 3.3.0
circuit Negative :
  module Negative :
    input entry : {active : UInt<1>, value : UInt<7>}
    input query : UInt<8>
    output result : UInt<1>
    connect result, and(not(entry.active), eq(entry.value, bits(query, 6, 0)))

;--- constant.fir
FIRRTL version 3.3.0
circuit ConstantFalse :
  module ConstantFalse :
    input entry : UInt<8>
    output result : UInt<1>
    connect result, UInt<1>(0)

;--- query.fir
FIRRTL version 3.3.0
circuit QueryOnly :
  module QueryOnly :
    input entry : UInt<8>
    input query : UInt<8>
    output result : UInt<1>
    connect result, eq(query, UInt<8>(17))

;--- name.fir
FIRRTL version 3.3.0
circuit Predicate_ :
  module Predicate_ :
    input entry : UInt<1>
    output result : UInt<1>
    connect result, entry
