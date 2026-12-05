; RUN: firtool --emit-cpp --cpp-predicate %s | FileCheck %s
; RUN: not firtool --cpp-predicate %s 2>&1 | FileCheck %s --check-prefix=OPTIONS
; CHECK-NOT: _residual
; CHECK: using predicate_PredicateScan = columns_PredicateScan;
; OPTIONS: C++ predicate contract requires --emit-cpp

FIRRTL version 3.3.0
circuit PredicateScan :
  module PredicateScan :
    input entry : UInt<8>
    input query : UInt<8>
    output result : UInt<1>
    connect result, lt(entry, query)
