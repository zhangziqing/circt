; RUN: split-file %s %t
; RUN: firtool --emit-cpp --cpp-predicate %t/predicate.fir -o %t/predicate.hpp
; RUN: FileCheck %s --check-prefix=CPP < %t/predicate.hpp
; RUN: firtool --emit-cpp --output-final-mlir=%t.mlir %t/predicate.fir -o %t/ordinary.hpp
; RUN: FileCheck %s --check-prefix=ORIGINAL < %t/ordinary.hpp
; RUN: FileCheck %s --check-prefix=IR < %t.mlir
; RUN: firtool --emit-cpp --cpp-predicate --cpp-disable-filter %t/predicate.fir | FileCheck %s --check-prefix=SCAN
; RUN: firtool --emit-cpp --cpp-predicate %t/unsafe.fir | FileCheck %s --check-prefix=UNSAFE
; RUN: not firtool --emit-cpp --cpp-disable-filter %t/predicate.fir 2>&1 | FileCheck %s --check-prefix=OPTIONS
; RUN: not firtool --cpp-predicate %t/predicate.fir 2>&1 | FileCheck %s --check-prefix=OPTIONS
; CPP-LABEL: struct columns_ColumnPredicate_residual
; CPP-NOT: columns.read
; CPP-NOT: field<0>
; CPP-NOT: field<1>
; CPP: columns.template field<2>(index)
; CPP-NOT: columns.read
; CPP: };
; CPP-LABEL: struct candidates_ColumnPredicate
; CPP: typename Columns::Mask operator()
; CPP: using Mask = typename Columns::Mask;
; CPP: current.template column<0>()
; CPP-SAME: current.template column<1>()
; ORIGINAL-LABEL: struct columns_ColumnPredicate
; ORIGINAL-NOT: columns.read
; ORIGINAL: field<0>(index)
; ORIGINAL: field<1>(index)
; ORIGINAL: field<2>(index)
; CPP: struct predicate_ColumnPredicate : columns_ColumnPredicate_residual
; IR: cpp.entry_type = !firrtl.bundle<z: uint<30>, y: uint<1>, x: uint<1>>
; SCAN-NOT: _residual
; SCAN-NOT: struct candidates_
; SCAN: using predicate_ColumnPredicate = columns_ColumnPredicate;
; UNSAFE-NOT: _residual
; UNSAFE: using predicate_UnsafeOr = columns_UnsafeOr;
; OPTIONS: C++ predicate contract requires --emit-cpp

;--- predicate.fir
FIRRTL version 3.3.0
circuit ColumnPredicate :
  module ColumnPredicate :
    input entry : {z : UInt<30>, y : UInt<1>, x : UInt<1>}
    input query : UInt<30>
    input enable : UInt<1>
    output result : UInt<1>
    node x = entry.x
    node y = entry.y
    node z = entry.z
    connect result, and(and(x, or(y, enable)), lt(z, query))

;--- unsafe.fir
FIRRTL version 3.3.0
circuit UnsafeOr :
  module UnsafeOr :
    input entry : {value : UInt<30>, ready : UInt<1>, active : UInt<1>}
    input query : UInt<30>
    output result : UInt<1>
    connect result, or(and(entry.active, lt(entry.value, query)), entry.ready)
