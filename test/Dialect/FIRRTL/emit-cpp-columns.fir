; RUN: split-file %s %t
; RUN: firtool --emit-cpp --cpp-predicate %t/predicate.fir -o %t/predicate.hpp
; RUN: FileCheck %s --check-prefix=CPP < %t/predicate.hpp
; RUN: firtool --emit-cpp %t/predicate.fir -o %t/ordinary.hpp
; RUN: FileCheck %s --check-prefix=ORIGINAL < %t/ordinary.hpp
; RUN: firtool --emit-cpp --cpp-predicate --cpp-disable-filter %t/predicate.fir | FileCheck %s --check-prefix=SCAN
; RUN: not firtool --emit-cpp --cpp-disable-filter %t/predicate.fir 2>&1 | FileCheck %s --check-prefix=OPTIONS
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
; SCAN-NOT: _residual
; SCAN-NOT: struct candidates_
; SCAN: using predicate_ColumnPredicate = columns_ColumnPredicate;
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

