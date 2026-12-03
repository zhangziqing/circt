; RUN: split-file %s %t
; RUN: firtool --emit-cpp --cpp-predicate-entry=0 --cpp-predicate-bits=6,7 --cpp-predicate-plan=%t/unsafe.json %t/unsafe.fir -o %t/unsafe.hpp
; RUN: FileCheck %s --check-prefix=UNSAFE < %t/unsafe.json
; RUN: firtool --emit-cpp --cpp-predicate-entry=0 --cpp-predicate-bits=7 --cpp-predicate-plan=%t/negative.json %t/negative.fir -o %t/negative.hpp
; RUN: FileCheck %s --check-prefix=NEGATIVE < %t/negative.json
; RUN: firtool --emit-cpp --cpp-predicate-entry=0 --cpp-predicate-plan=%t/constant.json %t/constant.fir -o %t/constant.hpp
; RUN: FileCheck %s --check-prefix=CONSTANT < %t/constant.json
; RUN: firtool --emit-cpp --cpp-predicate-entry=0 --cpp-predicate-plan=%t/query.json %t/query.fir -o %t/query.hpp
; RUN: FileCheck %s --check-prefix=QUERY < %t/query.json
; RUN: firtool --emit-cpp --cpp-predicate-entry=0 --cpp-predicate-bits=0 --cpp-predicate-plan=%t/name.json %t/name.fir -o %t/name.hpp
; RUN: FileCheck %s --check-prefix=UNSAFE < %t/name.json
; UNSAFE-DAG: "fields": []
; UNSAFE-DAG: "mode": "scan"
; NEGATIVE-DAG: "filter_expression": {{.*}}plane7
; NEGATIVE-DAG: "mode": "bitmap"
; CONSTANT-DAG: "fields": []
; CONSTANT-DAG: "mode": "bitmap"
; CONSTANT-DAG: "query_count": 0
; QUERY-DAG: "fields": []
; QUERY-DAG: "mode": "bitmap"
; QUERY-DAG: "query_count": 1

;--- unsafe.fir
FIRRTL version 3.3.0
circuit UnsafeOr :
  module UnsafeOr :
    input entry : UInt<8>
    input query : UInt<8>
    output result : UInt<1>
    connect result, or(and(bits(entry, 7, 7), eq(entry, query)), bits(entry, 6, 6))

;--- negative.fir
FIRRTL version 3.3.0
circuit Negative :
  module Negative :
    input entry : UInt<8>
    input query : UInt<8>
    output result : UInt<1>
    connect result, and(not(bits(entry, 7, 7)), eq(bits(entry, 6, 0), bits(query, 6, 0)))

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
