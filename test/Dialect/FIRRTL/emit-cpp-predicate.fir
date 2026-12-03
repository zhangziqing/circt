; RUN: firtool --emit-cpp --cpp-predicate-entry=0 --cpp-predicate-bits=0 --cpp-predicate-plan=%t.json %s -o %t.hpp
; RUN: FileCheck %s --check-prefix=PLAN < %t.json
; RUN: not firtool --emit-cpp --cpp-predicate-entry=2 --cpp-predicate-plan=%t.json %s 2>&1 | FileCheck %s --check-prefix=PORT
; RUN: not firtool --emit-cpp --cpp-predicate-entry=0 --cpp-predicate-bits=8 --cpp-predicate-plan=%t.json %s 2>&1 | FileCheck %s --check-prefix=BIT
; RUN: not firtool --emit-cpp --cpp-predicate-entry=0 --cpp-predicate-bits=0,0 --cpp-predicate-plan=%t.json %s 2>&1 | FileCheck %s --check-prefix=BIT
; RUN: not firtool --cpp-predicate-entry=0 --cpp-predicate-plan=%t.json %s 2>&1 | FileCheck %s --check-prefix=OPTIONS
; PLAN-DAG: "entry_input": 0
; PLAN-DAG: "fields": []
; PLAN-DAG: "input_widths": [
; PLAN-DAG: "mode": "scan"
; PLAN-DAG: "module": "PredicateScan"
; PLAN-DAG: "version": 1
; PORT: predicate Entry input is out of range
; BIT: predicate field bit is out of range or duplicated
; OPTIONS: predicate analysis requires --emit-cpp

FIRRTL version 3.3.0
circuit PredicateScan :
  module PredicateScan :
    input entry : UInt<8>
    input query : UInt<8>
    output result : UInt<1>
    connect result, lt(entry, query)
