; RUN: split-file %s %t
; RUN: firtool --emit-cpp --cpp-entry-layout=%t/layout.json --cpp-predicate-entry=0 --cpp-predicate-plan=%t/plan.json %t/predicate.fir -o %t/predicate.hpp
; RUN: FileCheck %s --check-prefix=CPP < %t/predicate.hpp
; RUN: FileCheck %s --check-prefix=PLAN < %t/plan.json
; RUN: firtool --emit-cpp --cpp-entry-layout=%t/layout.json %t/predicate.fir -o %t/ordinary.hpp
; RUN: FileCheck %s --check-prefix=ORIGINAL < %t/ordinary.hpp
; RUN: not firtool --emit-cpp --cpp-entry-layout=%t/gap.json %t/predicate.fir 2>&1 | FileCheck %s --check-prefix=BAD
; RUN: not firtool --emit-cpp --cpp-entry-layout=%t/duplicate.json %t/predicate.fir 2>&1 | FileCheck %s --check-prefix=BAD
; RUN: not firtool --emit-cpp --cpp-entry-layout=%t/layout.json --cpp-predicate-entry=0 --cpp-predicate-bits=0 --cpp-predicate-plan=%t/unused.json %t/predicate.fir 2>&1 | FileCheck %s --check-prefix=OPTIONS
; RUN: not firtool --cpp-entry-layout=%t/layout.json %t/predicate.fir 2>&1 | FileCheck %s --check-prefix=OPTIONS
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
; PLAN-DAG: "version": 2
; PLAN-DAG: "filter": "candidates_ColumnPredicate"
; PLAN-DAG: "columns": "columns_ColumnPredicate"
; PLAN-DAG: "mode": "bitmap"
; PLAN-DAG: "path": [
; BAD: invalid C++ Entry layout
; OPTIONS: column layout requires --emit-cpp and Entry port 0

;--- predicate.fir
FIRRTL version 3.3.0
circuit ColumnPredicate :
  module ColumnPredicate :
    input entry : UInt<32>
    input query : UInt<30>
    input enable : UInt<1>
    output result : UInt<1>
    node x = bits(entry, 0, 0)
    node y = bits(entry, 1, 1)
    node z = bits(entry, 31, 2)
    connect result, and(and(x, or(y, enable)), lt(z, query))

;--- layout.json
{"version":1,"packing":"lsb-first","input_width":32,"fields":[
  {"id":0,"path":[{"field":"x"}],"offset":0,"width":1,"signed":false},
  {"id":1,"path":[{"field":"y"}],"offset":1,"width":1,"signed":false},
  {"id":2,"path":[{"field":"z"}],"offset":2,"width":30,"signed":false}
]}

;--- gap.json
{"version":1,"packing":"lsb-first","input_width":32,"fields":[
  {"id":0,"path":[{"field":"x"}],"offset":0,"width":1,"signed":false},
  {"id":1,"path":[{"field":"z"}],"offset":2,"width":30,"signed":false}
]}

;--- duplicate.json
{"version":1,"packing":"lsb-first","input_width":32,"fields":[
  {"id":0,"path":[{"field":"x"}],"offset":0,"width":1,"signed":false},
  {"id":1,"path":[{"field":"x"}],"offset":1,"width":31,"signed":false}
]}
