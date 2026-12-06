; RUN: split-file %s %t
; RUN: not firtool --format=fir --emit-cpp %t/keyword.fir 2>&1 | FileCheck %s --check-prefix=KEYWORD
; RUN: not firtool --format=fir --emit-cpp %t/namespace.fir 2>&1 | FileCheck %s --check-prefix=NAMESPACE
; RUN: not firtool --format=fir --emit-cpp %t/stateful.fir 2>&1 | FileCheck %s --check-prefix=STATEFUL
; RUN: not firtool --format=fir --emit-cpp %t/division.fir 2>&1 | FileCheck %s --check-prefix=DIVISION
; RUN: sed 's/<8>/<65>/g' %t/division.fir > %t/division-wide.fir
; RUN: not firtool --format=fir --emit-cpp %t/division-wide.fir 2>&1 | FileCheck %s --check-prefix=DIVISION-WIDE
; RUN: firtool --format=fir --emit-cpp %t/width.fir | FileCheck %s --check-prefix=WIDTH
; RUN: not firtool --emit-cpp --cpp-disable-filter %t/keyword.fir 2>&1 | FileCheck %s --check-prefix=OPTIONS
; RUN: not firtool --cpp-predicate %t/keyword.fir 2>&1 | FileCheck %s --check-prefix=OPTIONS

; KEYWORD: top module name is not a supported C++ identifier: 'class'
; NAMESPACE: top module name is not a supported C++ identifier: 'std'
; STATEFUL: unsupported input type for --emit-cpp: '!seq.clock'
; DIVISION: 'comb.divu' op unsupported by --emit-cpp; operand types are 'i8', 'i8'; result types are 'i8'
; DIVISION-WIDE: 'comb.divu' op unsupported by --emit-cpp; operand types are 'i65', 'i65'; result types are 'i65'
; WIDTH: static inline intention::Bits<65> UnsupportedWidth(
; OPTIONS: C++ predicate contract requires --emit-cpp

;--- keyword.fir
FIRRTL version 3.3.0
circuit class :
  module class :
    output out : UInt<1>
    connect out, UInt<1>(0)

;--- namespace.fir
FIRRTL version 3.3.0
circuit std :
  module std :
    output out : UInt<1>
    connect out, UInt<1>(0)

;--- stateful.fir
FIRRTL version 3.3.0
circuit StatefulModule :
  module StatefulModule :
    input clk : Clock
    input data : UInt<1>
    output out : UInt<1>
    reg state : UInt<1>, clk
    connect state, data
    connect out, state

;--- division.fir
FIRRTL version 3.3.0
circuit UnsupportedDivision :
  module UnsupportedDivision :
    input a : UInt<8>
    input b : UInt<8>
    output out : UInt<8>
    connect out, div(a, b)

;--- width.fir
FIRRTL version 3.3.0
circuit UnsupportedWidth :
  module UnsupportedWidth :
    input a : UInt<65>
    output out : UInt<65>
    connect out, a
