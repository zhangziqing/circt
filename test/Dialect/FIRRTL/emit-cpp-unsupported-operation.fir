; RUN: not firtool --format=fir --emit-cpp %s 2>&1 | FileCheck %s

; Division is deliberately outside the supported scalar operation set.
; CHECK: 'comb.divu' op unsupported by --emit-cpp; operand types are 'i8', 'i8'; result types are 'i8'

FIRRTL version 3.3.0
circuit UnsupportedDivision :
  module UnsupportedDivision :
    input a : UInt<8>
    input b : UInt<8>
    output out : UInt<8>
    node result = div(a, b)
    connect out, result
