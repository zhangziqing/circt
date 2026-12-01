; RUN: not firtool --format=fir --emit-cpp %s 2>&1 | FileCheck %s

; A clocked register cannot be represented by a pure combinational function.
; CHECK: unsupported input type for --emit-cpp: '!seq.clock'

FIRRTL version 3.3.0
circuit StatefulModule :
  module StatefulModule :
    input clk : Clock
    input data : UInt<1>
    output out : UInt<1>
    reg state : UInt<1>, clk
    connect state, data
    connect out, state
