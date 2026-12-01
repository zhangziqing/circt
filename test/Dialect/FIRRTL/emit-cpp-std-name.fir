; RUN: not firtool --format=fir --emit-cpp %s 2>&1 | FileCheck %s

; The generated function cannot be named std because it conflicts with <cstdint>.
; CHECK: top module name is not a supported C++ identifier: 'std'

FIRRTL version 3.3.0
circuit std :
  module std :
    output out : UInt<1>
    connect out, UInt<1>(0)
