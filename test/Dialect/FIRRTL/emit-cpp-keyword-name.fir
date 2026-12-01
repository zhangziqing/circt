; RUN: not firtool --format=fir --emit-cpp %s 2>&1 | FileCheck %s

; A FIRRTL-legal module name that is a C++ keyword must be rejected.
; CHECK: top module name is not a supported C++ identifier: 'class'

FIRRTL version 3.3.0
circuit class :
  module class :
    output out : UInt<1>
    connect out, UInt<1>(0)
