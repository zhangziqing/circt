; RUN: not firtool --format=fir --emit-cpp %s 2>&1 | FileCheck %s

; A 65-bit scalar is outside the uint64_t ABI and must be rejected.
; CHECK: unsupported input type for --emit-cpp

FIRRTL version 3.3.0
circuit UnsupportedWidth :
  module UnsupportedWidth :
    input a : UInt<65>
    output out : UInt<65>
    connect out, a
