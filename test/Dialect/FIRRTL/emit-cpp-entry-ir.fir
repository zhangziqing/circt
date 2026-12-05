; RUN: firtool --emit-cpp --output-final-mlir=%t.mlir %s -o %t.hpp
; RUN: FileCheck %s --check-prefix=IR < %t.mlir
; RUN: FileCheck %s --check-prefix=CPP < %t.hpp
; IR: cpp.entry_type = !firrtl.bundle<flag: uint<1>, payload: bundle<sign: sint<3>, values: vector<uint<2>, 2>>>
; IR: hw.module @TypedEntry
; IR-SAME: %entry : i8
; CPP: static inline std::uint64_t TypedEntry(std::uint64_t input0, std::uint64_t input1)
; CPP: arg0 >> 0
; CPP: arg0 >> 7

FIRRTL version 3.3.0
circuit TypedEntry :
  module TypedEntry :
    input entry : {flag : UInt<1>, payload : {sign : SInt<3>, values : UInt<2>[2]}}
    input query : UInt<2>
    output result : UInt<1>
    connect result, and(entry.flag, lt(entry.payload.values[0], query))
