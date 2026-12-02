; RUN: not firtool --format=fir --ir-hw --sv-pass-plugin=unknown-test-pass %s 2>&1 | FileCheck %s --check-prefix=IRHW-SV-PLUGIN
; RUN: firtool --format=fir --emit-cpp %s | FileCheck %s --check-prefix=CPP

; Check that an SV pass plugin is still parsed for --ir-hw output.
; IRHW-SV-PLUGIN: 'unknown-test-pass' does not refer to a registered pass
; Check the scalar pass-through function ABI.
; CPP: static inline std::uint64_t PassPluginRegression(std::uint64_t input0)
; CPP: const std::uint64_t arg0 = input0 &
; CPP: return arg0 &

FIRRTL version 3.3.0
circuit PassPluginRegression :
  module PassPluginRegression :
    input in : UInt<1>
    output out : UInt<1>
    connect out, in
