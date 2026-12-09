// RUN: circt-opt %s | circt-opt | FileCheck %s
// RUN: firtool --emit-cpp --cpp-storage --cpp-storage-dir=%t/first %s
// RUN: firtool --emit-cpp --cpp-storage --cpp-storage-dir=%t/second %t/first/intention.mlir
// RUN: diff %t/first/storage_dpi.cpp %t/second/storage_dpi.cpp
// RUN: diff %t/first/storage_layout_0.hpp %t/second/storage_layout_0.hpp

module {
  // CHECK: "intention.storage"
  "intention.storage"() ({
    // CHECK: "intention.signal"
    %index = "intention.signal"() {id = 0 : i64,
      signal = {target = "~Top|Top>index", type = !firrtl.uint<7>}}
      : () -> !firrtl.uint<7>
    // CHECK: "intention.constant"
    %guard = "intention.constant"() {id = 1 : i64, bits = 1 : i1}
      : () -> !firrtl.uint<1>
    %result = "intention.read"(%index) {id = 0 : i64, ordinal = 0 : i64,
      result_ids = array<i64: 2>,
      result_signals = [{target = "~Top|Top>result", type = !firrtl.uint<65>}]}
      : (!firrtl.uint<7>) -> !firrtl.uint<65>
    // CHECK: "intention.write"
    "intention.write"(%guard, %index, %result) {id = 1 : i64, ordinal = 1 : i64}
      : (!firrtl.uint<1>, !firrtl.uint<7>, !firrtl.uint<65>) -> ()
  }) {sym_name = "storage_0", id = 0 : i64, entries = 72 : i64,
    entry = !firrtl.uint<65>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []}
    : () -> ()
}
