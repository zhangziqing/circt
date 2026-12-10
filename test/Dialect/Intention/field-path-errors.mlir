// RUN: circt-opt %s -split-input-file -verify-diagnostics

module {
  "intention.storage"() ({
    %index = "intention.constant"() {id = 0 : i64, bits = 0 : i1}
      : () -> !firrtl.uint<1>
    // expected-error @+1 {{invalid Storage field selection}}
    %result = "intention.read_field"(%index) {id = 0 : i64, ordinal = 0 : i64,
      field_path = [-1 : si1], result_ids = array<i64: 1>,
      result_signals = [{target = "~Top|Top>result", type = !firrtl.uint<8>}]}
      : (!firrtl.uint<1>) -> !firrtl.uint<8>
  }) {sym_name = "storage_0", id = 0 : i64, entries = 1 : i64,
    entry = !firrtl.vector<uint<8>, 2>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []}
    : () -> ()
}

// -----

module {
  "intention.storage"() ({
    %index = "intention.constant"() {id = 0 : i64, bits = 0 : i1}
      : () -> !firrtl.uint<1>
    // expected-error @+1 {{invalid Storage field selection}}
    %result = "intention.read_field"(%index) {id = 0 : i64, ordinal = 0 : i64,
      field_path = [2 : ui2], result_ids = array<i64: 1>,
      result_signals = [{target = "~Top|Top>result", type = !firrtl.uint<8>}]}
      : (!firrtl.uint<1>) -> !firrtl.uint<8>
  }) {sym_name = "storage_0", id = 0 : i64, entries = 1 : i64,
    entry = !firrtl.vector<uint<8>, 2>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []}
    : () -> ()
}

// -----

module {
  // expected-error @+1 {{invalid Storage reset field or value}}
  "intention.storage"() ({
    %index = "intention.constant"() {id = 0 : i64, bits = 0 : i1}
      : () -> !firrtl.uint<1>
  }) {sym_name = "storage_0", id = 0 : i64, entries = 1 : i64,
    entry = !firrtl.vector<uint<8>, 2>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = true,
    initial = [[{path = [-1 : si1], value = 9 : i8}]]} : () -> ()
}

// -----

module {
  // expected-error @+1 {{invalid Storage reset field or value}}
  "intention.storage"() ({
    %index = "intention.constant"() {id = 0 : i64, bits = 0 : i1}
      : () -> !firrtl.uint<1>
  }) {sym_name = "storage_0", id = 0 : i64, entries = 1 : i64,
    entry = !firrtl.vector<uint<8>, 2>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = true,
    initial = [[{path = [2 : ui2], value = 9 : i8}]]} : () -> ()
}
