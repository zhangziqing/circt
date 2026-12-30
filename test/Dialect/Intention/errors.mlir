// RUN: circt-opt %s -split-input-file -verify-diagnostics

module {
  "intention.storage"() ({
    %index = "intention.constant"() {id = 0 : i64, bits = 0 : i1}
      : () -> !firrtl.uint<1>
    // expected-error @+1 {{field_path is only valid for field-specific Storage operations}}
    %result = "intention.read"(%index) {field_path = ["data"],
      id = 0 : i64, ordinal = 0 : i64, result_ids = array<i64: 1>,
      result_signals = [{target = "~Top|Top>result", type = !firrtl.uint<8>}]}
      : (!firrtl.uint<1>) -> !firrtl.uint<8>
  }) {sym_name = "storage_0", id = 0 : i64, entries = 1 : i64,
    entry = !firrtl.bundle<data: uint<8>, pad: uint<8>>,
    packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []}
    : () -> ()
}

// -----

module {
  // expected-error @+1 {{invalid Storage reset field or value}}
  "intention.storage"() ({
  ^bb0:
  }) {sym_name = "storage_0", id = 0 : i64,
    entries = 1 : i64, entry = !firrtl.vector<uint<8>, 1>,
    packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = true,
    initial = [[{path = [0 : i32], value = 5 : i8},
                {path = [0 : i64], value = 9 : i8}]]} : () -> ()
}

// -----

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
    // expected-error @+1 {{invalid captured Storage callback entry input}}
    "intention.function"() ({
      firrtl.circuit "PackedEntry" {
        firrtl.module @PackedEntry(in %entry: !firrtl.uint<8>, out %result: !firrtl.uint<1>) {
          %c = firrtl.constant 1 : !firrtl.uint<1>
          firrtl.strictconnect %result, %c : !firrtl.uint<1>
        }
      }
    }) {sym_name = "fn0", id = 0 : i64, module_name = "PackedEntry",
      inputs = [!firrtl.bundle<a: uint<8>>], output = !firrtl.uint<1>} : () -> ()
  }) {sym_name = "storage_0", id = 0 : i64, entries = 1 : i64,
    entry = !firrtl.bundle<a: uint<8>>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []}
    : () -> ()
}
