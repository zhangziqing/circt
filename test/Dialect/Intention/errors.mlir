// RUN: circt-opt %s -split-input-file -verify-diagnostics


module {
  // expected-error @+1 {{requires a nonnegative identity}}
  "intention.storage"() ({
    %index = "intention.signal"() {id = 0 : i64,
      signal = {target = "~Top|Top>index", type = !firrtl.uint<7>}}
      : () -> !firrtl.uint<7>
    %guard = "intention.constant"() {id = 1 : i64, bits = 1 : i1}
      : () -> !firrtl.uint<1>
    %result = "intention.read"(%index) {id = 0 : i64, ordinal = 0 : i64,
      result_ids = array<i64: 2>,
      result_signals = [{target = "~Top|Top>result", type = !firrtl.uint<65>}]}
      : (!firrtl.uint<7>) -> !firrtl.uint<65>
    "intention.write"(%guard, %index, %result) {id = 1 : i64, ordinal = 1 : i64}
      : (!firrtl.uint<1>, !firrtl.uint<7>, !firrtl.uint<65>) -> ()
  }) {sym_name = "storage_0", id = 0 : i64, entries = -1 : i64,
    entry = !firrtl.uint<65>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []}
    : () -> ()
}

// -----


module {
  "intention.storage"() ({
  // expected-error @+1 {{requires the original typed signal binding}}
    %index = "intention.signal"() {id = 0 : i64,
      signal = {target = "~Top|Top>index", type = !firrtl.sint<7>}}
      : () -> !firrtl.uint<7>
    %guard = "intention.constant"() {id = 1 : i64, bits = 1 : i1}
      : () -> !firrtl.uint<1>
    %result = "intention.read"(%index) {id = 0 : i64, ordinal = 0 : i64,
      result_ids = array<i64: 2>,
      result_signals = [{target = "~Top|Top>result", type = !firrtl.uint<65>}]}
      : (!firrtl.uint<7>) -> !firrtl.uint<65>
    "intention.write"(%guard, %index, %result) {id = 1 : i64, ordinal = 1 : i64}
      : (!firrtl.uint<1>, !firrtl.uint<7>, !firrtl.uint<65>) -> ()
  }) {sym_name = "storage_0", id = 0 : i64, entries = 72 : i64,
    entry = !firrtl.uint<65>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []}
    : () -> ()
}

// -----


module {
  "intention.storage"() ({
    %index = "intention.signal"() {id = 0 : i64,
      signal = {target = "~Top|Top>index", type = !firrtl.uint<7>}}
      : () -> !firrtl.uint<7>
    %guard = "intention.constant"() {id = 1 : i64, bits = 1 : i1}
      : () -> !firrtl.uint<1>
    %result = "intention.read"(%index) {id = 0 : i64, ordinal = 0 : i64,
      result_ids = array<i64: 2>,
      result_signals = [{target = "~Top|Top>result", type = !firrtl.uint<65>}]}
      : (!firrtl.uint<7>) -> !firrtl.uint<65>
  // expected-error @+1 {{Storage guard must be one bit}}
    "intention.write"(%result, %index, %result) {id = 1 : i64, ordinal = 1 : i64}
      : (!firrtl.uint<65>, !firrtl.uint<7>, !firrtl.uint<65>) -> ()
  }) {sym_name = "storage_0", id = 0 : i64, entries = 72 : i64,
    entry = !firrtl.uint<65>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []}
    : () -> ()
}

// -----


module {
  "intention.storage"() ({
    %index = "intention.signal"() {id = 0 : i64,
      signal = {target = "~Top|Top>index", type = !firrtl.uint<7>}}
      : () -> !firrtl.uint<7>
    %guard = "intention.constant"() {id = 1 : i64, bits = 1 : i1}
      : () -> !firrtl.uint<1>
    %result = "intention.read"(%index) {id = 0 : i64, ordinal = 0 : i64,
      result_ids = array<i64: 2>,
      result_signals = [{target = "~Top|Top>result", type = !firrtl.uint<65>}]}
      : (!firrtl.uint<7>) -> !firrtl.uint<65>
  // expected-error @+1 {{invalid Storage operation order}}
    "intention.write"(%guard, %index, %result) {id = 1 : i64, ordinal = 5 : i64}
      : (!firrtl.uint<1>, !firrtl.uint<7>, !firrtl.uint<65>) -> ()
  }) {sym_name = "storage_0", id = 0 : i64, entries = 72 : i64,
    entry = !firrtl.uint<65>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []}
    : () -> ()
}

// -----


module {
  "intention.storage"() ({
    %index = "intention.signal"() {id = 0 : i64,
      signal = {target = "~Top|Top>index", type = !firrtl.uint<7>}}
      : () -> !firrtl.uint<7>
    %guard = "intention.constant"() {id = 1 : i64, bits = 1 : i1}
      : () -> !firrtl.uint<1>
  // expected-error @+1 {{invalid or multiply defined Storage result}}
    %result = "intention.read"(%index) {id = 0 : i64, ordinal = 0 : i64,
      result_ids = array<i64: 0>,
      result_signals = [{target = "~Top|Top>result", type = !firrtl.uint<65>}]}
      : (!firrtl.uint<7>) -> !firrtl.uint<65>
    "intention.write"(%guard, %index, %result) {id = 1 : i64, ordinal = 1 : i64}
      : (!firrtl.uint<1>, !firrtl.uint<7>, !firrtl.uint<65>) -> ()
  }) {sym_name = "storage_0", id = 0 : i64, entries = 72 : i64,
    entry = !firrtl.uint<65>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []}
    : () -> ()
}

// -----


module {
  "intention.storage"() ({
    %index = "intention.signal"() {id = 0 : i64,
      signal = {target = "~Top|Top>index", type = !firrtl.uint<7>}}
      : () -> !firrtl.uint<7>
    %guard = "intention.constant"() {id = 1 : i64, bits = 1 : i1}
      : () -> !firrtl.uint<1>
  // expected-error @+1 {{invalid Storage field selection}}
    %result = "intention.read_field"(%index) {field_path = ["missing"],id = 0 : i64, ordinal = 0 : i64,
      result_ids = array<i64: 2>,
      result_signals = [{target = "~Top|Top>result", type = !firrtl.uint<65>}]}
      : (!firrtl.uint<7>) -> !firrtl.uint<65>
    "intention.write"(%guard, %index, %result) {id = 1 : i64, ordinal = 1 : i64}
      : (!firrtl.uint<1>, !firrtl.uint<7>, !firrtl.uint<65>) -> ()
  }) {sym_name = "storage_0", id = 0 : i64, entries = 72 : i64,
    entry = !firrtl.uint<65>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []}
    : () -> ()
}
