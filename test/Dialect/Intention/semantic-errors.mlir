// RUN: circt-opt %s -split-input-file -verify-diagnostics

module {
  "intention.storage"() ({
    %guard = "intention.constant"() {id = 0 : i64, bits = 0 : i8} : () -> !firrtl.uint<8>
    %index = "intention.constant"() {id = 1 : i64, bits = 0 : i1} : () -> !firrtl.uint<1>
    // expected-error @+1 {{Storage guard must be one bit}}
    "intention.write"(%guard, %index, %guard) {id = 0 : i64, ordinal = 0 : i64}
      : (!firrtl.uint<8>, !firrtl.uint<1>, !firrtl.uint<8>) -> ()
  }) {sym_name = "storage_0", id = 0 : i64, entries = 2 : i64,
    entry = !firrtl.uint<8>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []} : () -> ()
}

// -----

module {
  "intention.storage"() ({
    "intention.function"() ({^bb0:}) {sym_name = "function_0", id = 0 : i64,
      module_name = "Callback", inputs = [!firrtl.uint<4>], output = !firrtl.uint<8>,
      source_file = "callback.fir"} : () -> ()
    %guard = "intention.constant"() {id = 0 : i64, bits = 1 : i1} : () -> !firrtl.uint<1>
    // expected-error @+1 {{invalid Storage callback signature}}
    "intention.update"(%guard) {id = 0 : i64, ordinal = 0 : i64, callee = @function_0}
      : (!firrtl.uint<1>) -> ()
  }) {sym_name = "storage_0", id = 0 : i64, entries = 2 : i64,
    entry = !firrtl.uint<8>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []} : () -> ()
}

// -----

module {
  "intention.storage"() ({
    "intention.function"() ({^bb0:}) {sym_name = "function_0", id = 0 : i64,
      module_name = "Callback", inputs = [!firrtl.uint<8>], output = !firrtl.uint<1>,
      source_file = "callback.fir"} : () -> ()
    %guard = "intention.constant"() {id = 0 : i64, bits = 1 : i1} : () -> !firrtl.uint<1>
    // expected-error @+1 {{invalid Storage update result}}
    "intention.update"(%guard) {id = 0 : i64, ordinal = 0 : i64, callee = @function_0}
      : (!firrtl.uint<1>) -> ()
  }) {sym_name = "storage_0", id = 0 : i64, entries = 2 : i64,
    entry = !firrtl.uint<8>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []} : () -> ()
}

// -----

module {
  "intention.storage"() ({
    "intention.function"() ({^bb0:}) {sym_name = "function_0", id = 0 : i64,
      module_name = "Callback", inputs = [!firrtl.uint<8>], output = !firrtl.uint<8>,
      source_file = "callback.fir"} : () -> ()
    // expected-error @+1 {{invalid Storage query result count}}
    %result = "intention.foreach"() {id = 0 : i64, ordinal = 0 : i64,
      callee = @function_0, result_ids = array<i64: 0>,
      result_signals = [{target = "~Top|Top>result", type = !firrtl.uint<8>}]}
      : () -> !firrtl.uint<8>
  }) {sym_name = "storage_0", id = 0 : i64, entries = 2 : i64,
    entry = !firrtl.uint<8>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []} : () -> ()
}

// -----

module {
  "intention.storage"() ({
    "intention.function"() ({^bb0:}) {sym_name = "function_0", id = 0 : i64,
      module_name = "Callback", inputs = [!firrtl.uint<8>], output = !firrtl.uint<8>,
      source_file = "callback.fir"} : () -> ()
    // expected-error @+1 {{invalid Storage query result type}}
    %a, %b = "intention.foreach"() {id = 0 : i64, ordinal = 0 : i64,
      callee = @function_0, result_ids = array<i64: 0, 1>,
      result_signals = [{target = "~Top|Top>a", type = !firrtl.uint<4>},
                        {target = "~Top|Top>b", type = !firrtl.uint<4>}]}
      : () -> (!firrtl.uint<4>, !firrtl.uint<4>)
  }) {sym_name = "storage_0", id = 0 : i64, entries = 2 : i64,
    entry = !firrtl.uint<8>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []} : () -> ()
}
