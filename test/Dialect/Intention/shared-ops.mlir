// RUN: circt-opt %s | circt-opt | FileCheck %s

// CHECK: "intention.function"
// CHECK: sym_name = "zero_arg"
// CHECK: "intention.function"
// CHECK: sym_name = "packed_input"
// CHECK: "intention.signal"
// CHECK: "intention.constant"
// CHECK: "intention.storage"
module {
  "intention.function"() ({
    firrtl.circuit "ZeroArg" {
      firrtl.module @ZeroArg(out %result: !firrtl.uint<1>) {
        %c = firrtl.constant 1 : !firrtl.uint<1>
        firrtl.strictconnect %result, %c : !firrtl.uint<1>
      }
    }
  }) {sym_name = "zero_arg", id = 0 : i64, module_name = "ZeroArg",
    inputs = [], output = !firrtl.uint<1>} : () -> ()
  "intention.function"() ({
    firrtl.circuit "PackedInput" {
      firrtl.module @PackedInput(in %arg: !firrtl.uint<8>, out %result: !firrtl.uint<1>) {
        %c = firrtl.constant 0 : !firrtl.uint<1>
        firrtl.strictconnect %result, %c : !firrtl.uint<1>
      }
    }
  }) {sym_name = "packed_input", id = 1 : i64, module_name = "PackedInput",
    inputs = [!firrtl.bundle<a: uint<8>>], output = !firrtl.uint<1>} : () -> ()
  %sig = "intention.signal"() {id = 0 : i64,
    signal = {target = "~Top|Top>sig", type = !firrtl.uint<8>}} : () -> !firrtl.uint<8>
  %cst = "intention.constant"() {id = 1 : i64, bits = 3 : i8} : () -> !firrtl.uint<8>
  "intention.storage"() ({
  ^bb0:
  }) {sym_name = "storage_0", id = 0 : i64, entries = 1 : i64,
    entry = !firrtl.uint<8>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []}
    : () -> ()
}
