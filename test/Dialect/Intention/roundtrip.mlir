// RUN: circt-opt %s | circt-opt | FileCheck %s --check-prefix=PARSE
// RUN: firtool --emit-cpp --cpp-storage --cpp-storage-dir=%t/first %s
// RUN: FileCheck %s --check-prefix=IR --input-file=%t/first/intention.mlir
// RUN: firtool --emit-cpp --cpp-storage --cpp-storage-dir=%t/second %t/first/intention.mlir
// RUN: diff %t/first/storage_dpi.cpp %t/second/storage_dpi.cpp
// RUN: diff %t/first/storage_functions/function_0.hpp %t/second/storage_functions/function_0.hpp

// PARSE: "intention.storage"
// PARSE: "intention.function"
// PARSE: "intention.constant"
// PARSE: "intention.signal"
// PARSE: "intention.read_field"
// PARSE: "intention.write_field"
// IR: "intention.function"
// IR: firrtl.circuit "FieldIdentity"
// IR: "intention.update_field"
// IR-SAME: callee = @function_0
// IR: "intention.foreach_field"
// IR: callbacks.scala
module {
  "intention.storage"() ({
    "intention.function"() ({
      firrtl.circuit "FieldIdentity" {
        firrtl.module @FieldIdentity(in %entry: !firrtl.sint<65>, out %result: !firrtl.sint<65>) {
          firrtl.connect %result, %entry : !firrtl.sint<65>, !firrtl.sint<65>
        }
      }
    }) {sym_name = "function_0", id = 0 : i64, module_name = "FieldIdentity",
      inputs = [!firrtl.sint<65>], output = !firrtl.sint<65>} : () -> ()
    %index = "intention.constant"() {id = 0 : i64, bits = 0 : i1} : () -> !firrtl.uint<1>
    %guard = "intention.constant"() {id = 1 : i64, bits = 1 : i1} : () -> !firrtl.uint<1>
    %data = "intention.signal"() {id = 2 : i64,
      signal = {target = "~Top|Top>data", type = !firrtl.uint<65>}} : () -> !firrtl.sint<65>
    %read = "intention.read_field"(%index) {id = 0 : i64, ordinal = 0 : i64,
      field_path = ["data"], result_ids = array<i64: 3>,
      result_signals = [{target = "~Top|Top>read", type = !firrtl.uint<65>}]}
      : (!firrtl.uint<1>) -> !firrtl.sint<65>
    "intention.write_field"(%guard, %index, %data) {id = 1 : i64, ordinal = 1 : i64,
      field_path = ["data"]} : (!firrtl.uint<1>, !firrtl.uint<1>, !firrtl.sint<65>) -> ()
    "intention.update_field"(%guard) {id = 2 : i64, ordinal = 2 : i64,
      field_path = ["data"], callee = @function_0} : (!firrtl.uint<1>) -> () loc("callbacks.scala":42:1)
    %a, %b = "intention.foreach_field"() {id = 3 : i64, ordinal = 3 : i64,
      field_path = ["data"], callee = @function_0, result_ids = array<i64: 4, 5>,
      result_signals = [{target = "~Top|Top>a", type = !firrtl.uint<65>},
                        {target = "~Top|Top>b", type = !firrtl.uint<65>}]}
      : () -> (!firrtl.sint<65>, !firrtl.sint<65>)
  }) {sym_name = "storage_0", id = 0 : i64, entries = 2 : i64,
    entry = !firrtl.bundle<status: bundle<flag: uint<1>>, data: sint<65>>,
    packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = true,
    initial = [[{path = ["status", "flag"], value = 1 : i1}], []]} : () -> ()
}
