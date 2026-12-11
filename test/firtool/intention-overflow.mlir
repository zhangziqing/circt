// RUN: split-file %s %t
// RUN: firtool %t/top.fir --intention-input=%t/storage.mlir --intention-cpp-dir=%t/cpp | FileCheck %s --check-prefix=WIRED
// RUN: sed '/IntentionOverflowAnnotation/d' %t/top.fir > %t/missing.fir
// RUN: not firtool %t/missing.fir --intention-input=%t/storage.mlir --intention-cpp-dir=%t/missing-cpp 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: sed 's/"op": 0/"op": 1/' %t/top.fir > %t/wrong-op.fir
// RUN: not firtool %t/wrong-op.fir --intention-input=%t/storage.mlir --intention-cpp-dir=%t/wrong-cpp 2>&1 | FileCheck %s --check-prefix=MISSING

// WIRED: .overflow{{ *}}(overflow)
// MISSING: error: missing IntentionOverflowAnnotation for Storage query 0 operation 0

//--- top.fir
FIRRTL version 3.3.0
circuit Top : %[[
  {"class": "IntentionModel.IntentionOverflowAnnotation", "target": "~Top|Top>overflow", "storage": 0, "op": 0}
]]
  module Top :
    input clock : Clock
    input reset : UInt<1>
    output value : UInt<8>
    output valid : UInt<1>
    output overflow : UInt<1>
    connect value, UInt<8>(0)
    connect valid, UInt<1>(0)
    connect overflow, UInt<1>(0)

//--- storage.mlir
module {
  "intention.storage"() ({
    "intention.function"() ({
      firrtl.circuit "Predicate" {
        firrtl.module @Predicate(in %entry: !firrtl.uint<8>, out %result: !firrtl.uint<1>) {
          %true = firrtl.constant 1 : !firrtl.uint<1>
          firrtl.strictconnect %result, %true : !firrtl.uint<1>
        }
      }
    }) {sym_name = "predicate", id = 0 : i64, module_name = "Predicate", inputs = [!firrtl.uint<8>], output = !firrtl.uint<1>} : () -> ()
    %value, %valid = "intention.cam_query"() {id = 0 : i64, ordinal = 0 : i64, callee = @predicate, query = "ReadMatches", max_hits = 1 : i64, has_enable = false, result_ids = array<i64: 0, 1>, result_signals = [{target = "~Top|Top>value", type = !firrtl.uint<8>}, {target = "~Top|Top>valid", type = !firrtl.uint<1>}]} : () -> (!firrtl.uint<8>, !firrtl.uint<1>)
  }) {sym_name = "storage_0", id = 0 : i64, entries = 2 : i64, entry = !firrtl.uint<8>, packing = "chisel-asUInt-lsb-first-v1", instance_path = "~Top|Top",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>}, reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>}, synchronous = true, active_high = true, initialized = true,
    initial = [[{path = [], value = 0 : i8}], [{path = [], value = 0 : i8}]]} : () -> ()
}
