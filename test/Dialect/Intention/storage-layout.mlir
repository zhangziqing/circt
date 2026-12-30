// RUN: split-file %s %t
// RUN: firtool --emit-cpp --cpp-storage --cpp-storage-dir=%t/grouped %t/grouped.mlir
// RUN: FileCheck %s --input-file=%t/grouped/storage_layout_0.hpp
// RUN: firtool --emit-cpp --cpp-storage --cpp-storage-dir=%t/dynamic %t/dynamic.mlir
// RUN: FileCheck %s --check-prefix=DYNAMIC --input-file=%t/dynamic/storage_layout_1.hpp

// CHECK: struct layout_Storage_0 {
// CHECK: field_count = 6
// CHECK: widths[field_count]{128, 7, 7, 4, 3, 1}
// CHECK: offsets[field_count]{0, 128, 135, 142, 146, 149}
// CHECK: // group 0: .vmask;
// CHECK: // group 1: .y;
// CHECK: // group 2: .x;
// CHECK: // group 3: .pair.b .pair.a;
// CHECK: // group 4: .valid;
// CHECK: groups[field_count]{0, 1, 2, 3, 3, 4}

// DYNAMIC: struct layout_Storage_1 {
// DYNAMIC: groups[field_count]{0, 1, 2, 3}

//--- grouped.mlir
module {
  "intention.storage"() ({
    %index = "intention.constant"() {id = 0 : i64, bits = 0 : i1} : () -> !firrtl.uint<1>
    %guard = "intention.constant"() {id = 1 : i64, bits = 1 : i1} : () -> !firrtl.uint<1>
    %pair = "intention.signal"() {id = 2 : i64,
      signal = {target = "~Top|Top>pair", type = !firrtl.bundle<a: uint<3>, b: uint<4>>}}
      : () -> !firrtl.bundle<a: uint<3>, b: uint<4>>
    %x = "intention.signal"() {id = 3 : i64,
      signal = {target = "~Top|Top>x", type = !firrtl.uint<7>}} : () -> !firrtl.uint<7>
    %y = "intention.signal"() {id = 4 : i64,
      signal = {target = "~Top|Top>y", type = !firrtl.uint<7>}} : () -> !firrtl.uint<7>
    %read = "intention.read"(%index) {id = 0 : i64, ordinal = 0 : i64,
      result_ids = array<i64: 5>,
      result_signals = [{target = "~Top|Top>read",
        type = !firrtl.bundle<valid: uint<1>, pair: bundle<a: uint<3>, b: uint<4>>, x: uint<7>, y: uint<7>, vmask: uint<128>>}]}
      : (!firrtl.uint<1>) -> !firrtl.bundle<valid: uint<1>, pair: bundle<a: uint<3>, b: uint<4>>, x: uint<7>, y: uint<7>, vmask: uint<128>>
    "intention.write_field"(%guard, %index, %pair) {id = 1 : i64, ordinal = 1 : i64,
      field_path = ["pair"]}
      : (!firrtl.uint<1>, !firrtl.uint<1>, !firrtl.bundle<a: uint<3>, b: uint<4>>) -> ()
    "intention.write_field"(%guard, %index, %x) {id = 2 : i64, ordinal = 2 : i64,
      field_path = ["x"]} : (!firrtl.uint<1>, !firrtl.uint<1>, !firrtl.uint<7>) -> ()
    "intention.write_field"(%guard, %index, %y) {id = 3 : i64, ordinal = 3 : i64,
      field_path = ["y"]} : (!firrtl.uint<1>, !firrtl.uint<1>, !firrtl.uint<7>) -> ()
  }) {sym_name = "storage_0", id = 0 : i64, entries = 2 : i64,
    entry = !firrtl.bundle<valid: uint<1>, pair: bundle<a: uint<3>, b: uint<4>>, x: uint<7>, y: uint<7>, vmask: uint<128>>,
    packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []} : () -> ()
}

//--- dynamic.mlir
module {
  "intention.storage"() ({
    "intention.function"() ({
      firrtl.circuit "Dynamic" {
        firrtl.module @Dynamic(in %argument_0: !firrtl.vector<uint<3>, 4>,
                               in %index: !firrtl.uint<2>,
                               out %result: !firrtl.uint<3>) {
          %0 = firrtl.subaccess %argument_0[%index] : !firrtl.vector<uint<3>, 4>, !firrtl.uint<2>
          firrtl.strictconnect %result, %0 : !firrtl.uint<3>
        }
      }
    }) {sym_name = "fn0", id = 0 : i64, module_name = "Dynamic",
      inputs = [!firrtl.vector<uint<3>, 4>, !firrtl.uint<2>],
      output = !firrtl.uint<3>} : () -> ()
    %index = "intention.signal"() {id = 0 : i64,
      signal = {target = "~Top|Top>index", type = !firrtl.uint<2>}} : () -> !firrtl.uint<2>
    %out = "intention.foreach"(%index) {id = 0 : i64, ordinal = 0 : i64,
      callee = @fn0, result_ids = array<i64: 1>,
      result_signals = [{target = "~Top|Top>out", type = !firrtl.uint<3>}]}
      : (!firrtl.uint<2>) -> !firrtl.uint<3>
  }) {sym_name = "storage_1", id = 1 : i64, entries = 1 : i64,
    entry = !firrtl.vector<uint<3>, 4>,
    packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = false, initial = []} : () -> ()
}
