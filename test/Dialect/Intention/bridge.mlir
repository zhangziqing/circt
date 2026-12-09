// RUN: firtool --emit-cpp --cpp-storage --cpp-storage-dir=%t %s
// RUN: FileCheck %s --input-file=%t/bridge.mlir

// CHECK: field_offsets = array<i64: 0, 64, 193>
// CHECK-SAME: field_widths = array<i64: 1, 129, 1>
// CHECK-SAME: name = "StorageFunctionQuery_0_1_fn_0"
// CHECK-SAME: words = 4 : i64
module {
  "intention.bridge"() {kind = "query", storage = 0 : i64, op = 1 : i64,
    function = 0 : i64, parameters = array<i64: 129>,
    results = array<i64: 1, 129, 1>, overflow = true} : () -> ()
}
