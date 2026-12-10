// RUN: split-file %s %t
// RUN: circt-opt %t/model.mlir -o %t/roundtrip.mlir
// RUN: firtool --emit-cpp --cpp-storage --cpp-storage-dir=%t/first %t/roundtrip.mlir
// RUN: firtool --emit-cpp --cpp-storage --cpp-storage-dir=%t/second %t/first/intention.mlir
// RUN: diff %t/first/storage_dpi.cpp %t/second/storage_dpi.cpp
// RUN: c++ -std=c++17 -Wall -Wextra -Werror -I%t -I%t/first %t/check.cpp -o %t/check
// RUN: %t/check

//--- model.mlir
module {
  "intention.storage"() ({
    %index = "intention.constant"() {id = 0 : i64, bits = 0 : i1}
      : () -> !firrtl.uint<1>
    %a = "intention.read_field"(%index) {id = 0 : i64, ordinal = 0 : i64,
      field_path = [0 : si32], result_ids = array<i64: 1>,
      result_signals = [{target = "~Top|Top>a", type = !firrtl.uint<8>}]}
      : (!firrtl.uint<1>) -> !firrtl.uint<8>
    %b = "intention.read_field"(%index) {id = 1 : i64, ordinal = 1 : i64,
      field_path = [1 : ui64], result_ids = array<i64: 2>,
      result_signals = [{target = "~Top|Top>b", type = !firrtl.uint<8>}]}
      : (!firrtl.uint<1>) -> !firrtl.uint<8>
    %c = "intention.read_field"(%index) {id = 2 : i64, ordinal = 2 : i64,
      field_path = [1 : ui1], result_ids = array<i64: 3>,
      result_signals = [{target = "~Top|Top>c", type = !firrtl.uint<8>}]}
      : (!firrtl.uint<1>) -> !firrtl.uint<8>
    %d = "intention.read_field"(%index) {id = 3 : i64, ordinal = 3 : i64,
      field_path = [1 : ui2], result_ids = array<i64: 4>,
      result_signals = [{target = "~Top|Top>d", type = !firrtl.uint<8>}]}
      : (!firrtl.uint<1>) -> !firrtl.uint<8>
  }) {sym_name = "storage_0", id = 0 : i64, entries = 1 : i64,
    entry = !firrtl.vector<uint<8>, 2>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = true,
    initial = [[{path = [0 : si32], value = 5 : i8},
                {path = [1 : ui1], value = 9 : i8}]]} : () -> ()
}

//--- svdpi.h
using svBit = unsigned char;

//--- check.cpp
#include "storage_dpi.cpp"
#include <cassert>

int main() {
  intention_storage_cycle_0(0, 1);
  assert(intention_storage_read_field_0_0(0, 1) == 5);
  assert(intention_storage_read_field_0_1(0, 1) == 9);
  assert(intention_storage_read_field_0_2(0, 1) == 9);
  assert(intention_storage_read_field_0_3(0, 1) == 9);
}
