// REQUIRES: verilator
// RUN: split-file %s %t
// RUN: %PYTHON% %t/check.py firtool %t

//--- check.py
import os
import pathlib
import subprocess
import sys

firtool, directory = sys.argv[1:]
directory = pathlib.Path(directory)
contract = (directory / "storage.mlir").read_text()
(directory / "capture.mlir").write_text("module {\n" + "\n".join(
    contract.replace("STORAGE", str(i)).replace("OWNER", owner)
    for i, owner in enumerate(["a", "b"])) + "\n}\n")
for batch in [False, True]:
    output = directory / ("batch" if batch else "read")
    subprocess.run([firtool, str(directory / "top.fir"),
                    "--intention-input=" + str(directory / "capture.mlir"),
                    "--intention-cpp-dir=" + str(output / "cpp"),
                    "--split-verilog", "-o", str(output / "rtl")] +
                   (["--intention-batch-reads"] if batch else []), check=True)
    subprocess.run(["verilator", "--cc", "--exe", "--build", "-j", "1",
                    "--top-module", "Top", "--Mdir", str(output / "obj"),
                    "-CFLAGS", "-std=c++17", "-Wno-fatal",
                    *map(str, (output / "rtl").glob("*.sv")),
                    str(output / "cpp/storage_dpi.cpp"),
                    str(directory / "check.cpp")], check=True,
                   env={**os.environ, "CCACHE_DISABLE": "1"})
    subprocess.run([str(output / "obj/VTop")], check=True)

//--- top.fir
FIRRTL version 3.3.0
circuit Top :
  module Top :
    input clock : Clock
    input reset : UInt<1>
    input guard : UInt<1>
    input index : UInt<2>
    input data : UInt<65>
    output first : UInt<65>
    output second : UInt<65>
    output sampled : UInt<65>
    inst a of Child
    inst b of Child
    connect a.clock, clock
    connect a.reset, reset
    connect a.guard, guard
    connect a.index, index
    connect a.data, data
    connect b.clock, clock
    connect b.reset, reset
    connect b.guard, guard
    connect b.index, index
    connect b.data, not(data)
    connect first, a.value
    connect second, b.value
    connect sampled, a.sampled
  module Child :
    input clock : Clock
    input reset : UInt<1>
    input guard : UInt<1>
    input index : UInt<2>
    input data : UInt<65>
    output value : UInt<65>
    output sampled : UInt<65>
    wire result : UInt<65>
    connect result, UInt<1>(0)
    connect value, result
    reg sample : UInt<65>, clock
    connect sample, result
    connect sampled, sample

//--- storage.mlir
  "intention.storage"() ({
    %guard = "intention.signal"() {id = 0 : i64, signal = {target = "~Top|Top/OWNER:Child>guard", type = !firrtl.uint<1>}} : () -> !firrtl.uint<1>
    %index = "intention.signal"() {id = 1 : i64, signal = {target = "~Top|Top/OWNER:Child>index", type = !firrtl.uint<2>}} : () -> !firrtl.uint<2>
    %data = "intention.signal"() {id = 2 : i64, signal = {target = "~Top|Top/OWNER:Child>data", type = !firrtl.uint<65>}} : () -> !firrtl.uint<65>
    "intention.write"(%guard, %index, %data) {id = 0 : i64, ordinal = 0 : i64} : (!firrtl.uint<1>, !firrtl.uint<2>, !firrtl.uint<65>) -> ()
    %result = "intention.read"(%index) {id = 1 : i64, ordinal = 1 : i64, result_ids = array<i64: 3>, result_signals = [{target = "~Top|Top/OWNER:Child>result", type = !firrtl.uint<65>}]} : (!firrtl.uint<2>) -> !firrtl.uint<65>
  }) {sym_name = "storage_STORAGE", id = STORAGE : i64, entries = 4 : i64, entry = !firrtl.uint<65>, packing = "chisel-asUInt-lsb-first-v1", instance_path = "~Top|Top/OWNER:Child",
    clock = {target = "~Top|Top/OWNER:Child>clock", type = !firrtl.uint<1>}, reset = {target = "~Top|Top/OWNER:Child>reset", type = !firrtl.uint<1>}, synchronous = true, active_high = true, initialized = true,
    initial = [[{path = [], value = 0 : i65}], [{path = [], value = 0 : i65}], [{path = [], value = 0 : i65}], [{path = [], value = 0 : i65}]]} : () -> ()

//--- check.cpp
#include "VTop.h"
#include "verilated.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <random>

int main() {
  VTop dut;
  std::mt19937_64 random(42);
  std::array<uint64_t, 4> first{}, second{};
  std::array<unsigned, 4> firstHigh{}, secondHigh{};
  auto low = [](auto &words) {
    return uint64_t(words[0]) | uint64_t(words[1]) << 32;
  };
  for (unsigned cycle = 0; cycle < 256; ++cycle) {
    dut.clock = 0;
    dut.reset = cycle % 17 == 0;
    dut.guard = cycle % 3 != 0;
    dut.index = random() % 4;
    auto data = random();
    unsigned high = random() & 1;
    dut.data[0] = data;
    dut.data[1] = data >> 32;
    dut.data[2] = high;
    dut.eval();
    auto sampled = first[dut.index];
    auto sampledHigh = firstHigh[dut.index];
    if (dut.reset) {
      first.fill(0); second.fill(0);
      firstHigh.fill(0); secondHigh.fill(0);
    } else if (dut.guard) {
      first[dut.index] = data; firstHigh[dut.index] = high;
      second[dut.index] = ~data; secondHigh[dut.index] = high ^ 1;
    }
    dut.clock = 1;
    dut.eval();
    assert(low(dut.first) == first[dut.index]);
    assert(dut.first[2] == firstHigh[dut.index]);
    assert(low(dut.second) == second[dut.index]);
    assert(dut.second[2] == secondHigh[dut.index]);
    if (cycle)
      assert(low(dut.sampled) == sampled && dut.sampled[2] == sampledHigh);
  }
}
