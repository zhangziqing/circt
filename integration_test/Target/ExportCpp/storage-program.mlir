// RUN: split-file %s %t
// RUN: %PYTHON% %t/check.py firtool c++ %t

//--- check.py
import json
import pathlib
import subprocess
import sys

firtool, compiler, directory = sys.argv[1:]
directory = pathlib.Path(directory)
model = (directory / "model.mlir").read_text()
sequence = 0

def compile_model(body):
    global sequence
    sequence += 1
    source = directory / f"input-{sequence}.mlir"
    output = directory / f"output-{sequence}"
    source.write_text("module {\n" + body + "\n}\n")
    result = subprocess.run([firtool, "--emit-cpp", "--cpp-storage",
                             "--cpp-storage-dir=" + str(output), str(source)],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert not result.stdout
    return {str(p.relative_to(output)): p.read_text()
            for p in output.rglob("*") if p.is_file()}

files = compile_model(model.replace("STORAGE", "0"))
assert "firrtl.circuit" in files["intention.mlir"]
assert "source_file" not in files["intention.mlir"]
for name, source in files.items():
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
(directory / "svdpi.h").write_text("using svBit = unsigned char;\n")
subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                "-I" + str(directory), str(directory / "check.cpp"),
                "-o", str(directory / "check")], check=True)
subprocess.run([str(directory / "check")], check=True)
requests = [
    ('"intention.bridge_read"() {storage = 0 : i64, op = 3 : i64, width = 129 : i64}',
     "StorageReadBridge_0_3.sv"),
    ('"intention.bridge_batch"() {storage = 0 : i64, widths = array<i64: 129>}',
     "StorageReadBatchBridge_0.sv"),
    ('"intention.bridge_query"() {storage = 0 : i64, op = 2 : i64, function = 0 : i64,'
     ' parameters = array<i64: 129>, results = array<i64: 129, 129, 129, 129>,'
     ' overflow = false}', "StorageFunctionQuery_0_2_fn_0.sv"),
    ('"intention.bridge_cycle"() {storage = 0 : i64, ports = ['
     '{name = "reset", width = 1 : i64}, {name = "function_parameter_1_0", width = 129 : i64},'
     '{name = "value_0", width = 129 : i64}, {name = "index_0", width = 3 : i64},'
     '{name = "function_guard_1", width = 1 : i64}, {name = "guard_0", width = 1 : i64}],'
     ' guards = ["reset", "guard_0", "function_guard_1"]}', "StorageCycleBridge_0.sv"),
]
for request, name in requests:
    bridge = compile_model(request + " : () -> ()")
    assert bridge[name] == files[name], name
    summary = json.loads(bridge["bridge.json"])
    assert summary["name"] + ".sv" == name
    if name.startswith("StorageFunctionQuery"):
        assert summary["fields"] == [{"width": 129, "offset": i * 192} for i in range(4)]
        assert summary["words"] == 12
field_bridge = compile_model('"intention.bridge_read_field"() {storage = 0 : i64,'
                            ' op = 3 : i64, width = 65 : i64} : () -> ()')
assert "intention_storage_read_field_0_3" in field_bridge["StorageReadBridge_0_3.sv"]
//--- function.fir
FIRRTL version 3.3.0
circuit Transform :
  module Transform :
    input argument_0 : UInt<129>
    input argument_1 : UInt<129>
    output result : UInt<129>
    connect result, xor(argument_0, argument_1)

//--- model.mlir
  "intention.storage"() ({
    "intention.function"() ({^bb0:}) {sym_name = "function_0", id = 0 : i64,
      module_name = "Transform", source_file = "function.fir",
      inputs = [!firrtl.uint<129>, !firrtl.uint<129>], output = !firrtl.uint<129>} : () -> ()
    %guard = "intention.signal"() {id = 0 : i64,
      signal = {target = "~Top|Top>guard", type = !firrtl.uint<1>}} : () -> !firrtl.uint<1>
    %index = "intention.signal"() {id = 1 : i64,
      signal = {target = "~Top|Top>index", type = !firrtl.uint<3>}} : () -> !firrtl.uint<3>
    %value = "intention.signal"() {id = 2 : i64,
      signal = {target = "~Top|Top>value", type = !firrtl.uint<129>}} : () -> !firrtl.uint<129>
    %param = "intention.signal"() {id = 3 : i64,
      signal = {target = "~Top|Top>param", type = !firrtl.uint<129>}} : () -> !firrtl.uint<129>
    "intention.write"(%guard, %index, %value) {id = 0 : i64, ordinal = 0 : i64}
      : (!firrtl.uint<1>, !firrtl.uint<3>, !firrtl.uint<129>) -> ()
    "intention.update"(%guard, %param) {id = 1 : i64, ordinal = 1 : i64,
      callee = @function_0} : (!firrtl.uint<1>, !firrtl.uint<129>) -> ()
    %a, %b, %c, %d = "intention.foreach"(%param) {id = 2 : i64, ordinal = 2 : i64,
      callee = @function_0, result_ids = array<i64: 4, 5, 6, 7>, result_signals = [
        {target = "~Top|Top>a", type = !firrtl.uint<129>},
        {target = "~Top|Top>b", type = !firrtl.uint<129>},
        {target = "~Top|Top>c", type = !firrtl.uint<129>},
        {target = "~Top|Top>d", type = !firrtl.uint<129>}]}
      : (!firrtl.uint<129>) -> (!firrtl.uint<129>, !firrtl.uint<129>, !firrtl.uint<129>, !firrtl.uint<129>)
    %read = "intention.read"(%index) {id = 3 : i64, ordinal = 3 : i64,
      result_ids = array<i64: 8>,
      result_signals = [{target = "~Top|Top>read", type = !firrtl.uint<129>}]}
      : (!firrtl.uint<3>) -> !firrtl.uint<129>
  }) {sym_name = "storage_STORAGE", id = STORAGE : i64, entries = 4 : i64,
    entry = !firrtl.uint<129>, packing = "chisel-asUInt-lsb-first-v1",
    clock = {target = "~Top|Top>clock", type = !firrtl.uint<1>},
    reset = {target = "~Top|Top>reset", type = !firrtl.uint<1>},
    synchronous = true, active_high = true, initialized = true,
    initial = [[{path = [], value = 340282366920938463463374607431768211461 : i129}],
               [{path = [], value = 340282366920938463463374607431768211461 : i129}],
               [{path = [], value = 340282366920938463463374607431768211461 : i129}],
               [{path = [], value = 340282366920938463463374607431768211461 : i129}]]} : () -> ()

//--- check.cpp
#include "storage_dpi.cpp"
#include <cassert>

static std::array<std::uint64_t, 3> read(unsigned index, bool epoch) {
  unsigned long long a, b, c;
  intention_storage_read_0(index, epoch, &a, &b, &c);
  return {a, b, c};
}
int main() {
  // Reset is sampled after ordered writes; a full update reads committed state.
  intention_storage_cycle_0(0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0);
  for (unsigned i = 0; i < 4; ++i)
    assert((read(i, true) == std::array<std::uint64_t, 3>{5, 0, 1}));
  intention_storage_cycle_0(1, 0, 1, 0, 100, 200, 0, 1, 7, 9, 1);
  for (unsigned i = 0; i < 4; ++i)
    assert((read(i, false) == std::array<std::uint64_t, 3>{5 ^ 7, 9, 0}));
  assert((read(7, false) == std::array<std::uint64_t, 3>{}));
  unsigned long long values[12]{};
  svBit overflow = 1;
  intention_storage_query_0_2(0, 7, 9, 1, &values[0], &values[1], &values[2],
      &values[3], &values[4], &values[5], &values[6], &values[7], &values[8],
      &values[9], &values[10], &values[11], &overflow);
  assert(!overflow);
  for (unsigned i = 0; i < 4; ++i) {
    assert(values[3 * i] == 5 && values[3 * i + 1] == 0);
    assert(values[3 * i + 2] == 1);
  }
  intention_storage_cycle_0(0, 1, 1, 0, 100, 200, 0, 1, 7, 9, 1);
  assert((read(0, true) == std::array<std::uint64_t, 3>{5, 0, 1}));
}
