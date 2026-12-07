// RUN: split-file %s %t
// RUN: %PYTHON% %t/check.py firtool c++ %t

//--- check.py
import json
import pathlib
import subprocess
import sys

firtool, compiler, directory = sys.argv[1:]
directory = pathlib.Path(directory)

def identity(value):
    return {"value": value}

def operand(value):
    return {"value": identity(value)}

def scalar(width):
    return {"$type": "IntentionModel.UIntType", "width": width}

def layout(width):
    return {"shape": scalar(width), "totalWidth": width,
            "leaves": [{"path": [], "offset": 0, "width": width, "signed": False}],
            "packing": "chisel-asUInt-lsb-first-v1"}

def operation(kind, number, **fields):
    return {"$type": "IntentionModel." + kind, "id": identity(number),
            "ordinal": number, **fields}

function = """FIRRTL version 3.3.0
circuit Transform :
  module Transform :
    input argument_0 : UInt<129>
    input argument_1 : UInt<129>
    output result : UInt<129>
    connect result, xor(argument_0, argument_1)
"""
model = {
    "schemaVersion": 7, "id": identity(0), "entries": 4, "entry": layout(129),
    "reset": {"synchronous": True, "activeHigh": True},
    "initial": {"$type": "IntentionModel.FieldInitialState",
                "fields": [[{"path": [], "value": str((1 << 128) | 5)}]] * 4},
    "values": [{"id": identity(i), "tpe": scalar(width)}
               for i, width in enumerate([1, 3, 129, 129] + [129] * 5)],
    "functions": [{"id": identity(0), "module": "Transform", "chirrtl": function,
                   "inputs": [layout(129), layout(129)], "output": layout(129)}],
    "operations": [
        operation("WriteOp", 0, guard=operand(0), index=operand(1), value=operand(2)),
        operation("UpdateOp", 1, guard=operand(0), transform=identity(0), params=[operand(3)]),
        operation("ForeachOp", 2, transform=identity(0), params=[operand(3)],
                  results=[identity(i) for i in range(4, 8)]),
        operation("ReadOp", 3, index=operand(1), result=identity(8))]
}

def compile_model(value, success=True):
    result = subprocess.run([firtool, "--emit-cpp", "--cpp-storage"],
                            input=json.dumps(value), text=True, capture_output=True)
    assert (result.returncode == 0) == success, result.stderr
    if success:
        return json.loads(result.stdout)["files"]
    assert not result.stdout

files = compile_model(model)
assert files == compile_model([model])
plain = {**model, "operations": [model["operations"][0]], "functions": []}
without_functions = {key: value for key, value in plain.items() if key != "functions"}
assert "storage_functions.hpp" not in compile_model(without_functions)
compile_model({**plain, "functions": None}, False)
second = {**model, "id": identity(12)}
assert compile_model([model, second]) == compile_model([second, model])
assert json.loads(files["storage-0.json"]) == model
for name, source in files.items():
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
(directory / "svdpi.h").write_text("using svBit = unsigned char;\n")
subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                "-I" + str(directory), str(directory / "check.cpp"),
                "-o", str(directory / "check")], check=True)
subprocess.run([str(directory / "check")], check=True)
request = {"kind": "query", "storage": "0", "op": 2.0, "function": "0",
           "parameters": [129], "results": [129] * 4}
reply = subprocess.run([firtool, "--emit-cpp", "--cpp-storage-abi"],
                       input=json.dumps(request), text=True, capture_output=True, check=True)
abi = json.loads(reply.stdout)
assert [field["offset"] for field in abi["fields"]] == [0, 192, 384, 576]
assert abi["words"] == 12
cycle = {"kind": "cycle", "storage": 0, "ports": [
    {"name": "reset", "width": 1}, {"name": "guard_0", "width": 1},
    {"name": "index_0", "width": 3}, {"name": "value_0", "width": 129},
    {"name": "function_guard_1", "width": 1},
    {"name": "function_parameter_1_0", "width": 129}], "guards": ["reset", "guard_0"]}
def cycle_source(ports):
    reply = subprocess.run([firtool, "--emit-cpp", "--cpp-storage-abi"],
                           input=json.dumps({**cycle, "ports": ports}),
                           text=True, capture_output=True, check=True)
    return json.loads(reply.stdout)["source"]
assert cycle_source(cycle["ports"]) == cycle_source(list(reversed(cycle["ports"])))
for change in [{"schemaVersion": 5}, {"entries": 0}, {"entry": layout(0)},
               {"functions": model["functions"] * 2}]:
    compile_model({**model, **change}, False)
bad_function = {**model["functions"][0], "chirrtl": function.replace(
    "    connect result,", "    reg state : UInt<1>, clock\n    connect result,")}
compile_model({**model, "functions": [bad_function]}, False)
compile_model({**model, "functions": [{**model["functions"][0], "module": "invalid-name"}]}, False)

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
