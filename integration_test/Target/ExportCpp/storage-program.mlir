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
def field_path(name):
    return [{"$type": "IntentionModel.BundleField", "name": name}]

field_shape = {"$type": "IntentionModel.BundleType", "fields": [
    ["flag", scalar(1)], ["data", scalar(129)]]}
field_layout = {"shape": field_shape, "totalWidth": 130,
                "leaves": [{"path": field_path(name), "offset": offset,
                            "width": width, "signed": False}
                           for name, offset, width in [("flag", 0, 1), ("data", 1, 129)]],
                "packing": "chisel-asUInt-lsb-first-v1"}
field_model = {
    **model, "id": identity(13), "entry": field_layout, "functions": [],
    "initial": {"$type": "IntentionModel.FieldInitialState", "fields": [[
        {"path": field_path("data"), "value": str((1 << 128) | 5)},
        {"path": field_path("flag"), "value": "0"}]] * 4},
    "values": [{"id": identity(i), "tpe": tpe} for i, tpe in enumerate(
        [scalar(1), scalar(3), scalar(129), scalar(1), field_shape])],
    "operations": [operation("ReadOp", 0, index=operand(1), result=identity(4)),
                   operation("ReadFieldOp", 1, index=operand(1), fieldPath=field_path("data"), result=identity(2)),
                   operation("ReadFieldOp", 2, index=operand(1), fieldPath=field_path("flag"), result=identity(3)),
                   operation("WriteFieldOp", 3, guard=operand(0), index=operand(1),
                             fieldPath=field_path("flag"), value=operand(0))]}
compile_model({**field_model, "operations": [operation("ReadFieldOp", 0, index=operand(1),
    fieldPath=[], result=identity(2))]}, False)
field_function = """FIRRTL version 3.3.0
circuit FieldTransform :
  module FieldTransform :
    input argument_0 : UInt<129>
    input argument_1 : UInt<1>
    output result : UInt<1>
    connect result, xor(bits(argument_0, 128, 128), argument_1)
"""
field_update = operation("UpdateFieldOp", 1, guard=operand(0),
    readFieldPath=field_path("data"), writeFieldPath=field_path("flag"),
    transform=identity(1), params=[operand(3)])
update_model = {**field_model, "schemaVersion": 8, "id": identity(14),
    "functions": [{"id": identity(1), "module": "FieldTransform", "chirrtl": field_function,
                   "inputs": [layout(129), layout(1)], "output": layout(1)}],
    "operations": [operation("WriteFieldOp", 0, guard=operand(0), index=operand(1),
                             fieldPath=field_path("data"), value=operand(2)), field_update]}
for change in [{"writeFieldPath": []}, {"readFieldPath": []},
               {"readFieldPath": field_path("missing")}, {"writeFieldPath": field_path("data")}]:
    compile_model({**update_model, "operations": [update_model["operations"][0],
        {**field_update, **change}]}, False)
compile_model({**update_model, "schemaVersion": 7}, False)
files = compile_model([model, field_model, update_model])
assert "next.updateField<1, 129, 0, 1>" in files["storage_dpi.cpp"]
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
for kind, fields in [("read_field", {"width": 129, "op": 1}),
                     ("batch", {"count": 3, "results": [130, 129, 1]})]:
    result = subprocess.run([firtool, "--emit-cpp", "--cpp-storage-abi"],
                            input=json.dumps({"kind": kind, "storage": 13, **fields}),
                            text=True, capture_output=True, check=True)
    source = json.loads(result.stdout)["source"]
    assert ("intention_storage_read_field_13_1" if kind == "read_field"
            else "[128:0] value_1") in source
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
  intention_storage_cycle_13(0, 1, 0, 0, 0);
  unsigned long long field[3]{}, full[3]{}, flag = 0;
  intention_storage_read_field_13_1(0, 1, &field[0], &field[1], &field[2]);
  assert(field[0] == 5 && field[1] == 0 && field[2] == 1);
  assert(intention_storage_read_field_13_2(0, 1) == 0);
  intention_storage_cycle_13(1, 0, 1, 0, 1);
  intention_storage_read_batch_13(0, 0, &full[0], &full[1], &full[2],
      0, &field[0], &field[1], &field[2], 0, &flag);
  assert(full[0] == 11 && full[1] == 0 && full[2] == 2);
  assert(field[0] == 5 && field[1] == 0 && field[2] == 1 && flag == 1);
  intention_storage_read_field_13_1(7, 0, &field[0], &field[1], &field[2]);
  assert(field[0] == 0 && field[1] == 0 && field[2] == 0);
  intention_storage_cycle_14(0, 1, 0, 0, 0, 0, 0, 0, 0);
  // The update reads old data, even after a same-cycle data write to zero.
  intention_storage_cycle_14(1, 0, 1, 0, 0, 0, 0, 1, 0);
  assert((storage_14[0].readField<0, 1>(0) == 1));
  assert(!static_cast<bool>(storage_14[0].readField<1, 129>(0)));
  assert((storage_14[0].readField<0, 1>(1) == 1));
  intention_storage_cycle_14(0, 0, 0, 0, 0, 0, 0, 1, 1);
  assert((storage_14[1].readField<0, 1>(0) == 1));
  assert((storage_14[1].readField<0, 1>(1) == 0));
}
