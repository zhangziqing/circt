#!/usr/bin/env python3
# RUN: %PYTHON% %s firtool clang++
# REQUIRES: python, clang-asan
"""Compile generated C++ functions and compare them with Python bit-vector references."""

import itertools
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def mask(width):
    return (1 << width) - 1


def signed(value, width):
    value &= mask(width)
    sign_bit = 1 << (width - 1)
    return value - (1 << width) if value & sign_bit else value


def make_case(name, input_types, output_type, expression, output_width, reference,
              vectors):
    widths = [int(type_name.split("<")[1].split(">")[0]) for type_name in input_types]
    return {
        "name": name,
        "input_types": input_types,
        "widths": widths,
        "output_type": output_type,
        "output_width": output_width,
        "expression": expression,
        "reference": reference,
        "vectors": vectors,
    }


def build_cases():
    edge8 = [0, 1, 0x7F, 0x80, 0xFF, 0x1FF]
    pairs8 = list(itertools.product(edge8, repeat=2))
    cases = [
        make_case("Add8", ["UInt<8>"] * 2, "UInt<8>", "add(in0, in1)", 8,
                  lambda a, b: a + b, pairs8),
        make_case("Sub8", ["UInt<8>"] * 2, "UInt<8>", "sub(in0, in1)", 8,
                  lambda a, b: a - b, pairs8),
        make_case("Mul16", ["UInt<8>"] * 2, "UInt<16>", "mul(in0, in1)", 16,
                  lambda a, b: a * b, pairs8),
        make_case("And8", ["UInt<8>"] * 2, "UInt<8>", "and(in0, in1)", 8,
                  lambda a, b: a & b, pairs8),
        make_case("Or8", ["UInt<8>"] * 2, "UInt<8>", "or(in0, in1)", 8,
                  lambda a, b: a | b, pairs8),
        make_case("Xor8", ["UInt<8>"] * 2, "UInt<8>", "xor(in0, in1)", 8,
                  lambda a, b: a ^ b, pairs8),
        make_case("Concat16", ["UInt<8>"] * 2, "UInt<16>", "cat(in0, in1)", 16,
                  lambda a, b: (a << 8) | b, pairs8),
        make_case("Extract8", ["UInt<8>"] * 2, "UInt<8>",
                  "bits(cat(in0, in1), 12, 5)", 8,
                  lambda a, b: (((a << 8) | b) >> 5), pairs8),
        make_case("Mux8", ["UInt<1>", "UInt<8>", "UInt<8>"], "UInt<8>",
                  "mux(in0, in1, in2)", 8, lambda sel, a, b: a if sel else b,
                  [(sel, a, b) for sel in (0, 1, 2) for a, b in pairs8]),
    ]
    for suffix, operation, reference in (
        ("LT", "lt", lambda a, b: a < b),
        ("LE", "leq", lambda a, b: a <= b),
        ("GT", "gt", lambda a, b: a > b),
        ("GE", "geq", lambda a, b: a >= b),
        ("EQ", "eq", lambda a, b: a == b),
        ("NE", "neq", lambda a, b: a != b),
    ):
        cases.append(make_case("Unsigned" + suffix, ["UInt<8>"] * 2,
                               "UInt<1>", f"{operation}(in0, in1)", 1,
                               reference, pairs8))
    for suffix, operation, reference in (
        ("LT", "lt", lambda a, b: a < b),
        ("LE", "leq", lambda a, b: a <= b),
        ("GT", "gt", lambda a, b: a > b),
        ("GE", "geq", lambda a, b: a >= b),
    ):
        cases.append(make_case(
            "Signed" + suffix, ["SInt<8>"] * 2, "UInt<1>",
            f"{operation}(in0, in1)", 1,
            lambda a, b, compare=reference: compare(signed(a, 8), signed(b, 8)),
            pairs8))

    edge64 = (0, 1, (1 << 63) - 1, 1 << 63, mask(64), mask(64) - 1,
              0x123456789ABCDEF0)
    for suffix, operation, compare in (
        ("LT", "lt", lambda a, b: a < b),
        ("LE", "leq", lambda a, b: a <= b),
        ("GT", "gt", lambda a, b: a > b),
        ("GE", "geq", lambda a, b: a >= b),
    ):
        cases.append(make_case(
            "Signed64" + suffix, ["SInt<64>"] * 2, "UInt<1>",
            f"{operation}(in0, in1)", 1,
            lambda a, b, compare=compare: compare(signed(a, 64), signed(b, 64)),
            list(itertools.product(edge64, repeat=2))))

    shift_vectors = [(value, shift) for value in edge8
                     for shift in (0, 1, 7, 8, 9, 255)]
    cases.extend([
        make_case("ShiftRightUnsigned8", ["UInt<8>", "UInt<8>"], "UInt<8>",
                  "dshr(in0, in1)", 8, lambda value, shift: value >> shift,
                  shift_vectors),
        make_case("ShiftRightSigned8", ["SInt<8>", "UInt<8>"], "SInt<8>",
                  "dshr(in0, in1)", 8,
                  lambda value, shift: signed(value, 8) >> shift,
                  shift_vectors),
        make_case("ShiftLeft15", ["UInt<8>", "UInt<3>"], "UInt<15>",
                  "dshl(in0, in1)", 15,
                  lambda value, shift: value << shift,
                  [(value, shift) for value in edge8 for shift in range(8)]),
        make_case("Add64", ["UInt<64>"] * 2, "UInt<64>", "add(in0, in1)", 64,
                  lambda a, b: a + b,
                  list(itertools.product((0, 1, 1 << 63, mask(64), mask(64) - 1,
                                          0x123456789ABCDEF0), repeat=2))),
        make_case("ExtractTop8", ["UInt<64>"], "UInt<8>",
                  "bits(in0, 63, 56)", 8, lambda value: value >> 56,
                  [(value,) for value in (0, 1 << 56, 1 << 63, mask(64),
                                          0x123456789ABCDEF0)]),
        make_case("And1", ["UInt<1>"] * 2, "UInt<1>", "and(in0, in1)", 1,
                  lambda a, b: a & b,
                  list(itertools.product(range(4), repeat=2))),
        make_case("Const64", [], "UInt<64>",
                  "UInt<64>(18446744073709551615)", 64,
                  lambda: mask(64), [()]),
    ])

    for width in (1, 8, 63, 64):
        values = (0, 1, 1 << (width - 1), mask(width), mask(width) - 1)
        shifts = (0, 1, width - 1, width, width + 1, 63, 64, mask(64))
        for operation in ("shl", "shru", "shrs"):
            if operation == "shl":
                reference = lambda value, shift, w=width: 0 if shift >= w else value << shift
            elif operation == "shru":
                reference = lambda value, shift, w=width: 0 if shift >= w else value >> shift
            else:
                reference = lambda value, shift, w=width: (-1 if signed(value, w) < 0 else 0) if shift >= w else signed(value, w) >> shift
            case = make_case(
                f"Comb{operation}{width}", [f"UInt<{width}>", f"UInt<{width}>"],
                f"UInt<{width}>", "", width, reference,
                list(itertools.product(values, shifts)))
            name = case["name"]
            case["mlir"] = (
                f"hw.module @{name}(in %a : i{width}, in %b : i{width}, "
                f"out y : i{width}) {{\n"
                f"  %0 = comb.{operation} %a, %b : i{width}\n"
                f"  hw.output %0 : i{width}\n}}\n")
            cases.append(case)
    return cases


def firrtl_for(case):
    name = case["name"]
    lines = ["FIRRTL version 3.3.0", f"circuit {name} :", f"  module {name} :"]
    for index, type_name in enumerate(case["input_types"]):
        lines.append(f"    input in{index} : {type_name}")
    lines.append(f"    output out : {case['output_type']}")
    lines.append(f"    node result = {case['expression']}")
    lines.append("    connect out, result")
    return "\n".join(lines) + "\n"


def literal(value):
    return f"0x{value & mask(64):016X}ULL"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: emit_cpp_differential.py FIRTOOL CXX")
    firtool = shutil.which(sys.argv[1]) or sys.argv[1]
    compiler = shutil.which(sys.argv[2]) or sys.argv[2]
    cases = build_cases()
    checks = []
    includes = []

    with tempfile.TemporaryDirectory(prefix="circt-emit-cpp-test-") as directory:
        directory = Path(directory)
        for case in cases:
            emitted = subprocess.run(
                [firtool, "--format=mlir" if "mlir" in case else "--format=fir", "--emit-cpp",
                 "--disable-all-randomization"],
                input=case.get("mlir", firrtl_for(case)).encode(), stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, check=False)
            if emitted.returncode:
                sys.stderr.write(f"firtool failed for {case['name']}:\n")
                sys.stderr.write(emitted.stderr.decode(errors="replace"))
                return 1
            header = directory / f"{case['name']}.hpp"
            header.write_bytes(emitted.stdout)
            includes.append(f'#include "{header.name}"')
            for vector in case["vectors"]:
                normalized = [value & mask(width)
                              for value, width in zip(vector, case["widths"])]
                expected = case["reference"](*normalized) & mask(case["output_width"])
                arguments = ", ".join(literal(value) for value in vector)
                checks.append(
                    f"  if ({case['name']}({arguments}) != {literal(expected)}) "
                    f'{{ std::fprintf(stderr, "{case["name"]} case '
                    f'{len(checks)} failed\\n"); return 1; }}')

        source = directory / "differential.cpp"
        source.write_text("\n".join([
            "#include <cstdint>", "#include <cstdio>", *includes,
            "int main() {", *checks, "  return 0;", "}", ""
        ]))
        executable = directory / "differential"
        compilation = subprocess.run(
            [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
             "-fsanitize=address,undefined", str(source), "-o", str(executable)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if compilation.returncode:
            sys.stderr.write(compilation.stderr.decode(errors="replace"))
            return compilation.returncode
        environment = os.environ.copy()
        environment.setdefault("ASAN_OPTIONS", "detect_leaks=0")
        execution = subprocess.run([str(executable)], env=environment,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   check=False)
        if execution.returncode:
            sys.stderr.write(execution.stderr.decode(errors="replace"))
            return execution.returncode

    print(f"{len(cases)} emitted functions passed {len(checks)} compiled C++ differential checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
