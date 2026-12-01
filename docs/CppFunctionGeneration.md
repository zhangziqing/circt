# Restricted C++ function generation

`firtool --emit-cpp` emits a self-contained C++17 header for one pure,
clockless scalar function. It uses the existing CHIRRTL/FIRRTL parsing,
width inference, canonicalization, and FIRRTL-to-HW lowering. The exporter
consumes HW/Comb operations directly, before HW-to-SV lowering. The default
Verilog output and existing IR output modes retain their existing pipelines.

```
firtool --emit-cpp -format=fir --disable-all-randomization \
  input.chirrtl.fir -o function.hpp
# Or read FIRRTL on stdin and emit the header on stdout:
firtool -format=fir --emit-cpp --disable-all-randomization < input.chirrtl.fir
```

The header contains `#pragma once`, `<cstdint>`, and one
`static inline std::uint64_t` function named after the HW top module. Every
input is a `std::uint64_t` argument, in input-port order. There must be exactly
one output, represented as one packed `std::uint64_t`. Inputs, intermediate
results, and the return value are explicitly masked to their hardware widths.
The module name must be a supported C++ identifier. Keywords, names beginning
with `_` or containing `__`, and `std`/`main` are rejected.

The generated function contains only local scalar values and expressions. It
has no model object, clock/reset machinery, global helpers, mutable state,
allocation, array traversal, storage-capacity replication, or simulator
runtime dependency. Distinct module-named headers can be included in one
translation unit. A caller owns ABI wrappers, Storage traversal, current/next
state, and state commit. This exporter itself has no cycle boundary.

## Supported HW/Comb subset

There must be one `hw.module`, with scalar signless integer input/output ports.
The only ignored top-level operation is the `om.class` metadata declaration
retained by standard FIRRTL lowering. Module instances, external modules,
additional modules, clocks, registers, memories, and other operations fail.

All accepted ports and intermediates have widths **1 through 64**. Wider
intermediates are deliberately rejected; they are not truncated to fit the
host before the normal IR truncation operations. Aggregate values and
zero-width integers are unsupported at the exporter boundary. FIRRTL
aggregates internal to a captured function may be lowered to supported scalar
HW/Comb operations by the normal pipeline.

| Operations | Emitted semantics |
| --- | --- |
| `hw.constant` | Exact bit pattern as a masked unsigned integer literal. |
| `comb.add`, `sub`, `mul` | Unsigned modular arithmetic, masked after each result. |
| `comb.and`, `or`, `xor` | Bitwise operations on masked values. |
| `comb.shl`, `shru` | Logical shift; amounts at least the result width return zero. |
| `comb.shrs` | Explicit sign-bit fill; overshifts return all sign bits. |
| `comb.icmp` | `eq`, `ne`, unsigned and signed ordered comparisons. Signed ordering uses the IR sign bit without host signed overflow or conversion. |
| `comb.extract` | Verified slice bounds, logical shift, and result masking. |
| `comb.concat` | Masked operands placed at their explicit bit offsets. |
| `comb.mux` | Select the true or false masked bit pattern from a one-bit condition. |
| `hw.output` | Return the single masked scalar result. |

Every other operation or type is rejected with its MLIR operation/type and
source location. No alternate simulator or SV output is used after a failure.
The full function is validated in a temporary text buffer before any header
bytes are written. Unsupported operations can be optimized away by the normal
FIRRTL pipeline; support is defined on the resulting HW/Comb IR. This is a
two-valued function model, not a four-state HDL simulator or a general-purpose
replacement for sequential RTL simulation.

## Existing software infrastructure at the pinned revision

The baseline contains [arcilator](../tools/arcilator/arcilator.cpp), Arc/Comb
conversion to LLVM, and a [SystemC emitter](../lib/Target/ExportSystemC).
Arcilator emits LLVM IR and models simulation state. The SystemC emitter
produces SystemC/EmitC models. Neither provides the required standalone pure
C++ function ABI. The small [HW/Comb exporter](../lib/Target/ExportCpp) reuses
the existing hardware lowering while producing actual C++ source directly.

## Pinned toolchain and build

The CIRCT baseline is tag `firtool-1.62.1`, commit
`ba60dced20cae0ff5e9553bf5f530853c9534995`. Its exact LLVM gitlink is
`3dbac2c007c114a720300d2a4d79abe9ca1351e7`. Do not substitute another LLVM
revision or a newer CIRCT release.

For the initial verified build, LLVM was provided as an archive of that commit,
with SHA-256
`777b90380bfe1376db03a37dcd695df29b546530920e29c0f099fc32ec41c5c8`.
It is a source archive, not a Git checkout. `LLVM_APPEND_VC_REV=OFF` prevents
LLVM from picking up a revision from an ancestor repository. CIRCT's own
release-tag version remains enabled. A compiler build from a feature commit
therefore keeps the `firtool-1.62.1` prefix and adds its revision suffix.

```
# Set these to the CIRCT checkout, pinned LLVM source, and external build directory.
CIRCT_SRC=/absolute/path/to/circt
LLVM_SRC=/absolute/path/to/llvm-project-3dbac2c007c114a720300d2a4d79abe9ca1351e7
CPP_BUILD=/absolute/path/to/circt-cpp-build
cmake -S "$LLVM_SRC/llvm" -B "$CPP_BUILD" -G 'Unix Makefiles' \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ -DLLVM_ENABLE_PROJECTS=mlir \
  -DLLVM_EXTERNAL_PROJECTS=circt \
  -DLLVM_EXTERNAL_CIRCT_SOURCE_DIR="$CIRCT_SRC" \
  -DLLVM_TARGETS_TO_BUILD=X86 -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_APPEND_VC_REV=OFF -DCIRCT_RELEASE_TAG_ENABLED=ON \
  -DCIRCT_RELEASE_TAG=firtool
cmake --build "$CPP_BUILD" --target firtool FileCheck not count llvm-config -j2
"$CPP_BUILD/bin/firtool" --version
```

## Verification and proof boundary

The focused lit/FileCheck cases cover the CLI/header ABI, the existing
`--ir-hw --sv-pass-plugin` path, and rejection of keyword/reserved names,
unsupported widths, division, and state. The generated-header differential
suite compiles multiple headers in one translation unit under C++17 with
warnings as errors and ASan/UBSan. Expected values come from independent
Python integer bit-vector calculations. It covers 1-, 8-, 63-, and 64-bit
boundaries, truncation, signed ordering, masks, concatenation, extraction,
logical shifts, arithmetic shifts, and overshifts.

```
"$CPP_BUILD/bin/llvm-lit" -sv \
  "$CIRCT_SRC/test/Dialect/FIRRTL/firtool-output-modes.fir" \
  "$CIRCT_SRC/test/Dialect/FIRRTL/emit-cpp-keyword-name.fir" \
  "$CIRCT_SRC/test/Dialect/FIRRTL/emit-cpp-std-name.fir" \
  "$CIRCT_SRC/test/Dialect/FIRRTL/emit-cpp-unsupported-operation.fir" \
  "$CIRCT_SRC/test/Dialect/FIRRTL/emit-cpp-unsupported-width.fir" \
  "$CIRCT_SRC/test/Dialect/FIRRTL/emit-cpp-stateful.fir"
python3 "$CIRCT_SRC/integration_test/Target/ExportCpp/differential.py" \
  "$CPP_BUILD/bin/firtool" clang++
```

The differential test is also registered with the integration lit suite on
Linux with Clang sanitizers. Leak detection is disabled for the allocation-free
emitted functions, so the sanitizer test can execute in environments with
ptrace. The correctness boundary is the standard CIRCT lowering plus this
explicitly supported two-valued scalar subset. Compiler-level differential
checks do not establish full Storage scheduling or complete module cycle
correspondence; those are caller integration checks with a separately fixed
RTL baseline, configuration, and input trace.
