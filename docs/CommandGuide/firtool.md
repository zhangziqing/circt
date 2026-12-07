# Restricted C++ and Storage compilation

The C++ target emits C++17 for supported pure combinational FIRRTL circuits.
This target uses the `firtool-1.62.1` lowering pipeline in this fork. It does not
imply support for every FIRRTL operation or for arbitrary sequential modules.
Unsupported constructs produce diagnostics.

## Ownership of the compilation boundary

The frontend captures logical Entry types and their source bit order, capacity,
initialization, clock and reset references, operation order, operands, signal
bindings, and original callback FIRRTL. Callback environment values are explicit
parameters. Source locations, instance paths, and capture metadata remain in the
saved descriptors.

CIRCT validates and consumes these descriptors, builds the layout analysis
context, analyzes field access, chooses the physical state layout, compiles
callbacks, and generates the complete execution and DPI implementation. A
frontend does not generate C++ statements, synthetic layout analysis modules,
SV DPI declarations, or physical word packing rules.

[`CppRuntime/Storage.h`](../../include/circt/Target/CppRuntime/Storage.h) owns
generic execution mechanisms, including logical gather/scatter, candidate
visitation, and current-state callback invocation. These mechanisms use offsets,
widths, groups, and accessors from the CIRCT-generated layout. Each model owns
only that generated state; there is no additional packed Entry array. The cycle
implementation uses two versions of this state for committed and pending values.
[`CppRuntime/Bits.h`](../../include/circt/Target/CppRuntime/Bits.h) supplies
explicit-width bit operations.

## Compile saved descriptors

```sh
firtool --emit-cpp --cpp-storage captured.json -o artifacts.json
```

The input is a single Storage descriptor or an array of descriptors. Schema 6
supports the existing capture format. Schema 7 additionally carries captured
parameters for Update and Foreach callbacks. Unknown versions are rejected.
The output is a JSON object with a `files` mapping from relative file names to
source strings. It includes:

- `storage-<id>.json`: captured semantics and source traceability.
- `function-<id>.chirrtl.fir`: original captured callback circuits.
- `storage-layout-<id>.fir`: CIRCT-owned layout analysis context.
- `storage_layout_<id>.hpp`: generated layout metadata and state accessors.
- `storage_functions/function_<id>.hpp` and `storage_functions.hpp`: compiled
  callbacks and their bindings to function IDs.
- `storage_dpi.cpp`: reads, queries, ordered cycle updates, and reset writes.
- `storage.hpp`: the matching Bits and Storage runtimes embedded by CIRCT.

Function artifacts are omitted when there are no callbacks. All compilation
finishes before the bundle is written; a failed callback produces no partial
bundle. Clients should finish compilation before replacing earlier successful
artifacts and remove stale generated files when publishing a new bundle.
There is no frontend runtime-header path or independently copied runtime.

`--cpp-disable-filter` forces predicate scan fallback for comparison. The same
option is supported with `--cpp-predicate` for an individual callback.
`--cpp-storage-layout` remains available to compile an explicit FIRRTL layout
context, and `--emit-cpp` alone compiles an individual pure circuit.

## Generate elaboration-time simulation bridges

Chisel must declare a bridge before the complete Storage descriptor has been
sealed. The frontend submits logical port metadata to a separate lightweight
entry point:

```sh
firtool --emit-cpp --cpp-storage-abi bridge.json -o bridge-result.json
```

Requests select `read`, `batch`, `query`, or `cycle`, identify the storage and
operation, and provide logical widths and source enables. IDs accept JSON
integers or decimal strings so a frontend can preserve 64-bit identities. A
query request supplies `parameters`, `results`, and `overflow`; a cycle request
supplies named logical `ports` and `guards`. The result contains `name`, complete
SV `source`, result `fields` with `width` and `offset`, and total result `words`.
The frontend declares and connects Chisel IO and extracts each result using
these returned offsets.

Both the full execution generator and bridge service use the backend ABI
helpers. CIRCT also orders cycle arguments; the order of named ports supplied
by the frontend does not define the positional DPI signature. Values travel in least-significant-word-first order. A narrow query
result never straddles a 64-bit word; a wide result starts on a word boundary.
Padding is zero. Inputs wider than 64 bits use explicit word arguments, with a
one-bit final input word represented as `bit`/`svBit`. Query and wide read output
words use unsigned 64-bit arguments. Signed logical fields retain their source
bit representation across this transport.

## Cycle and verification contract

Combinational reads and callbacks observe committed state. At a storage clock's
rising edge, the generated function copies committed state into pending state,
applies operations in captured source order, then applies reset writes to only
the explicitly initialized fields. A full Entry update writes all returned
fields, including identity fields, and can overwrite earlier pending writes.
The SV bridge publishes the pending version by toggling its epoch with a
nonblocking assignment, after downstream registers have sampled the old epoch.

Reset is active high and sampled at clock edges, including when the source
signal is AsyncReset. Asynchronous pulses between clock edges are outside this
model's contract. Cycle correspondence starts after initialization reset has
covered a rising edge of every relevant clock, including gated clocks.
Uninitialized fields have no source-level initialization guarantee.

Invalid reads return zero and invalid writes are ignored. CAM queries visit
entries in ascending order. Hit-index queries pad with the capacity sentinel;
bounded CAM reads zero-fill unused values and hit flags and report overflow.
Explicit source query enables suppress inactive queries and zero their outputs.

The integration tests cover a descriptor compiled without Chisel, explicit
129-bit callback parameters, old-state reads, update/write/reset priority,
invalid indices, query padding, malformed inputs, generated layouts, Bits
semantics, and independent RTL equivalence for supported combinational code.
Full-module equivalence requires separately checking that the module's clocks,
resets, captured environment, and operations satisfy this contract.
