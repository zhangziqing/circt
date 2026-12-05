# Shared Storage layouts and wide values

`firtool --emit-cpp --cpp-storage-layout context.fir -o storage_layout_0.hpp`
generates one layout for a Storage instance. The context contains its passive
Entry type, related captured function bodies, and read, write and reset operation
contracts. Layout analysis runs before FIRRTL aggregate lowering. The frontend
transports semantics; it does not supply access summaries or choose field groups.

The first module names the Storage and has the Entry as its first input. Related
modules use the same Entry type. `StorageRead_` modules represent bulk reads,
`StorageWrite_` modules represent writes with identity defaults for preserved
fields, and `StoragePredicate_` modules identify predicates. Other callback
modules retain full update semantics. In particular, an update's identity outputs
can overwrite earlier pending writes; layout analysis does not remove them.

The generated `layout_<Storage>` exposes:

- `Entry`: named nested records and arrays with logical `Bits<Width, Signed>`
  leaves. Field names use a collision-free `f_` prefix/escape convention.
- `widths`, `offsets`, `groups`, and `shifts`: the mapping from logical fields
  in hardware packing order to physical groups.
- `pack` and `unpack`: explicit bit-vector conversion; C++ record padding never
  determines the hardware wire format.
- `State<Entries>`: the authoritative physical arrays and bitsets, with logical
  `field<Field>`, `set<Field>`, and `column<Field>` accessors. It does not keep a
  second array of Entry values.

One-bit columns retain `std::bitset<Entries>`. Other groups use native unsigned
8/16/32/64-bit storage or `Bits` for wider values. Thus a logical `Bits<3>` does
not require a separate eight-byte state column. A 128-bit `vmask` remains one
logical field; wider scalar leaves also have a correct multiword representation.

## Initial cost model

The model uses deterministic static IR sites, not measured operation frequencies.
Its current weights are load/store 8, scalar extraction 2, partial-write RMW 5,
and potential equality-index maintenance 6. It also counts allocated scalar
bytes as a coarse current/next copy cost. Read and write site unions reward
joint transfers; independent writes and computation increase the cost of
combined groups. Predicate scalar equalities contribute an approximate index
maintenance cost; the predicate exporter separately selects actual indices.

Starting from individual fields, the planner greedily merges the adjacent pair
with the largest strictly positive estimated saving. It recomputes affected
costs after each merge. Ties keep the baseline. Initial merge candidates fit in
128 bits; an existing wider leaf is retained as its own group. One-bit columns
are pinned, and dynamic vector selections preserve the affected baseline groups.
Each group comment in the output reports its source field paths and cost.

This is a heuristic, not a global optimum or a speedup claim. Ordinary read
operations are conservatively treated as whole-Entry transfers. Caller-side
field demand, guard/address correlations, execution frequencies and cache effects
are opportunities for later refinement. A layout remains correct independently
of its estimated cost.

## Value and execution contract

The shared [Bits runtime](../include/circt/Target/CppRuntime/Bits.h) is emitted
with the generated headers, behind one include guard. It implements two-state
fixed-width values with truncation, signed extension, explicit signed ordering,
shifts, slices, concatenation and arithmetic. Widths and signedness are compile-
time metadata; narrow values use one word and wide values use multiple words.
Hardware combinational operations retain their declared result width. Existing
narrow function signatures remain compatible; wide signatures use typed Bits.

Predicates expose `indexed(field)` without a 64-field limit. The legacy
`indexed_fields` member describes the low 64 fields for older narrow consumers.
Wide-key equalities use the residual path until the runtime supports their index.

The runtime consumer owns clocks, current/next state and ordered effects. Packed
transport uses explicitly ordered low-to-high words, with the last word masked
to its logical width. Reset changes only explicitly initialized fields. Model
equivalence concerns initialized or written bits under the existing clock-sampled
reset contract; this target does not introduce four-state simulation.

The integration tests in [ExportCpp](../integration_test/Target/ExportCpp)
compare emitted functions with RTL, exercise named records and grouped state,
and cover predicates using field IDs above 64. Layout-specific FileCheck tests
also cover bulk versus independent writes and conservative dynamic accesses.
