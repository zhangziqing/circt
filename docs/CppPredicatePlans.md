# Bitmap predicate decomposition

The optional C++ predicate mode factors a one-bit pure function into a bitmap
filter and a scalar residual. FIRRTL parsing and lowering remain firtool's
standard pipeline. The mode accepts the same scalar HW/Comb subset as
`--emit-cpp`; it does not add state, memories, a Storage runtime, or DPI code.

## Invocation and version 1 contract

```sh
firtool --format=fir --emit-cpp --disable-all-randomization \
  --cpp-predicate-entry=0 --cpp-predicate-bits=6,7 \
  --cpp-predicate-plan=predicate.json predicate.fir -o predicate.hpp
```

The Entry input is an explicit zero-based port index. The optional bit list
identifies eligible one-bit fields in that packed input; duplicate or out-of-range
offsets fail. The result must be one bit. Other inputs are query parameters.
Ordinary C++ and Verilog emission are unchanged when no predicate options are
supplied. Unsupported decomposition selects `mode: scan`; unsupported hardware
still fails scalar validation. There is no silent simulation-backend fallback.

The JSON plan contains `version: 1`, `module`, `entry_input`, `input_widths`,
`mode`, and sorted `fields`. Bitmap mode additionally contains `filter` and
`residual` symbols, `query_count`, a diagnostic `filter_expression`, and the
discharged factors printed with their IR/source information. Field offsets refer
to the caller's packed layout; the caller validates their correspondence to its
source field paths. The plan is capacity independent and regenerated from the
function and layout request; it is not hardware state.

The header always contains the original function. In bitmap mode it also contains:

- `<module>_residual`, with the original scalar input order and one-bit result.
- `<module>_queryN`, for each selected query-only Boolean expression, with the
  original input order. The Entry argument is unused and may be passed zero.
- `<module>_filter`, taking field-plane words in ascending bit-offset order,
  followed by query-mask words in query-number order. Convert each query helper's
  result to an all-zero/all-one word with `uint64_t{0} - query_result` once per
  query, then reuse it for every bitmap word.

Each filter call computes up to 64 independent Entry decisions. The caller owns
bitmap storage, multiword iteration, masking bits beyond the Entry count, and
passing only the selected candidates to the residual. Generated functions contain
no mutable state or capacity-based replication. All symbols are derived from the
validated module name; independently emitted headers can share a translation unit.

## Rewrite argument and supported scope

For a predicate `P`, the analysis selects complete representable conjunctive
factors `F1 ... Fk`. A representable expression uses eligible Entry bits,
constants, query-only Boolean subgraphs, and one-bit AND/OR/XOR/mux composition.
Bit extraction through concatenation is traced to the explicit Entry input.
Mixed Entry/query comparisons remain scalar.

For each Entry, define `F = F1 && ... && Fk`. The residual is a clone of `P` in
which each selected complete factor is replaced with true, followed by existing
canonicalization and CSE. If `F` is false then a conjunct of `P` is false. If `F`
is true, all replacements agree with the original values. Therefore `P == F && R`
for every input under the existing two-state bit-vector contract. Shared uses of
a selected factor may also be replaced under the same assumption.

Replacing a selected `(A || B)` factor does not assume that `A` or `B` individually
is true. The analysis never extracts `A` alone from `(A && mixed) || B`, and does
not distribute expressions into DNF. When no factor is supported, the original
scan is preserved. Completely covered predicates have a constant-true residual.
Modules ending in an underscore also retain their scalar scan: appending the
public helper suffixes would otherwise produce reserved C++ identifiers.

This first version does not maintain derived Entry-only predicate planes,
recognize hashes/ranges, change signed arithmetic, or alter scalar width limits.
The caller maintains selected field planes across updates and state publication;
compiler factorization by itself does not establish those runtime invariants.
