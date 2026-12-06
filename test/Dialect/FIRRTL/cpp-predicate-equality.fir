; RUN: split-file %s %t
; RUN: firtool --emit-cpp --cpp-predicate %t/graph.fir | FileCheck %s --check-prefix=GRAPH
; RUN: firtool --emit-cpp --cpp-predicate %t/indexed.fir | FileCheck %s --check-prefix=INDEXED
; RUN: firtool --emit-cpp --cpp-predicate --cpp-disable-filter %t/indexed.fir | FileCheck %s --check-prefix=DISABLED
; RUN: firtool --emit-cpp --cpp-predicate %t/wide.fir | FileCheck %s --check-prefix=WIDE
; RUN: firtool --emit-cpp --cpp-predicate %t/mixed.fir | FileCheck %s --check-prefix=MIXED
; RUN: firtool --emit-cpp --cpp-predicate %t/slice.fir | FileCheck %s --check-prefix=SLICE
; RUN: firtool --emit-cpp --cpp-predicate %t/internal.fir | FileCheck %s --check-prefix=INTERNAL

; INDEXED-LABEL: struct columns_Indexed_residual
; INDEXED-NOT: field<
; INDEXED: };
; INDEXED-LABEL: struct candidates_Indexed
; INDEXED: current.template column<1>()
; INDEXED: if (matches.none()) return matches;
; INDEXED: const auto [[KEY:query[0-9]+]] = Indexed_query
; INDEXED-NEXT: const Mask {{node[0-9]+}} = current.template equal<0>([[KEY]]);
; INDEXED-LABEL: struct predicate_Indexed
; INDEXED-NEXT: static constexpr std::uint64_t indexed_fields = 1;
; DISABLED: using predicate_Indexed = columns_Indexed;
; WIDE-LABEL: static inline std::uint64_t Wide_query0(
; WIDE: return {{.*}} & ~std::uint64_t{0};
; WIDE-LABEL: struct candidates_Wide
; WIDE: current.template equal<0>(query0)
; MIXED-NOT: struct candidates_
; MIXED: using predicate_Mixed = columns_Mixed;
; SLICE-NOT: struct candidates_
; SLICE: using predicate_Slice = columns_Slice;
; INTERNAL-NOT: struct candidates_
; INTERNAL: using predicate_Internal = columns_Internal;

;--- indexed.fir
FIRRTL version 3.3.0
circuit Indexed :
  module Indexed :
    input entry : {active : UInt<1>, key : UInt<8>}
    input query : UInt<8>
    output result : UInt<1>
    connect result, and(eq(entry.key, query), entry.active)

;--- wide.fir
FIRRTL version 3.3.0
circuit Wide :
  module Wide :
    input entry : UInt<64>
    input query : UInt<64>
    output result : UInt<1>
    connect result, eq(query, entry)

;--- mixed.fir
FIRRTL version 3.3.0
circuit Mixed :
  module Mixed :
    input entry : {key : UInt<8>, other : UInt<8>}
    input query : UInt<8>
    output result : UInt<1>
    connect result, or(eq(entry.key, query), lt(entry.other, query))

;--- slice.fir
FIRRTL version 3.3.0
circuit Slice :
  module Slice :
    input entry : UInt<8>
    input query : UInt<4>
    output result : UInt<1>
    connect result, eq(bits(entry, 7, 4), query)

;--- internal.fir
FIRRTL version 3.3.0
circuit Internal :
  module Internal :
    input entry : {key : UInt<8>, other : UInt<8>}
    output result : UInt<1>
    connect result, eq(entry.key, entry.other)

; The scalar gate runs before Entry-dependent work. The shared bit is loaded
; once, both OR nodes keep their dependencies, and the comparison is residual.
; GRAPH-LABEL: struct columns_PredicateDAG_residual
; GRAPH-NOT: field<1>
; GRAPH-NOT: field<2>
; GRAPH: field<0>
; GRAPH-NOT: field<1>
; GRAPH-NOT: field<2>
; GRAPH: };
; GRAPH-LABEL: struct candidates_PredicateDAG
; GRAPH: const auto [[GATE:query[0-9]+]] =
; GRAPH-NEXT: matches &= ([[GATE]] != 0 ? all : Mask{});
; GRAPH-NEXT: if (matches.none()) return matches;
; GRAPH: const Mask [[BIT:node[0-9]+]] = current.template column<2>();
; GRAPH: const Mask [[FIRST:node[0-9]+]] = [[BIT]] |
; GRAPH: matches &= [[FIRST]];
; GRAPH-NEXT: if (matches.none()) return matches;
; GRAPH-NOT: column<2>()
; GRAPH: const Mask [[OTHER:node[0-9]+]] = current.template column<1>();
; GRAPH-NEXT: const Mask [[SECOND:node[0-9]+]] = [[BIT]] | [[OTHER]];
; GRAPH: matches &= [[SECOND]];
; GRAPH-NOT: column<2>()
; GRAPH: return matches;
; GRAPH-LABEL: struct predicate_PredicateDAG
; GRAPH-NEXT: static constexpr std::uint64_t indexed_fields = 0;

;--- graph.fir
FIRRTL version 3.3.0
circuit PredicateDAG :
  module PredicateDAG :
    input entry : {a : UInt<1>, b : UInt<1>, data : UInt<8>}
    input query : UInt<8>
    output result : UInt<1>
    node first = or(entry.a, bits(query, 0, 0))
    node second = or(entry.a, entry.b)
    node external = lt(query, UInt<8>(128))
    node residual = lt(entry.data, query)
    connect result, and(and(first, second), and(external, residual))
