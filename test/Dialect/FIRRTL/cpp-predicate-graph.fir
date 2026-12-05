; RUN: firtool --emit-cpp --cpp-predicate %s | FileCheck %s

; The scalar gate runs before Entry-dependent work. The shared bit is loaded
; once, both OR nodes keep their dependencies, and the comparison is residual.
; CHECK-LABEL: struct columns_PredicateDAG_residual
; CHECK-NOT: field<1>
; CHECK-NOT: field<2>
; CHECK: field<0>
; CHECK-NOT: field<1>
; CHECK-NOT: field<2>
; CHECK: };
; CHECK-LABEL: struct candidates_PredicateDAG
; CHECK: const auto [[GATE:query[0-9]+]] =
; CHECK-NEXT: matches &= ([[GATE]] != 0 ? all : Mask{});
; CHECK-NEXT: if (matches.none()) return matches;
; CHECK: const Mask [[BIT:node[0-9]+]] = current.template column<2>();
; CHECK: const Mask [[FIRST:node[0-9]+]] = [[BIT]] |
; CHECK: matches &= [[FIRST]];
; CHECK-NEXT: if (matches.none()) return matches;
; CHECK-NOT: column<2>()
; CHECK: const Mask [[OTHER:node[0-9]+]] = current.template column<1>();
; CHECK-NEXT: const Mask [[SECOND:node[0-9]+]] = [[BIT]] | [[OTHER]];
; CHECK: matches &= [[SECOND]];
; CHECK-NOT: column<2>()
; CHECK: return matches;
; CHECK-LABEL: struct predicate_PredicateDAG
; CHECK-NEXT: static constexpr std::uint64_t indexed_fields = 0;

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
