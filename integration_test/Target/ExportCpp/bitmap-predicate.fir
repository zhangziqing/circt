; REQUIRES: verilator
; RUN: split-file %s %t
; RUN: firtool --format=fir --emit-cpp --cpp-predicate-entry=0 --cpp-predicate-bits=6,7 --cpp-predicate-plan=%t/plan.json %t/predicate.fir -o %t/predicate.hpp
; RUN: firtool --format=fir --disable-all-randomization %t/predicate.fir -o %t/predicate.sv
; RUN: FileCheck %s --check-prefix=PLAN < %t/plan.json
; RUN: env CCACHE_DISABLE=1 verilator --cc --exe --build -j 1 --Mdir %t/obj --top-module BitmapPredicate -CFLAGS "-std=c++17 -I%t" %t/predicate.sv %t/check.cpp -o %t/check
; RUN: %t/check
; PLAN-DAG: "mode": "bitmap"
; PLAN-DAG: "query_count": 1
; PLAN-DAG: "filter": "BitmapPredicate_filter"
; PLAN-DAG: "residual": "BitmapPredicate_residual"

; The OR containing address equality is mixed and must remain in the residual.
; The other OR is completely representable by field planes and a query bit.
;--- predicate.fir
FIRRTL version 3.3.0
circuit BitmapPredicate :
  module BitmapPredicate :
    input entry : UInt<8>
    input query : UInt<8>
    input enable : UInt<1>
    output result : UInt<1>
    node a = bits(entry, 7, 7)
    node b = bits(entry, 6, 6)
    node indexed = and(a, or(b, enable))
    node mixed = or(eq(bits(entry, 3, 0), bits(query, 3, 0)), bits(entry, 5, 5))
    connect result, and(indexed, mixed)

;--- check.cpp
#include "VBitmapPredicate.h"
#include "predicate.hpp"
#include <array>
#include <cstdint>
#include <random>

int main() {
  VBitmapPredicate rtl;
  std::mt19937_64 random(0);
  for (unsigned round = 0; round < 512; ++round) {
    std::array<std::uint64_t, 64> entries{};
    std::uint64_t plane6 = 0, plane7 = 0;
    for (unsigned i = 0; i < 64; ++i) {
      entries[i] = random() & 255;
      plane6 |= ((entries[i] >> 6) & 1) << i;
      plane7 |= ((entries[i] >> 7) & 1) << i;
    }
    for (unsigned enable = 0; enable < 2; ++enable) {
      auto query = random() & 255;
      auto queryWord = std::uint64_t{0} - BitmapPredicate_query0(0, query, enable);
      auto filter = BitmapPredicate_filter(plane6, plane7, queryWord);
      for (unsigned i = 0; i < 64; ++i) {
        rtl.entry = entries[i];
        rtl.query = query;
        rtl.enable = enable;
        rtl.eval();
        bool original = BitmapPredicate(entries[i], query, enable);
        bool reduced = ((filter >> i) & 1) &&
                       BitmapPredicate_residual(entries[i], query, enable);
        if (original != rtl.result || reduced != rtl.result) return 1;
      }
    }
  }
}
