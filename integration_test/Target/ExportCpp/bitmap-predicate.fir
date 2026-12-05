; REQUIRES: verilator
; RUN: split-file %s %t
; RUN: firtool --format=fir --emit-cpp --cpp-predicate %t/predicate.fir -o %t/predicate.hpp
; RUN: firtool --format=fir --disable-all-randomization %t/predicate.fir -o %t/predicate.sv
; RUN: env CCACHE_DISABLE=1 verilator --cc --exe --build -j 1 --Mdir %t/obj --top-module BitmapPredicate -CFLAGS "-std=c++17 -I%t" %t/predicate.sv %t/check.cpp -o %t/check
; RUN: %t/check

; The OR containing address equality is mixed and must remain in the residual.
; The other OR is completely representable by field planes and a query bit.
;--- predicate.fir
FIRRTL version 3.3.0
circuit BitmapPredicate :
  module BitmapPredicate :
    input entry : {active : UInt<1>, ready : UInt<1>, value : UInt<6>}
    input query : UInt<8>
    input enable : UInt<1>
    output result : UInt<1>
    node a = entry.active
    node b = entry.ready
    node indexed = and(a, or(b, enable))
    node mixed = or(eq(bits(entry.value, 3, 0), bits(query, 3, 0)), bits(entry.value, 5, 5))
    connect result, and(indexed, mixed)

;--- check.cpp
#include "VBitmapPredicate.h"
#include "predicate.hpp"
#include <array>
#include <bitset>
#include <cstdint>
#include <random>

struct State {
  using Mask = std::bitset<64>;
  std::array<std::uint64_t, 64> value{};
  Mask ready, active;
  template<std::size_t F> const auto &column() const {
    if constexpr (F == 0) return value;
    else if constexpr (F == 1) return ready;
    else return active;
  }
  template<std::size_t F> std::uint64_t field(std::size_t i) const {
    return column<F>()[i];
  }
};
int main() {
  VBitmapPredicate rtl;
  std::mt19937_64 random(0);
  for (unsigned round = 0; round < 512; ++round) {
    std::array<std::uint64_t, 64> entries{};
    State state;
    for (unsigned i = 0; i < 64; ++i) {
      entries[i] = random() & 255;
      state.value[i] = entries[i] & 63;
      state.ready[i] = (entries[i] >> 6) & 1;
      state.active[i] = (entries[i] >> 7) & 1;
    }
    for (unsigned enable = 0; enable < 2; ++enable) {
      auto query = random() & 255;
      auto filter = predicate_BitmapPredicate{}.candidates(state, query, enable);
      for (unsigned i = 0; i < 64; ++i) {
        rtl.entry_value = state.value[i];
        rtl.entry_ready = state.ready[i];
        rtl.entry_active = state.active[i];
        rtl.query = query;
        rtl.enable = enable;
        rtl.eval();
        bool original = BitmapPredicate(entries[i], query, enable);
        bool reduced = filter[i] &&
                       predicate_BitmapPredicate{}(state, i, query, enable);
        if (original != rtl.result || reduced != rtl.result) return 1;
      }
    }
  }
}
