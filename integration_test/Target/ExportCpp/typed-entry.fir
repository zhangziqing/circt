; REQUIRES: verilator
; RUN: split-file %s %t
; RUN: firtool --emit-cpp --cpp-predicate %t/predicate.fir -o %t/predicate.hpp
; RUN: firtool --disable-all-randomization %t/predicate.fir -o %t/predicate.sv
; RUN: env CCACHE_DISABLE=1 verilator --cc --exe --build -j 1 --Mdir %t/obj --top-module NestedEntry -CFLAGS "-std=c++17 -I%t" %t/predicate.sv %t/check.cpp -o %t/check
; RUN: %t/check

;--- predicate.fir
FIRRTL version 3.3.0
circuit NestedEntry :
  module NestedEntry :
    input entry : {x : UInt<1>, group : {s : SInt<3>, values : UInt<2>[2]}}
    input query : UInt<5>
    output result : UInt<1>
    node signedTest = lt(entry.group.s, asSInt(bits(query, 2, 0)))
    node vectorTest = eq(xor(entry.group.values[0], entry.group.values[1]), bits(query, 4, 3))
    connect result, and(entry.x, and(signedTest, vectorTest))

;--- check.cpp
#include "VNestedEntry.h"
#include "predicate.hpp"
#include <array>
#include <bitset>
#include <cstdint>

struct State {
  using Mask = std::bitset<65>;
  std::array<std::uint8_t, 65> a{}, b{}, s{};
  Mask x;
  template<std::size_t F> const auto &column() const {
    if constexpr (F == 0) return a;
    else if constexpr (F == 1) return b;
    else if constexpr (F == 2) return s;
    else return x;
  }
  template<std::size_t F> std::uint64_t field(std::size_t i) const {
    return column<F>()[i];
  }
};
int main() {
  VNestedEntry rtl;
  State state;
  for (unsigned entry = 0; entry < 256; ++entry) {
    auto i = entry % 65;
    state.a[i] = entry & 3;
    state.b[i] = (entry >> 2) & 3;
    state.s[i] = (entry >> 4) & 7;
    state.x[i] = entry >> 7;
    rtl.entry_group_values_0 = state.a[i];
    rtl.entry_group_values_1 = state.b[i];
    rtl.entry_group_s = state.s[i];
    rtl.entry_x = state.x[i];
    for (unsigned query = 0; query < 32; ++query) {
      rtl.query = query;
      rtl.eval();
      auto candidates = predicate_NestedEntry{}.candidates(state, query);
      auto actual = candidates[i] && predicate_NestedEntry{}(state, i, query);
      if (actual != rtl.result || NestedEntry(entry, query) != rtl.result ||
          columns_NestedEntry{}(state, i, query) != rtl.result) return 1;
    }
  }
}
