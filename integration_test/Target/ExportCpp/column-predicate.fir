; REQUIRES: verilator
; RUN: split-file %s %t
; RUN: firtool --format=fir --emit-cpp --cpp-predicate %t/predicate.fir -o %t/predicate.hpp
; RUN: firtool --format=fir --emit-cpp --cpp-predicate %t/scan.fir -o %t/scan.hpp
; RUN: firtool --format=fir --disable-all-randomization %t/predicate.fir -o %t/predicate.sv
; RUN: env CCACHE_DISABLE=1 verilator --cc --exe --build -j 1 --Mdir %t/obj --top-module ColumnPredicate -CFLAGS "-std=c++17 -I%t" %t/predicate.sv %t/check.cpp -o %t/check
; RUN: %t/check

;--- predicate.fir
FIRRTL version 3.3.0
circuit ColumnPredicate :
  module ColumnPredicate :
    input entry : {z : UInt<30>, y : UInt<1>, x : UInt<1>}
    input query : UInt<30>
    input enable : UInt<1>
    output result : UInt<1>
    node x = entry.x
    node y = entry.y
    node z = entry.z
    connect result, and(and(x, or(y, enable)), lt(z, query))

;--- scan.fir
FIRRTL version 3.3.0
circuit ColumnScan :
  module ColumnScan :
    input entry : {z : UInt<30>, y : UInt<1>, x : UInt<1>}
    input query : UInt<30>
    output result : UInt<1>
    connect result, or(and(entry.x, lt(entry.z, query)), entry.y)

;--- check.cpp
#include "VColumnPredicate.h"
#include "predicate.hpp"
#include "scan.hpp"
#include <array>
#include <bitset>
#include <cstdint>
#include <random>

// No packed Entry array or read() adapter: generated code must read columns.
template<std::size_t N> struct State {
  using Mask = std::bitset<N>;
  Mask x, y;
  std::array<std::uint32_t, N> z{};
  template<std::size_t F> const auto &column() const {
    if constexpr (F == 0) return x;
    else if constexpr (F == 1) return y;
    else return z;
  }
  template<std::size_t F> std::uint64_t field(std::size_t i) const {
    return column<F>()[i];
  }
};
template<std::size_t N> bool check(VColumnPredicate &rtl) {
  State<N> state;
  std::mt19937_64 random(N);
  for (unsigned round = 0; round < 256; ++round) {
    for (unsigned i = 0; i < N; ++i) {
      state.x[i] = random() & 1;
      state.y[i] = random() & 1;
      state.z[i] = random() & 0x3fffffff;
    }
    for (unsigned enable = 0; enable < 2; ++enable) {
      auto query = random() & 0x3fffffff;
      auto candidates = predicate_ColumnPredicate{}.candidates(state, query, enable);
      for (unsigned i = 0; i < N; ++i) {
        rtl.entry_x = state.x[i];
        rtl.entry_y = state.y[i];
        rtl.entry_z = state.z[i];
        rtl.query = query;
        rtl.enable = enable;
        rtl.eval();
        auto original = columns_ColumnPredicate{}(state, i, query, enable);
        bool reduced = candidates[i] &&
            predicate_ColumnPredicate{}(state, i, query, enable);
        if (original != rtl.result || reduced != rtl.result) return false;
        auto scan = predicate_ColumnScan{}(state, i, query);
        if (scan != ((state.x[i] && state.z[i] < query) || state.y[i])) return false;
      }
    }
  }
  return true;
}
int main() {
  VColumnPredicate rtl;
  return check<1>(rtl) && check<64>(rtl) && check<65>(rtl) && check<129>(rtl) ? 0 : 1;
}
