; REQUIRES: verilator
; RUN: split-file %s %t
; RUN: firtool --format=fir --emit-cpp --disable-all-randomization %t/scalar.fir -o %t/scalar.hpp
; RUN: firtool --format=fir --verilog --disable-all-randomization %t/scalar.fir -o %t/scalar.sv
; RUN: env CCACHE_DISABLE=1 verilator --cc --exe --build -j 1 --Mdir %t/obj --top-module ScalarCpp -CFLAGS "-std=c++17 -I%t" %t/scalar.sv %t/check.cpp -o %t/check
; RUN: %t/check
; RUN: firtool --emit-cpp --cpp-predicate %t/predicate.fir -o %t/predicate.hpp
; RUN: FileCheck %s --check-prefix=PREDICATE < %t/predicate.hpp
; RUN: firtool --emit-cpp --cpp-predicate --cpp-disable-filter %t/predicate.fir | FileCheck %s --check-prefix=SCAN
; RUN: firtool --disable-all-randomization %t/predicate.fir -o %t/predicate.sv
; RUN: env CCACHE_DISABLE=1 verilator --cc --exe --build -j 1 --Mdir %t/predicate-obj --top-module NestedEntry -CFLAGS "-std=c++17 -I%t" %t/predicate.sv %t/predicate.cpp -o %t/predicate-check
; RUN: %t/predicate-check
; RUN: firtool --emit-cpp %t/wide.fir -o %t/wide.hpp
; RUN: firtool --disable-all-randomization %t/wide.fir -o %t/wide.sv
; RUN: env CCACHE_DISABLE=1 verilator --cc --exe --build -j 1 --Mdir %t/wide-obj --top-module WideCpp -CFLAGS "-std=c++17 -I%t" %t/wide.sv %t/wide-check.cpp -o %t/wide-check
; RUN: %t/wide-check

; Both backends consume the same FIRRTL. The driver only supplies inputs and
; compares outputs; it contains no reference implementation of the operations.

; PREDICATE-LABEL: struct columns_NestedEntry_residual
; PREDICATE-NOT: field<3>
; PREDICATE: };
; PREDICATE-LABEL: struct candidates_NestedEntry
; PREDICATE: current.template column<3>()
; PREDICATE: current.template equal<
; SCAN: using predicate_NestedEntry = columns_NestedEntry;

;--- scalar.fir
FIRRTL version 3.3.0
circuit ScalarCpp :
  module ScalarCpp :
    input a : UInt<64>
    input b : UInt<64>
    input shift : UInt<8>
    input op : UInt<5>
    output result : UInt<64>
    node a8 = bits(a, 7, 0)
    node b8 = bits(b, 7, 0)
    node a63 = bits(a, 62, 0)
    node a1 = bits(a, 0, 0)
    connect result, UInt<64>(0)
    when geq(op, UInt<5>(0)) :
      connect result, bits(add(a, b), 63, 0)
    when geq(op, UInt<5>(1)) :
      connect result, bits(sub(a, b), 63, 0)
    when geq(op, UInt<5>(2)) :
      connect result, mul(a8, b8)
    when geq(op, UInt<5>(3)) :
      connect result, and(a, b)
    when geq(op, UInt<5>(4)) :
      connect result, or(a, b)
    when geq(op, UInt<5>(5)) :
      connect result, xor(a, b)
    when geq(op, UInt<5>(6)) :
      connect result, eq(a, b)
    when geq(op, UInt<5>(7)) :
      connect result, neq(a, b)
    when geq(op, UInt<5>(8)) :
      connect result, lt(a, b)
    when geq(op, UInt<5>(9)) :
      connect result, leq(a, b)
    when geq(op, UInt<5>(10)) :
      connect result, gt(a, b)
    when geq(op, UInt<5>(11)) :
      connect result, geq(a, b)
    when geq(op, UInt<5>(12)) :
      connect result, lt(asSInt(a), asSInt(b))
    when geq(op, UInt<5>(13)) :
      connect result, leq(asSInt(a), asSInt(b))
    when geq(op, UInt<5>(14)) :
      connect result, gt(asSInt(a), asSInt(b))
    when geq(op, UInt<5>(15)) :
      connect result, geq(asSInt(a), asSInt(b))
    when geq(op, UInt<5>(16)) :
      connect result, cat(a8, b8)
    when geq(op, UInt<5>(17)) :
      connect result, bits(a, 63, 56)
    when geq(op, UInt<5>(18)) :
      connect result, dshr(a, shift)
    when geq(op, UInt<5>(19)) :
      connect result, asUInt(dshr(asSInt(a), shift))
    when geq(op, UInt<5>(20)) :
      connect result, dshr(a63, shift)
    when geq(op, UInt<5>(21)) :
      connect result, asUInt(dshr(asSInt(a63), shift))
    when geq(op, UInt<5>(22)) :
      connect result, dshr(a8, shift)
    when geq(op, UInt<5>(23)) :
      connect result, asUInt(dshr(asSInt(a8), shift))
    when geq(op, UInt<5>(24)) :
      connect result, dshl(a8, bits(shift, 2, 0))
    when geq(op, UInt<5>(25)) :
      connect result, mux(bits(b, 0, 0), a, b)
    when geq(op, UInt<5>(26)) :
      connect result, UInt<64>(18446744073709551615)
    when geq(op, UInt<5>(27)) :
      connect result, dshr(a1, shift)
    when geq(op, UInt<5>(28)) :
      connect result, and(a1, bits(b, 0, 0))
    when geq(op, UInt<5>(29)) :
      connect result, lt(asSInt(a8), asSInt(b8))
    when geq(op, UInt<5>(30)) :
      connect result, bits(add(a8, b8), 7, 0)
    when geq(op, UInt<5>(31)) :
      connect result, mux(a1, a63, bits(b, 62, 0))

;--- check.cpp
#include "VScalarCpp.h"
#include "scalar.hpp"
#include <cinttypes>
#include <cstdio>
#include <random>

int main() {
  VScalarCpp rtl;
  auto check = [&](std::uint64_t a, std::uint64_t b, std::uint64_t shift,
                   unsigned op) {
    rtl.a = a;
    rtl.b = b;
    rtl.shift = shift & 255;
    rtl.op = op;
    rtl.eval();
    auto actual = ScalarCpp(a, b, shift, op);
    if (actual == rtl.result)
      return true;
    std::fprintf(stderr, "op=%u a=%016" PRIx64 " b=%016" PRIx64
                        " shift=%" PRIu64 ": cpp=%016" PRIx64
                        " rtl=%016" PRIx64 "\n",
                 op, a, b, shift, actual, std::uint64_t(rtl.result));
    return false;
  };
  const std::uint64_t values[] = {0, 1, 127, 128, 255, UINT64_C(1) << 62,
      (UINT64_C(1) << 63) - 1, UINT64_C(1) << 63, UINT64_MAX,
      UINT64_C(0x123456789abcdef0)};
  const std::uint64_t shifts[] = {0, 1, 7, 8, 9, 62, 63, 64, 65, UINT64_MAX};
  for (auto a : values)
    for (auto b : values)
      for (auto shift : shifts)
        for (unsigned op = 0; op != 32; ++op)
          if (!check(a, b, shift, op))
            return 1;
  std::mt19937_64 random(0);
  for (unsigned i = 0; i != 128; ++i) {
    auto a = random(), b = random(), shift = random();
    for (unsigned op = 0; op != 32; ++op)
      if (!check(a, b, shift, op))
        return 1;
  }
}

;--- predicate.fir
FIRRTL version 3.3.0
circuit NestedEntry :
  module NestedEntry :
    input entry : {x : UInt<1>, group : {s : SInt<3>, values : UInt<2>[2]}}
    input query : UInt<6>
    output result : UInt<1>
    node signedTest = lt(entry.group.s, asSInt(bits(query, 2, 0)))
    node vectorTest = eq(xor(entry.group.values[0], entry.group.values[1]), bits(query, 4, 3))
    node equal = eq(entry.group.values[0], bits(query, 4, 3))
    node signedEqual = eq(asSInt(bits(query, 2, 0)), entry.group.s)
    node first = or(equal, entry.x)
    node second = or(equal, signedEqual)
    node gate = lt(query, UInt<6>(48))
    connect result, and(gate, and(or(entry.x, bits(query, 5, 5)), and(and(first, second), or(signedTest, vectorTest))))

;--- predicate.cpp
#include "VNestedEntry.h"
#include "predicate.hpp"
#include <array>
#include <bitset>
#include <unordered_map>

struct State {
  using Mask = std::bitset<65>;
  std::array<std::array<std::uint8_t, 65>, 3> fields{};
  std::array<std::unordered_map<std::uint64_t, Mask>, 3> indices;
  mutable std::array<unsigned, 3> lookups{};
  mutable unsigned fieldReads = 0;
  Mask x;
  State() {
    for (auto &index : indices) index[0] = ~Mask{};
  }
  template<std::size_t F> std::uint64_t set(std::size_t i, unsigned value) {
    indices[F][fields[F][i]][i] = false;
    fields[F][i] = value;
    indices[F][value][i] = true;
    return value;
  }
  template<std::size_t F> Mask equal(std::uint64_t key) const {
    ++lookups[F];
    auto found = indices[F].find(key);
    return found == indices[F].end() ? Mask{} : found->second;
  }
  template<std::size_t F> const auto &column() const {
    if constexpr (F < 3) return fields[F];
    else return x;
  }
  template<std::size_t F> std::uint64_t field(std::size_t i) const {
    ++fieldReads;
    return column<F>()[i];
  }
};
int main() {
  VNestedEntry rtl;
  State state;
  for (unsigned entry = 0; entry < 256; ++entry) {
    auto i = entry % 65;
    rtl.entry_group_values_0 = state.set<0>(i, entry & 3);
    rtl.entry_group_values_1 = state.set<1>(i, (entry >> 2) & 3);
    rtl.entry_group_s = state.set<2>(i, (entry >> 4) & 7);
    state.x[i] = entry >> 7;
    rtl.entry_x = state.x[i];
    for (unsigned query = 0; query < 64; ++query) {
      rtl.query = query;
      rtl.eval();
      state.lookups = {};
      state.fieldReads = 0;
      auto candidates = predicate_NestedEntry{}.candidates(state, query);
      // Candidate nodes use indices, share repeated equalities and stop after
      // a failed external gate. Entry comparisons remain in the residual.
      if (state.fieldReads || state.lookups[0] > 1 || state.lookups[2] > 1)
        return 2;
      if (query >= 48 && (state.lookups[0] || state.lookups[2])) return 3;
      auto actual = candidates[i] && predicate_NestedEntry{}(state, i, query);
      if (actual != rtl.result) return 1;
    }
  }
}

;--- wide.fir
FIRRTL version 3.3.0
circuit WideCpp :
  module WideCpp :
    input entry : { info : { vmask : UInt<128>, data : UInt<65> }, status : { allocated : UInt<1>, blocking : UInt<1> }, padding : UInt<1239> }
    input key : UInt<128>
    input shift : UInt<8>
    input op : UInt<3>
    output result : UInt<1434>
    wire next : { info : { vmask : UInt<128>, data : UInt<65> }, status : { allocated : UInt<1>, blocking : UInt<1> }, padding : UInt<1239> }
    connect next, entry
    when eq(op, UInt<3>(1)) :
      connect next.info.vmask, xor(entry.info.vmask, key)
    when eq(op, UInt<3>(2)) :
      connect next.info.data, bits(add(entry.info.data, UInt<65>(1)), 64, 0)
    when eq(op, UInt<3>(3)) :
      connect next.info.vmask, dshr(entry.info.vmask, shift)
    when eq(op, UInt<3>(4)) :
      connect next.info.vmask, asUInt(dshr(asSInt(entry.info.vmask), shift))
    when eq(op, UInt<3>(5)) :
      connect next.status.blocking, lt(asSInt(entry.info.data), asSInt(bits(key, 64, 0)))
    when eq(op, UInt<3>(6)) :
      connect next.status.allocated, eq(entry.info.vmask, key)
    when eq(op, UInt<3>(7)) :
      connect next.info.vmask, bits(dshl(entry.info.vmask, shift), 127, 0)
    connect result, cat(cat(next.info.vmask, next.info.data), cat(cat(next.status.allocated, next.status.blocking), next.padding))

;--- wide-check.cpp
#include "VWideCpp.h"
#include "wide.hpp"
#include <cassert>
#include <random>
struct Columns {
  intention::Bits<1434> bits;
  auto read(std::size_t) const { return bits; }
  template<std::size_t F> auto field(std::size_t) const {
    constexpr unsigned widths[]{1239, 1, 1, 65, 128};
    constexpr unsigned offsets[]{0, 1239, 1240, 1241, 1306};
    return bits.template slice<offsets[F] + widths[F] - 1, offsets[F]>();
  }
};
int main() {
  VWideCpp rtl;
  std::mt19937_64 random(20261206);
  for (unsigned i = 0; i < 2000; ++i) {
    std::array<std::uint64_t, 23> entry{};
    std::array<std::uint64_t, 2> key{{random(), random()}};
    for (auto &word : entry) word = random();
    auto bits = intention::Bits<1434>::from_words(entry);
    auto query = intention::Bits<128>::from_words(key);
    auto vmask = bits.slice<1433, 1306>();
    auto data = bits.slice<1305, 1241>();
    auto padding = bits.slice<1238, 0>();
    for (unsigned j = 0; j < 4; ++j) rtl.entry_info_vmask[j] = static_cast<std::uint32_t>(vmask.word(j / 2) >> (32 * (j % 2)));
    for (unsigned j = 0; j < 3; ++j) rtl.entry_info_data[j] = static_cast<std::uint32_t>(data.word(j / 2) >> (32 * (j % 2)));
    for (unsigned j = 0; j < 39; ++j) rtl.entry_padding[j] = static_cast<std::uint32_t>(padding.word(j / 2) >> (32 * (j % 2)));
    rtl.entry_status_blocking = bits.slice<1239, 1239>().to_uint64();
    rtl.entry_status_allocated = bits.slice<1240, 1240>().to_uint64();
    for (unsigned j = 0; j < 4; ++j) rtl.key[j] = static_cast<std::uint32_t>(key[j / 2] >> (32 * (j % 2)));
    rtl.shift = i % 256;
    rtl.op = i % 8;
    rtl.eval();
    auto actual = WideCpp(bits, query, rtl.shift, rtl.op);
    auto columns = columns_WideCpp{}(Columns{bits}, 0, query, rtl.shift, rtl.op);
    assert(static_cast<bool>(actual == columns));
    for (unsigned j = 0; j < 45; ++j)
      assert(static_cast<std::uint32_t>(actual.word(j / 2) >> (32 * (j % 2))) == rtl.result[j]);
  }
}
