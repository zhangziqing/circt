; REQUIRES: verilator
; RUN: split-file %s %t
; RUN: firtool --emit-cpp %t/wide.fir -o %t/wide.hpp
; RUN: firtool --disable-all-randomization %t/wide.fir -o %t/wide.sv
; RUN: env CCACHE_DISABLE=1 verilator --cc --exe --build -j 1 --Mdir %t/obj --top-module WideCpp -CFLAGS "-std=c++17 -I%t" %t/wide.sv %t/check.cpp -o %t/check
; RUN: %t/check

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

;--- check.cpp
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
