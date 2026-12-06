// RUN: split-file %s %t
// RUN: split-file %CIRCT_SOURCE%/test/Dialect/FIRRTL/cpp-storage-layout.fir %t/layout
// RUN: firtool --emit-cpp --cpp-storage-layout %t/layout/grouped.fir -o %t/layout.hpp
// RUN: c++ -std=c++17 -Wall -Wextra -Werror -I%t %t/check.cpp -o %t/check
// RUN: %t/check

//--- check.cpp
#include "layout.hpp"
#include <cassert>
using Layout = layout_Storage_0;
static_assert(Layout::groups[3] == Layout::groups[4]);
static_assert(Layout::groups[1] != Layout::groups[2]);
int main() {
  Layout::State<72> state;
  static_assert(std::is_same_v<decltype(state.column<5>()), const std::bitset<72> &>);
  const auto mask = intention::Bits<128>::from_words(0x8000000000000001ULL, 0xfedcba9876543210ULL);
  state.set<0>(0, mask);
  state.set<3>(0, 15);
  state.set<4>(0, 7);
  state.set<5>(0, 1);
  state.set<3>(0, 2);
  assert(state.field<3>(0) == 2 && state.field<4>(0) == 7);
  assert(static_cast<bool>(state.field<0>(0) == mask));
  assert(state.column<5>()[0]);
  state.set<5>(0, 0);
  assert(!state.column<5>()[0]);
  std::array<std::uint64_t, 3> words{{0xfedcba9876543210ULL, 0x0123456789abcdefULL, 0x3fffff}};
  const auto bits = intention::Bits<150>::from_words(words);
  auto entry = Layout::unpack(bits);
  assert(static_cast<bool>(Layout::pack(entry) == bits));
  assert(static_cast<bool>(entry.f_vmask == bits.slice<127, 0>()));
  entry.f_pair.f_a = 5;
  assert((Layout::pack(entry).slice<148, 146>().to_uint64() == 5));
}
