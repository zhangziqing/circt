// RUN: split-file %s %t
// RUN: c++ -std=c++17 -Wall -Wextra -Werror -I%INC% %t/check.cpp -o %t/check
// RUN: %t/check

//--- check.cpp
#include "circt/Target/CppRuntime/Bits.h"
#include <cassert>
using intention::Bits;
int main() {
  const auto all = ~Bits<128>{0};
  const auto carry = all + Bits<128>{1};
  assert(carry.word(0) == 0 && carry.word(1) == 0 && carry.word(2) == 1);
  const Bits<128> truncated = carry;
  assert(!static_cast<bool>(truncated));
  const auto negative = Bits<7, true>{0x7f};
  const Bits<1434, true> extended = negative;
  assert(static_cast<bool>(extended.all()));
  assert(static_cast<bool>(extended < Bits<1, true>{0}));
  assert(static_cast<bool>((extended * extended) == Bits<2868, true>{1}));
  const auto mask = Bits<128>::from_words(0x8000000000000001ULL, 0xfedcba9876543210ULL);
  assert((mask.slice<127, 64>().to_uint64() == 0x8000000000000001ULL));
  assert((mask.slice<63, 0>().to_uint64() == 0xfedcba9876543210ULL));
  const auto joined = mask.concat(Bits<7>{0x5a});
  assert((joined.slice<134, 7>().raw() == mask.raw()));
  assert((joined.slice<6, 0>().to_uint64() == 0x5a));
  assert(!static_cast<bool>(mask.shift_left(Bits<8>{128})));
  assert(!static_cast<bool>(mask >> Bits<8>{129}));
  assert(static_cast<bool>((extended >> Bits<16>{2000}).all()));
  assert(static_cast<bool>(intention::mux(Bits<1>{1}, mask, Bits<128>{0}) == mask));
  Bits<1434> value{1};
  value <<= Bits<16>{1300};
  assert(value.word(20) == (std::uint64_t{1} << 20));
  value >>= Bits<16>{1300};
  assert(static_cast<bool>(value == Bits<1434>{1}));
}
