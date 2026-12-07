// RUN: split-file %s %t
// RUN: split-file %CIRCT_SOURCE%/test/Dialect/FIRRTL/cpp-storage-layout.fir %t/layout
// RUN: firtool --emit-cpp --cpp-storage-layout %t/layout/grouped.fir -o %t/layout.hpp
// RUN: firtool --emit-cpp --cpp-storage-layout %t/signed.fir -o %t/signed.hpp
// RUN: firtool --emit-cpp %t/operations8.fir -o %t/operations8.hpp
// RUN: firtool --emit-cpp %t/operations65.fir -o %t/operations65.hpp
// RUN: c++ -std=c++17 -Wall -Wextra -Werror -I%t -I%INC% %t/check.cpp -o %t/check
// RUN: %t/check
// RUN: c++ -std=c++17 -Wall -Wextra -Werror -I%INC% %t/bits.cpp -o %t/bits-check
// RUN: %t/bits-check
// RUN: firtool --emit-cpp --cpp-predicate %t/wide-predicate.fir -o %t/wide-predicate.hpp
// RUN: c++ -std=c++17 -Wall -Wextra -Werror -I%t %t/wide-predicate.cpp -o %t/wide-predicate-check
// RUN: %t/wide-predicate-check

//--- check.cpp
#include "layout.hpp"
#include "signed.hpp"
#include "operations8.hpp"
#include "operations65.hpp"
#include "circt/Target/CppRuntime/Storage.h"
#include <cassert>
#include <random>
using Layout = layout_Storage_0;
static_assert(Layout::groups[3] == Layout::groups[4]);
static_assert(Layout::groups[1] != Layout::groups[2]);
int main() {
  using Model = intention::StorageModelWithLayout<72, Layout>;
  static_assert(sizeof(Model) == sizeof(Model::State));
  Model model;
  std::array<std::bitset<150>, 72> reference{};
  std::mt19937_64 random(6);
  for (unsigned cycle = 0; cycle < 40; ++cycle) {
    auto next = model;
    for (unsigned j = 0; j < 20; ++j) {
      const unsigned index = random() % 74;
      const auto value = intention::Bits<150>::from_words(std::array<std::uint64_t, 3>{{random(), random(), random()}});
      if (j % 2) next.write<0, 150>(true, index, value);
      else next.write<5, 138>(true, index, value);
      if (index < 72)
        for (unsigned bit = (j % 2 ? 0 : 5); bit < (j % 2 ? 150 : 143); ++bit)
          reference[index][bit] = (value.word((bit - (j % 2 ? 0 : 5)) / 64) >>
                                  ((bit - (j % 2 ? 0 : 5)) % 64)) & 1;
    }
    // Callbacks read the committed object and preserve source operation order.
    auto pending = next;
    pending.update(model, true, [](const auto &current, std::size_t i) {
      return current.read(i);
    });
    for (unsigned i = 0; i < 72; ++i)
      assert(static_cast<bool>(pending.read(i) == model.read(i)));
    model = next;
    for (unsigned i = 0; i < 72; ++i)
      for (unsigned bit = 0; bit < 150; ++bit)
        assert(((model.read(i).word(bit / 64) >> (bit % 64)) & 1) == reference[i][bit]);
    for (unsigned i = 0; i < 72; ++i) {
      const auto wide = model.readField<5, 138>(i);
      for (unsigned bit = 0; bit < 138; ++bit)
        assert(((wide.word(bit / 64) >> (bit % 64)) & 1) == reference[i][bit + 5]);
      assert((model.readField<128, 1>(i) == reference[i][128]));
      assert((model.readField<140, 10>(i) == (reference[i] >> 140).to_ullong()));
    }
    assert((!static_cast<bool>(model.readField<5, 138>(72))));
    assert(!static_cast<bool>(model.read(72)));
  }
  Layout::State<72> state;
  const auto &view = state;
  static_assert(!std::is_const_v<std::remove_reference_t<decltype(state.group<0>())>>);
  static_assert(std::is_const_v<std::remove_reference_t<decltype(view.group<0>())>>);
  static_assert(std::is_same_v<decltype(view.group<Layout::groups[5]>()), const std::bitset<72> &>);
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
  layout_StorageSigned::Entry signedEntry{};
  signedEntry.f_value = -1;
  const auto packed = layout_StorageSigned::pack(signedEntry);
  assert(packed.word(0) == UINT64_MAX && packed.word(1) == UINT64_MAX &&
         packed.word(2) == 1);
  assert(static_cast<bool>(layout_StorageSigned::unpack(packed).f_value ==
                          intention::Bits<129, true>{-1}));
  for (std::uint64_t value = 0; value != 256; ++value) {
    std::uint64_t parity = 0;
    for (unsigned bit = 0; bit != 8; ++bit)
      parity ^= (value >> bit) & 1;
    assert(Operations8(value, 0) == parity);
    assert(Operations8(value, 1) == ((value << 8) | value));
    assert(Operations8(value, 2) == (value | (value & 128 ? 0xff00 : 0)));
    const auto high = value & 1;
    const auto wide = intention::Bits<65>::from_words(
        std::array<std::uint64_t, 2>{{value, high}});
    const auto reduced = Operations65(wide, 0);
    assert(reduced.word(0) == (parity ^ high) && reduced.word(1) == 0 &&
           reduced.word(2) == 0);
    const auto repeated = Operations65(wide, 1);
    assert(repeated.word(0) == value &&
           repeated.word(1) == ((value << 1) | high) &&
           repeated.word(2) == (high << 1));
    const auto extended = Operations65(wide, 2);
    assert(extended.word(0) == value &&
           extended.word(1) == (high ? UINT64_MAX : 0) &&
           extended.word(2) == (high ? 3 : 0));
  }
}

//--- operations8.fir
FIRRTL version 3.3.0
circuit Operations8 :
  module Operations8 :
    input value : UInt<8>
    input mode : UInt<2>
    output result : UInt<16>
    connect result, mux(eq(mode, UInt<2>(0)), xorr(value), mux(eq(mode, UInt<2>(1)), cat(value, value), asUInt(pad(asSInt(value), 16))))

//--- operations65.fir
FIRRTL version 3.3.0
circuit Operations65 :
  module Operations65 :
    input value : UInt<65>
    input mode : UInt<2>
    output result : UInt<130>
    connect result, mux(eq(mode, UInt<2>(0)), xorr(value), mux(eq(mode, UInt<2>(1)), cat(value, value), asUInt(pad(asSInt(value), 130))))

//--- signed.fir
FIRRTL version 3.3.0
circuit StorageSigned :
  module StorageSigned :
    input argument_0 : {value : SInt<129>}

//--- bits.cpp
#include "circt/Target/CppRuntime/Bits.h"
#include <cassert>
using intention::Bits;
template<unsigned Width, bool Signed, class Integer>
constexpr bool checkAssignment(Integer source) {
  const Bits<Width, Signed> constructed{source};
  Bits<Width, Signed> assigned, named;
  assigned = source;
  named.assign(source);
  return static_cast<bool>(assigned == constructed) &&
         static_cast<bool>(named == constructed);
}
static_assert(checkAssignment<129, true>(-1));
static_assert(checkAssignment<129, false>(-1));
static_assert(checkAssignment<1434, true>(std::int64_t{-1}));
static_assert(checkAssignment<129, true>(__int128_t{-1}));
static_assert(checkAssignment<129, true>(~__uint128_t{0}));
static_assert(Bits<129, true>{__int128_t{-1}}.word(2) == 1);
static_assert(Bits<129, true>{~__uint128_t{0}}.word(2) == 0);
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

//--- wide-predicate.fir
FIRRTL version 3.3.0
circuit WidePredicate :
  module WidePredicate :
    input entry : {active : UInt<1>, fields : UInt<2>[205]}
    input key : UInt<128>
    output result : UInt<1>
    connect result, and(entry.active, and(eq(entry.fields[204], bits(key, 1, 0)), bits(key, 127, 127)))

//--- wide-predicate.cpp
#include "wide-predicate.hpp"
#include <bitset>
#include <cassert>
struct Columns {
  using Mask = std::bitset<72>;
  Mask active = ~Mask{};
  auto read(std::size_t) const {
    return intention::Bits<411>{2}.shift_left(intention::Bits<16>{408}) |
           intention::Bits<411>{1}.shift_left(intention::Bits<16>{410});
  }
  template<std::size_t Field> std::uint64_t field(std::size_t) const {
    static_assert(Field == 204); return 2;
  }
  template<std::size_t Field> const Mask &column() const {
    static_assert(Field == 205); return active;
  }
};
int main() {
  auto predicate = predicate_WidePredicate{};
  Columns columns;
  const auto key = intention::Bits<128>::from_words(
      std::array<std::uint64_t, 2>{{2, UINT64_C(1) << 63}});
  assert(predicate.candidates(columns, key).all());
  assert(predicate.candidates(columns, intention::Bits<128>{2}).none());
  assert(predicate(columns, 0, key) == 1);
  assert(predicate(columns, 0, key | intention::Bits<128>{1}) == 0);
  assert(WidePredicate(columns.read(0), key) == 1);
}
