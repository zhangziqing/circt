// SPDX-License-Identifier: MulanPSL-2.0
// Based on the IntentionModel Bits runtime. Shared by generated functions and
// storage adapters; widths and signedness are compile-time hardware metadata.
#ifndef INTENTION_BITS_HPP
#define INTENTION_BITS_HPP
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace intention {
namespace bits_detail {
template <class Integer>
constexpr bool is_integer_v =
    std::is_integral_v<Integer> || std::is_same_v<Integer, __int128_t> ||
    std::is_same_v<Integer, __uint128_t>;
constexpr unsigned maximum(unsigned a, unsigned b) { return a > b ? a : b; }
constexpr unsigned dynamic_left_width(unsigned width, unsigned shift) {
  return shift >= 20 ? 0 : width + (unsigned{1} << shift) - 1;
}
} // namespace bits_detail

// Two-state FIRRTL values. Assignment truncates or sign-extends the source;
// casts reinterpret bits. Unsigned host arithmetic defines overflow precisely.
template <unsigned Width, bool Signed = false>
class Bits {
  static_assert(Width > 0, "Bits width must be positive");
  template <unsigned, bool>
  friend class Bits;
  static constexpr unsigned Words = (Width + 63) / 64;
  std::array<std::uint64_t, Words> value_{};
  constexpr void normalize() {
    if constexpr (Width % 64)
      value_[Words - 1] &= (~std::uint64_t{0} >> (64 - Width % 64));
  }
  constexpr bool negative() const {
    return Signed && ((word((Width - 1) / 64) >> ((Width - 1) % 64)) & 1);
  }
  constexpr std::uint64_t extendedWord(unsigned i) const {
    if (i >= Words)
      return negative() ? ~std::uint64_t{0} : 0;
    auto value = value_[i];
    if constexpr (Width % 64)
      if (i == Words - 1 && negative())
        value |= ~std::uint64_t{0} << (Width % 64);
    return value;
  }
  template <unsigned Other>
  constexpr unsigned shiftAmount(const Bits<Other> &count) const {
    for (unsigned i = 1; i < count.Words; ++i)
      if (count.word(i))
        return Width;
    return count.word(0) >= Width ? Width
                                  : static_cast<unsigned>(count.word(0));
  }
  template <unsigned Result>
  constexpr Bits<Result, Signed> left(unsigned count) const {
    Bits<Result, Signed> result;
    if (count >= Result)
      return result;
    for (unsigned i = count / 64; i < result.Words; ++i) {
      result.value_[i] = extendedWord(i - count / 64) << (count % 64);
      if (count % 64 && i > count / 64)
        result.value_[i] |=
            extendedWord(i - count / 64 - 1) >> (64 - count % 64);
    }
    result.normalize();
    return result;
  }
  template <unsigned Result>
  constexpr Bits<Result, Signed> right(unsigned count) const {
    Bits<Result, Signed> result;
    for (unsigned i = 0; i < result.Words; ++i) {
      result.value_[i] = extendedWord(i + count / 64) >> (count % 64);
      if (count % 64)
        result.value_[i] |= extendedWord(i + count / 64 + 1)
                            << (64 - count % 64);
    }
    result.normalize();
    return result;
  }

public:
  static constexpr unsigned width = Width, word_count = Words;
  static constexpr bool is_signed = Signed;
  constexpr Bits() = default;
  constexpr explicit Bits(__uint128_t value) {
    value_[0] = static_cast<std::uint64_t>(value);
    if constexpr (Words > 1)
      value_[1] = static_cast<std::uint64_t>(value >> 64);
    normalize();
  }
  template <class Integer,
            std::enable_if_t<bits_detail::is_integer_v<Integer>, int> = 0>
  constexpr explicit Bits(Integer value)
      : Bits(static_cast<__uint128_t>(value)) {
    if constexpr (std::is_signed_v<Integer> ||
                  std::is_same_v<Integer, __int128_t>)
      if (value < 0)
        for (unsigned i = 2; i < Words; ++i)
          value_[i] = ~std::uint64_t{0};
    normalize();
  }
  template <unsigned Other, bool Sign>
  constexpr Bits(const Bits<Other, Sign> &other) {
    for (unsigned i = 0; i < Words; ++i)
      value_[i] = other.extendedWord(i);
    normalize();
  }
  static constexpr Bits from_words(std::uint64_t high, std::uint64_t low) {
    Bits result{low};
    if constexpr (Words > 1)
      result.value_[1] = high;
    result.normalize();
    return result;
  }
  static constexpr Bits
  from_words(const std::array<std::uint64_t, Words> &words) {
    Bits result;
    result.value_ = words;
    result.normalize();
    return result;
  }
  constexpr std::uint64_t word(unsigned i) const {
    return i < Words ? value_[i] : 0;
  }
  constexpr __uint128_t raw() const {
    static_assert(Width <= 128, "use word() to export a wide value");
    return __uint128_t{word(0)} | (__uint128_t{word(1)} << 64);
  }
  constexpr __uint128_t extended() const {
    static_assert(Width <= 128, "use typed conversion to extend a wide value");
    return __uint128_t{extendedWord(0)} | (__uint128_t{extendedWord(1)} << 64);
  }
  constexpr std::uint64_t to_uint64() const {
    static_assert(Width <= 64,
                  "slice or truncate a wide value before exporting it");
    return word(0);
  }
  constexpr explicit operator bool() const {
    for (auto value : value_)
      if (value)
        return true;
    return false;
  }
  template <unsigned Other, bool Sign>
  constexpr Bits &assign(const Bits<Other, Sign> &other) {
    *this = Bits{other};
    return *this;
  }
  template <class Integer,
            std::enable_if_t<bits_detail::is_integer_v<Integer>, int> = 0>
  constexpr Bits &assign(Integer value) {
    *this = Bits{value};
    return *this;
  }
  constexpr Bits &assign(__uint128_t value) {
    *this = Bits{value};
    return *this;
  }
  template <unsigned Other, bool Sign>
  constexpr Bits &operator=(const Bits<Other, Sign> &other) {
    return assign(other);
  }
  template <class Integer,
            std::enable_if_t<bits_detail::is_integer_v<Integer>, int> = 0>
  constexpr Bits &operator=(Integer value) {
    return assign(value);
  }
  constexpr Bits &operator=(__uint128_t value) { return assign(value); }

  template <unsigned Other>
  constexpr Bits<bits_detail::maximum(Width, Other) + 1, Signed>
  operator+(const Bits<Other, Signed> &other) const {
    using Result = Bits<bits_detail::maximum(Width, Other) + 1, Signed>;
    Result lhs{*this}, rhs{other}, result;
    __uint128_t carry = 0;
    for (unsigned i = 0; i < result.Words; ++i) {
      carry += __uint128_t{lhs.word(i)} + rhs.word(i);
      result.value_[i] = static_cast<std::uint64_t>(carry);
      carry >>= 64;
    }
    result.normalize();
    return result;
  }
  template <unsigned Other>
  constexpr Bits<bits_detail::maximum(Width, Other) + 1, Signed>
  operator-(const Bits<Other, Signed> &other) const {
    using Result = Bits<bits_detail::maximum(Width, Other) + 1, Signed>;
    Result lhs{*this}, rhs{other}, result;
    __uint128_t borrow = 0;
    for (unsigned i = 0; i < result.Words; ++i) {
      auto sub = __uint128_t{rhs.word(i)} + borrow;
      result.value_[i] =
          static_cast<std::uint64_t>(__uint128_t{lhs.word(i)} - sub);
      borrow = __uint128_t{lhs.word(i)} < sub;
    }
    result.normalize();
    return result;
  }
  template <unsigned Other>
  constexpr Bits<Width + Other, Signed>
  operator*(const Bits<Other, Signed> &other) const {
    using Result = Bits<Width + Other, Signed>;
    Result lhs{*this}, rhs{other}, result;
    for (unsigned i = 0; i < result.Words; ++i) {
      __uint128_t carry = 0;
      for (unsigned j = 0; i + j < result.Words; ++j) {
        carry += __uint128_t{lhs.word(i)} * rhs.word(j) + result.value_[i + j];
        result.value_[i + j] = static_cast<std::uint64_t>(carry);
        carry >>= 64;
      }
    }
    result.normalize();
    return result;
  }
  template <unsigned Other>
  constexpr Bits<bits_detail::maximum(Width, Other)>
  operator&(const Bits<Other, Signed> &other) const {
    Bits<bits_detail::maximum(Width, Other)> result;
    for (unsigned i = 0; i < result.Words; ++i)
      result.value_[i] = extendedWord(i) & other.extendedWord(i);
    result.normalize();
    return result;
  }
  template <unsigned Other>
  constexpr Bits<bits_detail::maximum(Width, Other)>
  operator|(const Bits<Other, Signed> &other) const {
    Bits<bits_detail::maximum(Width, Other)> result;
    for (unsigned i = 0; i < result.Words; ++i)
      result.value_[i] = extendedWord(i) | other.extendedWord(i);
    result.normalize();
    return result;
  }
  template <unsigned Other>
  constexpr Bits<bits_detail::maximum(Width, Other)>
  operator^(const Bits<Other, Signed> &other) const {
    Bits<bits_detail::maximum(Width, Other)> result;
    for (unsigned i = 0; i < result.Words; ++i)
      result.value_[i] = extendedWord(i) ^ other.extendedWord(i);
    result.normalize();
    return result;
  }
  constexpr Bits<Width> operator~() const {
    Bits<Width> result;
    for (unsigned i = 0; i < Words; ++i)
      result.value_[i] = ~value_[i];
    result.normalize();
    return result;
  }
  constexpr Bits<Width + 1, true> operator-() const {
    return Bits<Width + 1, true>{Bits<Width, Signed>{0} - *this};
  }
  template <unsigned Other>
  constexpr Bits<1> operator==(const Bits<Other, Signed> &other) const {
    constexpr unsigned count = (bits_detail::maximum(Width, Other) + 63) / 64;
    for (unsigned i = 0; i < count; ++i)
      if (extendedWord(i) != other.extendedWord(i))
        return Bits<1>{0};
    return Bits<1>{1};
  }
  template <unsigned Other>
  constexpr Bits<1> operator!=(const Bits<Other, Signed> &other) const {
    return Bits<1>{!static_cast<bool>(*this == other)};
  }
  template <unsigned Other>
  constexpr Bits<1> operator<(const Bits<Other, Signed> &other) const {
    if (negative() != other.negative())
      return Bits<1>{negative()};
    unsigned i = (bits_detail::maximum(Width, Other) + 63) / 64;
    while (i--)
      if (extendedWord(i) != other.extendedWord(i))
        return Bits<1>{extendedWord(i) < other.extendedWord(i)};
    return Bits<1>{0};
  }
  template <unsigned Other>
  constexpr Bits<1> operator<=(const Bits<Other, Signed> &other) const {
    return Bits<1>{!static_cast<bool>(other < *this)};
  }
  template <unsigned Other>
  constexpr Bits<1> operator>(const Bits<Other, Signed> &other) const {
    return other < *this;
  }
  template <unsigned Other>
  constexpr Bits<1> operator>=(const Bits<Other, Signed> &other) const {
    return Bits<1>{!static_cast<bool>(*this < other)};
  }

  template <unsigned High, unsigned Low>
  constexpr Bits<High - Low + 1> slice() const {
    static_assert(Low <= High && High < Width, "invalid Bits slice");
    return Bits<High - Low + 1>{as_uint().template right<Width>(Low)};
  }
  template <unsigned Count>
  constexpr Bits<Count> head() const {
    static_assert(Count > 0 && Count <= Width, "invalid Bits head");
    return slice<Width - 1, Width - Count>();
  }
  template <unsigned Count>
  constexpr Bits<Width - Count> tail() const {
    static_assert(Count < Width, "invalid Bits tail");
    return Bits<Width - Count>{as_uint()};
  }
  constexpr Bits<Width> as_uint() const {
    return Bits<Width>::from_words(value_);
  }
  constexpr Bits<Width, true> as_sint() const {
    return Bits<Width, true>::from_words(value_);
  }
  constexpr Bits<Width + (Signed ? 0 : 1), true> cvt() const { return *this; }
  template <unsigned Target>
  constexpr Bits<bits_detail::maximum(Width, Target), Signed> pad() const {
    return *this;
  }
  template <unsigned Other, bool Sign>
  constexpr Bits<Width + Other> concat(const Bits<Other, Sign> &other) const {
    return as_uint().template left<Width + Other>(Other).as_uint() |
           Bits<Width + Other>{other.as_uint()};
  }
  template <unsigned Count>
  constexpr Bits<Width + Count, Signed> shl() const {
    return left<Width + Count>(Count);
  }
  template <unsigned Count>
  constexpr Bits<(Count < Width ? Width - Count : 1), Signed> shr() const {
    return right<(Count < Width ? Width - Count : 1)>(Count < Width ? Count
                                                                    : Width);
  }
  template <unsigned Other>
  constexpr Bits<bits_detail::dynamic_left_width(Width, Other), Signed>
  operator<<(const Bits<Other> &count) const {
    constexpr unsigned result = bits_detail::dynamic_left_width(Width, Other);
    return left<result>(Bits<result>{}.shiftAmount(count));
  }
  template <unsigned Other>
  constexpr Bits operator>>(const Bits<Other> &count) const {
    return right<Width>(shiftAmount(count));
  }
  template <unsigned Other>
  constexpr Bits &operator<<=(const Bits<Other> &count) {
    *this = left<Width>(shiftAmount(count));
    return *this;
  }
  template <unsigned Other>
  constexpr Bits &operator>>=(const Bits<Other> &count) {
    *this = *this >> count;
    return *this;
  }
  // HW shifts preserve their declared result width, unlike FIRRTL dshl.
  template <unsigned Other>
  constexpr Bits shift_left(const Bits<Other> &count) const {
    return left<Width>(shiftAmount(count));
  }
  constexpr Bits<1> all() const { return (~as_uint()).any() ^ Bits<1>{1}; }
  constexpr Bits<1> any() const { return Bits<1>{static_cast<bool>(*this)}; }
  constexpr Bits<1> parity() const {
    std::uint64_t value = 0;
    for (auto part : value_)
      value ^= part;
    value ^= value >> 32;
    value ^= value >> 16;
    value ^= value >> 8;
    value ^= value >> 4;
    value ^= value >> 2;
    value ^= value >> 1;
    return Bits<1>{value & 1};
  }
};
template <unsigned Left, unsigned Right, bool Signed>
constexpr Bits<bits_detail::maximum(Left, Right), Signed>
mux(Bits<1> condition, const Bits<Left, Signed> &yes,
    const Bits<Right, Signed> &no) {
  using Result = Bits<bits_detail::maximum(Left, Right), Signed>;
  return condition ? Result{yes} : Result{no};
}
} // namespace intention
#endif
