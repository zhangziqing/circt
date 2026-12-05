; RUN: split-file %s %t
; RUN: firtool --emit-cpp --cpp-predicate %t/predicate.fir -o %t/predicate.hpp
; RUN: c++ -std=c++17 -Wall -Wextra -Werror -I%t %t/check.cpp -o %t/check
; RUN: %t/check

;--- predicate.fir
FIRRTL version 3.3.0
circuit WidePredicate :
  module WidePredicate :
    input entry : UInt<2>[206]
    input key : UInt<2>
    output result : UInt<1>
    connect result, eq(entry[205], key)

;--- check.cpp
#include "predicate.hpp"
#include <bitset>
#include <cassert>
struct Columns {
  using Mask = std::bitset<72>;
  auto read(std::size_t) const { return intention::Bits<412>{0}; }
  template<std::size_t Field> std::uint64_t field(std::size_t) const {
    static_assert(Field == 205); return 2;
  }
  template<std::size_t Field> Mask equal(std::uint64_t key) const {
    static_assert(Field == 205); return key == 2 ? ~Mask{} : Mask{};
  }
};
int main() {
  static_assert(predicate_WidePredicate::indexed(205));
  static_assert(!predicate_WidePredicate::indexed(64));
  auto predicate = predicate_WidePredicate{};
  Columns columns;
  assert(predicate.candidates(columns, 2).all());
  assert(predicate.candidates(columns, 1).none());
  assert(predicate(columns, 0, 2) == 1);
}
