// SPDX-License-Identifier: MulanPSL-2.0
// Generic Storage execution over compiler-generated logical field metadata.
#ifndef INTENTION_STORAGE_HPP
#define INTENTION_STORAGE_HPP
#ifndef INTENTION_BITS_HPP
#include "circt/Target/CppRuntime/Bits.h"
#endif
#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace intention {
template <unsigned Width>
using StorageValue =
    std::conditional_t<(Width <= 64), std::uint64_t, Bits<Width, false>>;
constexpr std::uint64_t mask(unsigned width) {
  return width == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << width) - 1;
}
template <class, class Predicate, class State, class... Parameters>
struct StorageHasCandidates : std::false_type {};
template <class Predicate, class State, class... Parameters>
struct StorageHasCandidates<
    std::void_t<decltype(std::declval<Predicate>().candidates(
        std::declval<const State &>(), std::declval<Parameters>()...))>,
    Predicate, State, Parameters...> : std::true_type {};

template <std::size_t Entries, class Layout, unsigned... FieldWidths>
class StorageModelWithLayoutImpl {
  static constexpr unsigned Width = Layout::width;
  static_assert(Entries > 0 && sizeof...(FieldWidths) > 0,
                "invalid storage shape");
  static_assert(((FieldWidths > 0) && ...), "invalid field width");
  using Fields =
      std::index_sequence_for<std::integral_constant<unsigned, FieldWidths>...>;

public:
  using State = typename Layout::template State<Entries>;
  using Value = StorageValue<Width>;
  using Mask = std::bitset<Entries>;
  static constexpr std::size_t MaskWords = (Entries + 63) / 64;
  template <std::size_t Field>
  const auto &column() const {
    return state_.template column<Field>();
  }
  template <std::size_t Field>
  auto field(std::size_t index) const {
    return state_.template field<Field>(index);
  }
  template <std::size_t Word>
  static std::uint64_t maskWord(const Mask &value) {
    static_assert(Word < MaskWords, "invalid mask word");
    if constexpr (Entries <= 64)
      return value.to_ullong();
    else
      return ((value >> (Word * 64)) & Mask{~std::uint64_t{0}}).to_ullong();
  }

private:
  State state_{};
  template <unsigned Offset, unsigned FieldWidth>
  struct FieldView {
    const StorageModelWithLayoutImpl &current;
    static constexpr std::size_t firstField() {
      for (std::size_t i = 0; i < sizeof...(FieldWidths); ++i)
        if (Layout::offsets[i] == Offset)
          return i;
      return sizeof...(FieldWidths);
    }
    static_assert(firstField() < sizeof...(FieldWidths),
                  "read domain must start at a logical field boundary");
    template <std::size_t Field>
    static constexpr std::size_t storageField() {
      constexpr auto index = firstField() + Field;
      constexpr unsigned widths[]{FieldWidths...};
      static_assert(index < sizeof...(FieldWidths),
                    "invalid read-domain field");
      static_assert(Layout::offsets[index] + widths[index] <=
                        Offset + FieldWidth,
                    "field exceeds the declared read domain");
      return index;
    }
    auto read(std::size_t index) const {
      return current.template readField<Offset, FieldWidth>(index);
    }
    template <std::size_t Field>
    auto field(std::size_t index) const {
      return current.template field<storageField<Field>()>(index);
    }
    template <std::size_t Field>
    const auto &column() const {
      return current.template column<storageField<Field>()>();
    }
  };
  template <std::size_t... Field>
  Value gather(std::size_t index, std::index_sequence<Field...>) const {
    if constexpr (Width <= 64)
      return ((field<Field>(index) << Layout::offsets[Field]) | ...);
    else {
      Value result;
      ((result = result | Value{field<Field>(index)}.shift_left(
                              Bits<Width, false>{Layout::offsets[Field]})),
       ...);
      return result;
    }
  }
  template <unsigned Offset, unsigned FieldWidth, std::size_t Field>
  StorageValue<FieldWidth> gatherField(std::size_t index) const {
    constexpr unsigned widths[]{FieldWidths...};
    constexpr unsigned begin = Layout::offsets[Field];
    constexpr unsigned low = Offset > begin ? Offset : begin;
    constexpr unsigned end = begin + widths[Field];
    constexpr unsigned high =
        Offset + FieldWidth < end ? Offset + FieldWidth : end;
    if constexpr (low >= high)
      return {};
    else if constexpr (FieldWidth <= 64 && widths[Field] <= 64)
      return ((field<Field>(index) >> (low - begin)) & mask(high - low))
             << (low - Offset);
    else {
      const auto bits = Bits<widths[Field]>{field<Field>(index)}
                            .template slice<high - begin - 1, low - begin>();
      const auto value =
          Bits<FieldWidth>{bits}.shift_left(Bits<64>{low - Offset});
      if constexpr (FieldWidth <= 64)
        return value.to_uint64();
      else
        return value;
    }
  }
  template <unsigned Offset, unsigned FieldWidth, std::size_t... Field>
  StorageValue<FieldWidth> gatherField(std::size_t index,
                                       std::index_sequence<Field...>) const {
    return (gatherField<Offset, FieldWidth, Field>(index) | ...);
  }
  template <unsigned Offset, unsigned FieldWidth, std::size_t Field,
            class Input>
  void scatter(std::size_t index, Input value) {
    constexpr unsigned widths[]{FieldWidths...};
    constexpr unsigned begin = Layout::offsets[Field];
    constexpr unsigned end = begin + widths[Field];
    constexpr unsigned low = Offset > begin ? Offset : begin;
    constexpr unsigned high =
        Offset + FieldWidth < end ? Offset + FieldWidth : end;
    if constexpr (low < high && (FieldWidth > 64 || widths[Field] > 64)) {
      using FieldValue = Bits<widths[Field], false>;
      const auto selected = FieldValue{~Bits<high - low, false>{0}}.shift_left(
          Bits<Width, false>{low - begin});
      const auto bits = Bits<FieldWidth, false>{value}
                            .template slice<high - Offset - 1, low - Offset>();
      const FieldValue before{field<Field>(index)};
      const FieldValue after =
          (before & ~selected) |
          FieldValue{bits}.shift_left(Bits<Width, false>{low - begin});
      if constexpr (widths[Field] <= 64)
        state_.template set<Field>(index, after.to_uint64());
      else
        state_.template set<Field>(index, after);
    } else if constexpr (low < high) {
      constexpr auto selected = mask(high - low) << (low - begin);
      auto bits = (value >> (low - Offset)) & mask(high - low);
      const auto before = field<Field>(index);
      const auto after = (before & ~selected) | (bits << (low - begin));
      state_.template set<Field>(index, after);
    }
  }
  template <unsigned Offset, unsigned FieldWidth, class Input,
            std::size_t... Field>
  void scatter(std::size_t index, Input value, std::index_sequence<Field...>) {
    (scatter<Offset, FieldWidth, Field>(index, value), ...);
  }
  template <class Function, class... Parameters>
  auto invoke(Function function, std::size_t index,
              Parameters... parameters) const {
    return function(*this, index, parameters...);
  }
  template <std::size_t Word, class Consumer>
  bool visitWord(const Mask &candidates, Consumer &consume) const {
    auto remaining = maskWord<Word>(candidates);
    while (remaining != 0) {
      const auto bit = static_cast<unsigned>(__builtin_ctzll(remaining));
      remaining &= remaining - 1;
      if (consume(Word * 64 + bit))
        return true;
    }
    return false;
  }
  template <class Consumer, std::size_t... Word>
  bool visitWords(const Mask &candidates, Consumer &consume,
                  std::index_sequence<Word...>) const {
    return (visitWord<Word>(candidates, consume) || ...);
  }

public:
  Value read(std::uint64_t index) const { return gather(index, Fields{}); }
  template <unsigned Offset, unsigned FieldWidth>
  StorageValue<FieldWidth> readField(std::uint64_t index) const {
    static_assert(FieldWidth > 0 && Offset + FieldWidth <= Width,
                  "invalid field read range");
    if (index >= Entries)
      return {};
    return gatherField<Offset, FieldWidth>(index, Fields{});
  }
  template <class Function, class Consumer, class... Parameters>
  void foreachInto(Function function, Consumer consume,
                   Parameters... parameters) const {
    for (std::size_t i = 0; i < Entries; ++i)
      consume(i, invoke(function, i, parameters...));
  }
  template <class Consumer>
  bool visitCandidates(const Mask &candidates, Consumer consume) const {
    return visitWords(candidates, consume,
                      std::make_index_sequence<MaskWords>{});
  }
  template <class Predicate, class... Parameters>
  bool camAnyFiltered(const Mask &candidates, Predicate predicate,
                      Parameters... parameters) const {
    return visitCandidates(candidates, [&](std::size_t i) {
      return invoke(predicate, i, parameters...) != 0;
    });
  }
  template <class Predicate, class... Parameters>
  Mask camHitMaskFiltered(const Mask &candidates, Predicate predicate,
                          Parameters... parameters) const {
    Mask result{};
    visitCandidates(candidates, [&](std::size_t i) {
      result[i] = invoke(predicate, i, parameters...) != 0;
      return false;
    });
    return result;
  }
  template <class Predicate, class Consumer, class... Parameters>
  void camHitIdxIntoFiltered(const Mask &candidates, Predicate predicate,
                             Consumer consume, Parameters... parameters) const {
    std::size_t rank = 0;
    visitCandidates(candidates, [&](std::size_t i) {
      if (invoke(predicate, i, parameters...) != 0)
        consume(rank++, i);
      return false;
    });
    while (rank < Entries)
      consume(rank++, Entries);
  }
  template <std::size_t MaxHits, class Predicate, class Consumer,
            class... Parameters>
  bool camReadIntoFiltered(const Mask &candidates, Predicate predicate,
                           Consumer consume, Parameters... parameters) const {
    static_assert(MaxHits > 0 && MaxHits <= Entries, "invalid CAM hit bound");
    std::size_t rank = 0;
    bool overflow = false;
    visitCandidates(candidates, [&](std::size_t i) {
      if (invoke(predicate, i, parameters...) != 0) {
        if (rank == MaxHits)
          overflow = true;
        else
          consume(rank++, read(i), true);
      }
      return false;
    });
    while (rank < MaxHits)
      consume(rank++, Value{}, false);
    return overflow;
  }
  template <unsigned Offset, unsigned FieldWidth, class Input, class Predicate,
            class... Parameters>
  void camWriteFiltered(const StorageModelWithLayoutImpl &current,
                        const Mask &candidates, bool enabled, Input value,
                        Predicate predicate, Parameters... parameters) {
    if (!enabled)
      return;
    current.visitCandidates(candidates, [&](std::size_t i) {
      write<Offset, FieldWidth>(
          current.invoke(predicate, i, parameters...) != 0, i, value);
      return false;
    });
  }
  template <class Function, class... Parameters>
  void update(const StorageModelWithLayoutImpl &current, bool enabled,
              Function function, Parameters... parameters) {
    if (!enabled)
      return;
    for (std::size_t i = 0; i < Entries; ++i)
      write<0, Width>(true, i, current.invoke(function, i, parameters...));
  }
  template <unsigned ReadOffset, unsigned ReadWidth, unsigned WriteOffset,
            unsigned WriteWidth, class Function, class... Parameters>
  void updateField(const StorageModelWithLayoutImpl &current, bool enabled,
                   Function function, Parameters... parameters) {
    static_assert(ReadWidth > 0 && ReadOffset + ReadWidth <= Width,
                  "invalid update read range");
    if (!enabled)
      return;
    const FieldView<ReadOffset, ReadWidth> view{current};
    for (std::size_t i = 0; i < Entries; ++i)
      write<WriteOffset, WriteWidth>(true, i, function(view, i, parameters...));
  }
  template <class Predicate, class... Parameters>
  bool camAny(Predicate predicate, Parameters... parameters) const {
    if constexpr (StorageHasCandidates<void, Predicate,
                                       StorageModelWithLayoutImpl,
                                       Parameters...>::value)
      return camAnyFiltered(predicate.candidates(*this, parameters...),
                            predicate, parameters...);
    for (std::size_t i = 0; i < Entries; ++i)
      if (invoke(predicate, i, parameters...) != 0)
        return true;
    return false;
  }
  template <class Predicate, class... Parameters>
  Mask camHitMask(Predicate predicate, Parameters... parameters) const {
    if constexpr (StorageHasCandidates<void, Predicate,
                                       StorageModelWithLayoutImpl,
                                       Parameters...>::value)
      return camHitMaskFiltered(predicate.candidates(*this, parameters...),
                                predicate, parameters...);
    Mask result{};
    for (std::size_t i = 0; i < Entries; ++i)
      result[i] = invoke(predicate, i, parameters...) != 0;
    return result;
  }
  template <class Predicate, class Consumer, class... Parameters>
  void camHitIdxInto(Predicate predicate, Consumer consume,
                     Parameters... parameters) const {
    if constexpr (StorageHasCandidates<void, Predicate,
                                       StorageModelWithLayoutImpl,
                                       Parameters...>::value)
      return camHitIdxIntoFiltered(predicate.candidates(*this, parameters...),
                                   predicate, consume, parameters...);
    std::size_t rank = 0;
    for (std::size_t i = 0; i < Entries; ++i)
      if (invoke(predicate, i, parameters...) != 0)
        consume(rank++, i);
    while (rank < Entries)
      consume(rank++, Entries);
  }
  template <std::size_t MaxHits, class Predicate, class Consumer,
            class... Parameters>
  bool camReadInto(Predicate predicate, Consumer consume,
                   Parameters... parameters) const {
    if constexpr (StorageHasCandidates<void, Predicate,
                                       StorageModelWithLayoutImpl,
                                       Parameters...>::value)
      return camReadIntoFiltered<MaxHits>(
          predicate.candidates(*this, parameters...), predicate, consume,
          parameters...);
    static_assert(MaxHits > 0 && MaxHits <= Entries, "invalid CAM hit bound");
    bool overflow = false;
    std::size_t rank = 0;
    for (std::size_t i = 0; i < Entries; ++i) {
      if (invoke(predicate, i, parameters...) == 0)
        continue;
      if (rank == MaxHits) {
        overflow = true;
        continue;
      }
      consume(rank++, read(i), true);
    }
    while (rank < MaxHits)
      consume(rank++, Value{}, false);
    return overflow;
  }
  template <unsigned Offset, unsigned FieldWidth, class Input, class Predicate,
            class... Parameters>
  void camWrite(const StorageModelWithLayoutImpl &current, bool enabled,
                Input value, Predicate predicate, Parameters... parameters) {
    if (!enabled)
      return;
    if constexpr (StorageHasCandidates<void, Predicate,
                                       StorageModelWithLayoutImpl,
                                       Parameters...>::value)
      return camWriteFiltered<Offset, FieldWidth>(
          current, predicate.candidates(current, parameters...), true, value,
          predicate, parameters...);
    for (std::size_t i = 0; i < Entries; ++i)
      write<Offset, FieldWidth>(
          current.invoke(predicate, i, parameters...) != 0, i, value);
  }
  template <unsigned Offset, unsigned FieldWidth, class Input>
  void write(bool enabled, std::uint64_t index, Input value) {
    static_assert(FieldWidth > 0 && Offset + FieldWidth <= Width,
                  "invalid storage field");
    if (!enabled || index >= Entries)
      return;
    if constexpr (FieldWidth <= 64) {
      if constexpr (std::is_integral_v<Input>)
        scatter<Offset, FieldWidth>(static_cast<std::size_t>(index),
                                    static_cast<std::uint64_t>(value),
                                    Fields{});
      else
        scatter<Offset, FieldWidth>(static_cast<std::size_t>(index),
                                    Bits<FieldWidth, false>{value}.to_uint64(),
                                    Fields{});
    } else
      scatter<Offset, FieldWidth>(static_cast<std::size_t>(index), value,
                                  Fields{});
  }
};

template <std::size_t Entries, class Layout,
          class Widths = typename Layout::FieldWidths>
struct StorageLayoutModel;
template <std::size_t Entries, class Layout, unsigned... Widths>
struct StorageLayoutModel<Entries, Layout,
                          std::integer_sequence<unsigned, Widths...>> {
  using Type = StorageModelWithLayoutImpl<Entries, Layout, Widths...>;
};
template <std::size_t Entries, class Layout>
using StorageModelWithLayout =
    typename StorageLayoutModel<Entries, Layout>::Type;
} // namespace intention
#endif
