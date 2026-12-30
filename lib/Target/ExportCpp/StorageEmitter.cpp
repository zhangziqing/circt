//===- StorageEmitter.cpp - Storage C++ layout, predicate, and runtime ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CallbackEmitter.h"
#include "Emitter.h"
#include "Entry.h"
#include "IntentionAnalysis.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Target/ExportCpp.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"
#include <string>

using namespace circt;
using namespace circt::ExportCpp;
using namespace llvm;
using namespace mlir;

namespace {
class StorageColumnsHook final : public CallbackArg0Hook {
public:
  explicit StorageColumnsHook(const EntryLayout &entry) : entry(entry) {}

  bool needsCstddef() const override { return true; }

  void emitPrefix(raw_ostream &out, StringRef name,
                  StringRef returnType) const override {
    out << "struct columns_" << name << " {\n  template<class Columns>\n  "
        << returnType
        << " operator()([[maybe_unused]] const Columns &columns, "
           "[[maybe_unused]] std::size_t index";
  }

  void emitSuffix(raw_ostream &out) const override { out << "};\n"; }

  std::string emitArg0Value(unsigned width, bool useBits) const override {
    return useBits ? bitsType(width) + "{columns.read(index)}"
                   : "columns.read(index)";
  }

  void emitArg0Extract(unsigned lowBit, unsigned resultWidth, bool useBits,
                       raw_ostream &expr) const override {
    bool comma = false;
    for (auto slice : entry.slices(lowBit, resultWidth)) {
      if (comma)
        expr << " | ";
      comma = true;
      if (useBits)
        expr << bitsType(resultWidth) << "{"
             << bitsType(entry.fields[slice.field].width)
             << "{columns.template field<" << slice.field
             << ">(index)}.template slice<" << slice.offset + slice.width - 1
             << ", " << slice.offset << ">()}.shift_left(intention::Bits<64>{"
             << slice.resultOffset << "})";
      else
        expr << "(((columns.template field<" << slice.field << ">(index) >> "
             << slice.offset << ") & " << maskForWidth(slice.width) << ") << "
             << slice.resultOffset << ")";
    }
  }

private:
  const EntryLayout &entry;
};
} // namespace

LogicalResult ExportCpp::emitStorageColumnsFunction(ModuleOp module,
                                                    const EntryLayout &entry,
                                                    raw_ostream &os) {
  auto function = findSingleCppModule(module);
  if (failed(function))
    return failure();
  auto &body = function->getBody().front();
  auto argType = body.getNumArguments()
                     ? dyn_cast<IntegerType>(body.getArgument(0).getType())
                     : IntegerType();
  if (entry.fields.empty() || !argType || entry.width != argType.getWidth())
    return module.emitError("column emission requires a complete Entry layout");
  StorageColumnsHook hook(entry);
  return emitCallbackFunction(*function, os, &hook);
}

static std::string memberName(StringRef name) {
  std::string result = "f_";
  for (unsigned char c : name)
    if (llvm::isAlnum(c) && c != 'Z')
      result += c;
    else
      result += "Z" + llvm::utohexstr(c);
  return result;
}

static std::string emitValueType(firrtl::FIRRTLBaseType type, raw_ostream &os,
                                 unsigned &next) {
  if (auto bundle = dyn_cast<firrtl::BundleType>(type)) {
    SmallVector<std::pair<std::string, std::string>> members;
    for (auto field : bundle.getElements())
      members.push_back(
          {emitValueType(field.type, os, next),
           memberName(field.name.getValue())});
    auto name = "Record" + std::to_string(next++);
    os << "  struct " << name << " {\n";
    for (const auto &field : members)
      os << "    " << field.first << " " << field.second << "{};\n";
    os << "  };\n";
    return name;
  }
  if (auto vector = dyn_cast<firrtl::FVectorType>(type))
    return "std::array<" + emitValueType(vector.getElementType(), os, next) +
           ", " + std::to_string(vector.getNumElements()) + ">";
  return "intention::Bits<" + std::to_string(type.getBitWidthOrSentinel()) +
         (isa<firrtl::SIntType>(type) ? ", true>" : ">");
}

static std::string valuePath(const EntryLayout &entry,
                             const EntryField &field) {
  std::string path = "value";
  auto type = entry.type;
  for (unsigned index : field.indices) {
    if (auto bundle = dyn_cast<firrtl::BundleType>(type)) {
      auto selected = bundle.getElement(index);
      path += "." + memberName(selected.name.getValue());
      type = selected.type;
    } else {
      path += "[" + std::to_string(index) + "]";
      type = cast<firrtl::FVectorType>(type).getElementType();
    }
  }
  return path;
}

LogicalResult ExportCpp::emitStorageLayout(const EntryLayout &entry,
                                           StringRef name,
                                           const PhysicalLayout &layout,
                                           raw_ostream &os) {
  const auto &groups = layout.groups;
  os << "#pragma once\n";
  emitBitsRuntime(os);
  os << "#include <bitset>\n#include <utility>\n\nstruct layout_" << name
     << " {\n";
  os << "  using FieldWidths = std::integer_sequence<unsigned";
  for (const auto &field : entry.fields)
    os << ", " << field.width;
  os << ">;\n  static constexpr unsigned field_count = " << entry.fields.size()
     << ";\n";
  auto array = [&](StringRef fieldName, auto get) {
    os << "  inline static constexpr unsigned " << fieldName << "[field_count]{";
    for (auto f : llvm::enumerate(entry.fields)) {
      if (f.index())
        os << ", ";
      os << get(f.index());
    }
    os << "};\n";
  };
  array("widths", [&](unsigned i) { return entry.fields[i].width; });
  array("offsets", [&](unsigned i) { return entry.fields[i].offset; });
  for (auto group : llvm::enumerate(groups)) {
    os << "  // group " << group.index() << ":";
    for (unsigned field : group.value().fields)
      os << " " << entry.fields[field].path;
    os << "; cost=" << group.value().cost << "\n";
  }
  array("groups", [&](unsigned i) { return layout.groupOf[i]; });
  array("shifts", [&](unsigned i) { return layout.shifts[i]; });
  unsigned width = entry.width, next = 0;
  os << "  static constexpr unsigned width = " << width << ";\n";
  auto entryType = emitValueType(entry.type, os, next);
  os << "  using Entry = " << entryType << ";\n";
  SmallVector<std::string> paths;
  for (const auto &field : entry.fields)
    paths.push_back(valuePath(entry, field));
  os << "  static Entry unpack(const intention::Bits<width> &bits) {\n    "
        "Entry value{};\n";
  for (auto f : llvm::enumerate(entry.fields))
    os << "    " << paths[f.index()] << " = bits.template slice<"
       << f.value().offset + f.value().width - 1 << ", " << f.value().offset
       << ">()" << (isa<firrtl::SIntType>(f.value().type) ? ".as_sint()" : "")
       << ";\n";
  os << "    return value;\n  }\n  static intention::Bits<width> pack(const "
        "Entry &value) {\n    intention::Bits<width> bits;\n";
  for (auto f : llvm::enumerate(entry.fields))
    os << "    bits = bits | intention::Bits<width>{" << paths[f.index()]
       << ".as_uint()}.shift_left(intention::Bits<64>{" << f.value().offset
       << "});\n";
  os << "    return bits;\n  }\n";
  SmallVector<unsigned> groupWidths;
  for (const auto &group : groups)
    groupWidths.push_back(group.width);
  os << "  inline static constexpr unsigned group_widths[" << groups.size()
     << "]{";
  llvm::interleaveComma(groupWidths, os);
  os << "};\n  template<std::size_t Entries> struct State {\n";
  for (auto group : llvm::enumerate(groupWidths)) {
    auto bits = group.value();
    if (bits == 1)
      os << "    std::bitset<Entries>";
    else if (bits <= 64)
      os << "    std::array<std::uint"
         << (bits <= 8    ? 8
             : bits <= 16 ? 16
             : bits <= 32 ? 32
                          : 64)
         << "_t, Entries>";
    else
      os << "    std::array<intention::Bits<" << bits << ">, Entries>";
    os << " group_" << group.index() << "{};\n";
  }
  os << "    template<std::size_t Group, class Self>\n"
        "    static auto &getGroup(Self &self) {\n      static_assert(Group < "
     << groups.size() << ", \"invalid physical group\");\n";
  for (unsigned g = 0; g < groups.size(); ++g)
    os << "      " << (g ? "else " : "") << "if constexpr (Group == " << g
       << ") return self.group_" << g << ";\n";
  os << R"cpp(    }
    template<std::size_t Group> auto &group() { return getGroup<Group>(*this); }
    template<std::size_t Group> const auto &group() const { return getGroup<Group>(*this); }
    template<std::size_t Field> const auto &column() const {
      static_assert(Field < field_count, "invalid logical field");
      return group<groups[Field]>();
    }
    template<std::size_t Field> auto field(std::size_t index) const {
      static_assert(Field < field_count, "invalid logical field");
      using Result = std::conditional_t<(widths[Field] <= 64), std::uint64_t, intention::Bits<widths[Field]>>;
      if (index >= Entries) return Result{};
      auto bits = intention::Bits<group_widths[groups[Field]]>{group<groups[Field]>()[index]}
        .template slice<shifts[Field] + widths[Field] - 1, shifts[Field]>();
      if constexpr (widths[Field] <= 64) return bits.to_uint64();
      else return bits;
    }
    template<std::size_t Field, class Value> void set(std::size_t index, Value value) {
      static_assert(Field < field_count, "invalid logical field");
      if (index >= Entries) return;
      using GroupBits = intention::Bits<group_widths[groups[Field]]>;
      const auto selected = GroupBits{~intention::Bits<widths[Field]>{0}}.shift_left(intention::Bits<64>{shifts[Field]});
      const auto incoming = GroupBits{intention::Bits<widths[Field]>{value}}.shift_left(intention::Bits<64>{shifts[Field]});
      const auto bits = (GroupBits{group<groups[Field]>()[index]} & ~selected) | incoming;
      if constexpr (group_widths[groups[Field]] <= 64) group<groups[Field]>()[index] = bits.to_uint64();
      else group<groups[Field]>()[index] = bits;
    }
  };
)cpp";
  os << "};\n";
  return success();
}
