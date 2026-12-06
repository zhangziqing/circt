// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Emitter.h"
#include "Entry.h"
#include "StorageAnalysis.h"
#include "StorageLayout.h"
#include "circt/Target/ExportCpp.h"
#include "llvm/ADT/StringExtras.h"
#include <numeric>

using namespace circt;
using namespace mlir;
namespace {
std::string member(StringRef name) {
  std::string result = "f_";
  for (unsigned char c : name)
    if (llvm::isAlnum(c) && c != 'Z') result += c;
    else result += "Z" + llvm::utohexstr(c);
  return result;
}
std::string valueType(firrtl::FIRRTLBaseType type, llvm::raw_ostream &os, unsigned &next) {
  if (auto bundle = dyn_cast<firrtl::BundleType>(type)) {
    llvm::SmallVector<std::pair<std::string, std::string>> members;
    for (auto field : bundle.getElements())
      members.push_back({valueType(field.type, os, next), member(field.name.getValue())});
    auto name = "Record" + std::to_string(next++);
    os << "  struct " << name << " {\n";
    for (auto &field : members) os << "    " << field.first << " " << field.second << "{};\n";
    os << "  };\n";
    return name;
  }
  if (auto vector = dyn_cast<firrtl::FVectorType>(type))
    return "std::array<" + valueType(vector.getElementType(), os, next) + ", " + std::to_string(vector.getNumElements()) + ">";
  return "intention::Bits<" + std::to_string(type.getBitWidthOrSentinel()) + (isa<firrtl::SIntType>(type) ? ", true>" : ">");
}
std::string valuePath(const ExportCpp::EntrySchema &entry,
                      const ExportCpp::EntryField &field) {
  std::string path = "value";
  auto type = entry.type;
  for (unsigned index : field.indices) {
    if (auto bundle = dyn_cast<firrtl::BundleType>(type)) {
      auto selected = bundle.getElement(index);
      path += "." + member(selected.name.getValue());
      type = selected.type;
    } else {
      path += "[" + std::to_string(index) + "]";
      type = cast<firrtl::FVectorType>(type).getElementType();
    }
  }
  return path;
}
} // namespace

LogicalResult ExportCpp::emitStorage(const EntrySchema &entry, StringRef name,
                                      const LayoutPlan &layout,
                                      llvm::raw_ostream &os) {
  const auto &groups = layout.groups;
  os << "#pragma once\n";
  exportCppRuntime(os);
  os << "#include <bitset>\n#include <utility>\n\nstruct layout_" << name << " {\n";
  os << "  using FieldWidths = std::integer_sequence<unsigned";
  for (auto &field : entry.fields) os << ", " << field.width;
  os << ">;\n  static constexpr unsigned field_count = " << entry.fields.size() << ";\n";
  auto array = [&](StringRef name, auto get) {
    os << "  inline static constexpr unsigned " << name << "[field_count]{";
    for (auto f : llvm::enumerate(entry.fields)) { if (f.index()) os << ", "; os << get(f.index()); }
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
  unsigned width = *firrtl::getBitWidth(entry.type), next = 0;
  os << "  static constexpr unsigned width = " << width << ";\n";
  auto entryType = valueType(entry.type, os, next);
  os << "  using Entry = " << entryType << ";\n";
  llvm::SmallVector<std::string> paths;
  for (const auto &field : entry.fields) paths.push_back(valuePath(entry, field));
  os << "  static Entry unpack(const intention::Bits<width> &bits) {\n    Entry value{};\n";
  for (auto f : llvm::enumerate(entry.fields))
    os << "    " << paths[f.index()] << " = bits.template slice<" << f.value().offset + f.value().width - 1
       << ", " << f.value().offset << ">()" << (isa<firrtl::SIntType>(f.value().type) ? ".as_sint()" : "") << ";\n";
  os << "    return value;\n  }\n  static intention::Bits<width> pack(const Entry &value) {\n    intention::Bits<width> bits;\n";
  for (auto f : llvm::enumerate(entry.fields))
    os << "    bits = bits | intention::Bits<width>{" << paths[f.index()] << ".as_uint()}.shift_left(intention::Bits<64>{" << f.value().offset << "});\n";
  os << "    return bits;\n  }\n";
  llvm::SmallVector<unsigned> groupWidths;
  for (const auto &group : groups) groupWidths.push_back(group.width);
  os << "  inline static constexpr unsigned group_widths[" << groups.size() << "]{";
  llvm::interleaveComma(groupWidths, os);
  os << "};\n  template<std::size_t Entries> struct State {\n";
  for (auto group : llvm::enumerate(groupWidths)) {
    auto bits = group.value();
    if (bits == 1) os << "    std::bitset<Entries>";
    else if (bits <= 64) os << "    std::array<std::uint" << (bits <= 8 ? 8 : bits <= 16 ? 16 : bits <= 32 ? 32 : 64) << "_t, Entries>";
    else os << "    std::array<intention::Bits<" << bits << ">, Entries>";
    os << " group_" << group.index() << "{};\n";
  }
  os << "    template<std::size_t Group> auto &group() {\n      static_assert(Group < " << groups.size() << ", \"invalid physical group\");\n";
  for (unsigned g = 0; g < groups.size(); ++g)
    os << "      " << (g ? "else " : "") << "if constexpr (Group == " << g << ") return group_" << g << ";\n";
  os << R"cpp(    }
    template<std::size_t Group> const auto &group() const { return const_cast<State *>(this)->template group<Group>(); }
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

LogicalResult ExportCpp::exportCppLayout(ModuleOp module, llvm::raw_ostream &os) {
  auto analysis = analyzeStorage(module);
  if (failed(analysis)) return failure();
  return emitStorage(analysis->entry, analysis->name,
                     planStorageLayout(*analysis), os);
}
