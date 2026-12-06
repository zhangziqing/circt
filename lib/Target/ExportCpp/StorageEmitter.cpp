// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "StorageAnalysis.h"
#include "circt/Target/ExportCpp.h"
#include "llvm/ADT/StringExtras.h"
#include <numeric>

using namespace circt;
using namespace mlir;
namespace {
using Group = llvm::SmallVector<unsigned>;
// Static, deliberately coarse weights. Counts describe IR sites, not measured
// execution frequencies. Full scans and cycle copies use the same unit weight.
constexpr int loadCost = 8, storeCost = 8, extractCost = 2, rmwCost = 5, indexCost = 6;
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
void valuePaths(firrtl::FIRRTLBaseType type, std::string path, llvm::SmallVectorImpl<std::string> &paths) {
  if (auto bundle = dyn_cast<firrtl::BundleType>(type)) {
    for (auto field : llvm::reverse(bundle.getElements())) valuePaths(field.type, path + "." + member(field.name.getValue()), paths);
  } else if (auto vector = dyn_cast<firrtl::FVectorType>(type)) {
    for (unsigned i = 0; i < vector.getNumElements(); ++i) valuePaths(vector.getElementType(), path + "[" + std::to_string(i) + "]", paths);
  } else paths.push_back(std::move(path));
}
int64_t cost(const Group &group, const ExportCpp::StorageAnalysis &analysis) {
  std::set<unsigned> reads, writes;
  unsigned width = 0, accesses = 0;
  for (auto i : group) {
    width += analysis.entry.fields[i].width;
    const auto &access = analysis.accesses[i];
    reads.insert(access.reads.begin(), access.reads.end());
    writes.insert(access.writes.begin(), access.writes.end());
    accesses += access.computes.size();
  }
  unsigned words = (width + 63) / 64;
  int64_t result = (reads.size() * loadCost + writes.size() * storeCost) * words;
  for (unsigned i : group)
    if (analysis.accesses[i].indexed)
      result += analysis.accesses[i].writes.size() * (indexCost + (group.size() > 1 ? extractCost : 0));
  if (group.size() > 1) {
    result += accesses * extractCost;
    for (unsigned write : writes)
      if (llvm::any_of(group, [&](unsigned i) { return !analysis.accesses[i].writes.count(write); })) result += rmwCost * words;
  }
  // Copying current/next includes the physical scalar's allocated bytes.
  result += width <= 8 ? 1 : width <= 16 ? 2 : width <= 32 ? 4 : words * 8;
  return result;
}
} // namespace

LogicalResult ExportCpp::exportCppLayout(ModuleOp module, llvm::raw_ostream &os) {
  auto analyzed = analyzeStorage(module);
  if (failed(analyzed)) return failure();
  const auto &analysis = *analyzed;
  llvm::SmallVector<Group> groups;
  for (unsigned i = 0; i < analysis.entry.fields.size(); ++i) groups.push_back({i});
  for (;;) {
    int64_t gain = 0;
    unsigned selected = 0;
    for (unsigned i = 0; i + 1 < groups.size(); ++i) {
      Group merged = groups[i]; merged.append(groups[i + 1]);
      unsigned width = 0;
      bool eligible = true;
      for (unsigned f : merged) {
        const auto &field = analysis.entry.fields[f]; width += field.width;
        const auto &access = analysis.accesses[f];
        eligible &= field.width != 1 && !access.uncertain && (!access.reads.empty() || !access.writes.empty());
      }
      if (!eligible || width > 128) continue;
      auto improvement = cost(groups[i], analysis) + cost(groups[i + 1], analysis) - cost(merged, analysis);
      if (improvement > gain) { gain = improvement; selected = i; }
    }
    if (!gain) break;
    groups[selected].append(groups[selected + 1]); groups.erase(groups.begin() + selected + 1);
  }
  os << "#pragma once\n";
  exportCppRuntime(os);
  os << "#include <bitset>\n#include <utility>\n\nstruct layout_" << analysis.name << " {\n";
  os << "  using FieldWidths = std::integer_sequence<unsigned";
  for (auto &field : analysis.entry.fields) os << ", " << field.width;
  os << ">;\n  static constexpr unsigned field_count = " << analysis.entry.fields.size() << ";\n";
  auto array = [&](StringRef name, auto get) {
    os << "  inline static constexpr unsigned " << name << "[field_count]{";
    for (auto f : llvm::enumerate(analysis.entry.fields)) { if (f.index()) os << ", "; os << get(f.index()); }
    os << "};\n";
  };
  array("widths", [&](unsigned i) { return analysis.entry.fields[i].width; });
  array("offsets", [&](unsigned i) { return analysis.entry.fields[i].offset; });
  llvm::SmallVector<unsigned> groupOf(analysis.entry.fields.size()), shift(analysis.entry.fields.size());
  for (auto g : llvm::enumerate(groups)) {
    unsigned width = 0;
    os << "  // group " << g.index() << ":";
    for (unsigned f : g.value()) {
      groupOf[f] = g.index(); shift[f] = width; width += analysis.entry.fields[f].width;
      os << " " << analysis.entry.fields[f].path;
    }
    os << "; cost=" << cost(g.value(), analysis) << "\n";
  }
  array("groups", [&](unsigned i) { return groupOf[i]; });
  array("shifts", [&](unsigned i) { return shift[i]; });
  unsigned width = *firrtl::getBitWidth(analysis.entry.type), next = 0;
  os << "  static constexpr unsigned width = " << width << ";\n";
  auto entryType = valueType(analysis.entry.type, os, next);
  os << "  using Entry = " << entryType << ";\n";
  llvm::SmallVector<std::string> paths;
  valuePaths(analysis.entry.type, "value", paths);
  os << "  static Entry unpack(const intention::Bits<width> &bits) {\n    Entry value{};\n";
  for (auto f : llvm::enumerate(analysis.entry.fields))
    os << "    " << paths[f.index()] << " = bits.template slice<" << f.value().offset + f.value().width - 1
       << ", " << f.value().offset << ">()" << (isa<firrtl::SIntType>(f.value().type) ? ".as_sint()" : "") << ";\n";
  os << "    return value;\n  }\n  static intention::Bits<width> pack(const Entry &value) {\n    intention::Bits<width> bits;\n";
  for (auto f : llvm::enumerate(analysis.entry.fields))
    os << "    bits = bits | intention::Bits<width>{" << paths[f.index()] << ".as_uint()}.shift_left(intention::Bits<64>{" << f.value().offset << "});\n";
  os << "    return bits;\n  }\n";
  llvm::SmallVector<unsigned> groupWidths;
  for (auto &group : groups) {
    unsigned bits = 0;
    for (unsigned f : group) bits += analysis.entry.fields[f].width;
    groupWidths.push_back(bits);
  }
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
