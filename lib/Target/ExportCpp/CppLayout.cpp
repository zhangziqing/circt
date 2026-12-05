// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "CppLayoutAnalysis.h"
#include "circt/Target/ExportCpp.h"
#include <numeric>

using namespace circt;
using namespace mlir;
namespace {
using Group = llvm::SmallVector<unsigned>;
// Static, deliberately coarse weights. Counts describe IR sites, not measured
// execution frequencies. Full scans and cycle copies use the same unit weight.
constexpr int loadCost = 8, storeCost = 8, extractCost = 2, rmwCost = 5;
int64_t cost(const Group &group, const ExportCpp::LayoutAnalysis &analysis) {
  std::set<unsigned> reads, writes;
  unsigned width = 0, accesses = 0;
  for (auto i : group) {
    const auto &field = analysis.fields[i]; width += field.width;
    reads.insert(field.reads.begin(), field.reads.end());
    writes.insert(field.writes.begin(), field.writes.end());
    accesses += field.computes.size();
  }
  unsigned words = (width + 63) / 64;
  int64_t result = (reads.size() * loadCost + writes.size() * storeCost) * words;
  if (group.size() > 1) {
    result += accesses * extractCost;
    for (unsigned write : writes)
      if (llvm::any_of(group, [&](unsigned i) { return !analysis.fields[i].writes.count(write); })) result += rmwCost * words;
  }
  // Copying current/next includes the physical scalar's allocated bytes.
  result += width <= 8 ? 1 : width <= 16 ? 2 : width <= 32 ? 4 : words * 8;
  return result;
}
} // namespace

LogicalResult ExportCpp::exportCppLayout(ModuleOp module, llvm::raw_ostream &os) {
  auto analyzed = analyzeCppLayout(module);
  if (failed(analyzed)) return failure();
  const auto &analysis = *analyzed;
  llvm::SmallVector<Group> groups;
  for (unsigned i = 0; i < analysis.fields.size(); ++i) groups.push_back({i});
  for (;;) {
    int64_t gain = 0;
    unsigned selected = 0;
    for (unsigned i = 0; i + 1 < groups.size(); ++i) {
      Group merged = groups[i]; merged.append(groups[i + 1]);
      unsigned width = 0;
      bool eligible = true;
      for (unsigned f : merged) {
        const auto &field = analysis.fields[f]; width += field.width;
        eligible &= field.width != 1 && (!field.reads.empty() || !field.writes.empty());
      }
      if (!eligible || width > 128) continue;
      auto improvement = cost(groups[i], analysis) + cost(groups[i + 1], analysis) - cost(merged, analysis);
      if (improvement > gain) { gain = improvement; selected = i; }
    }
    if (!gain) break;
    groups[selected].append(groups[selected + 1]); groups.erase(groups.begin() + selected + 1);
  }
  exportCppRuntime(os);
  os << "#include <bitset>\n#include <utility>\n\nstruct layout_" << analysis.name << " {\n";
  os << "  using FieldWidths = std::integer_sequence<unsigned";
  for (auto &field : analysis.fields) os << ", " << field.width;
  os << ">;\n  static constexpr unsigned field_count = " << analysis.fields.size() << ";\n";
  auto array = [&](StringRef name, auto get) {
    os << "  inline static constexpr unsigned " << name << "[field_count]{";
    for (auto f : llvm::enumerate(analysis.fields)) { if (f.index()) os << ", "; os << get(f.index()); }
    os << "};\n";
  };
  array("widths", [&](unsigned i) { return analysis.fields[i].width; });
  array("offsets", [&](unsigned i) { return analysis.fields[i].offset; });
  llvm::SmallVector<unsigned> groupOf(analysis.fields.size()), shift(analysis.fields.size());
  for (auto g : llvm::enumerate(groups)) {
    unsigned width = 0;
    os << "  // group " << g.index() << ":";
    for (unsigned f : g.value()) {
      groupOf[f] = g.index(); shift[f] = width; width += analysis.fields[f].width;
      os << " " << analysis.fields[f].path;
    }
    os << "; cost=" << cost(g.value(), analysis) << "\n";
  }
  array("groups", [&](unsigned i) { return groupOf[i]; });
  array("shifts", [&](unsigned i) { return shift[i]; });
  os << "};\n";
  return success();
}
