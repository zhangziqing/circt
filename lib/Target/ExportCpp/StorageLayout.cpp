// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "StorageLayout.h"
#include "StorageAnalysis.h"
#include "llvm/ADT/STLExtras.h"

using namespace circt;
using namespace circt::ExportCpp;
namespace {
using Group = llvm::SmallVector<unsigned>;
// Static, deliberately coarse weights. Counts describe IR sites, not measured
// execution frequencies. Full scans and cycle copies use the same unit weight.
constexpr int loadCost = 8, storeCost = 8, extractCost = 2, rmwCost = 5, indexCost = 6;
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

LayoutPlan ExportCpp::planStorageLayout(const StorageAnalysis &analysis) {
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
  LayoutPlan plan;
  plan.groupOf.resize(analysis.entry.fields.size());
  plan.shifts.resize(analysis.entry.fields.size());
  for (auto group : llvm::enumerate(groups)) {
    unsigned width = 0;
    for (unsigned field : group.value()) {
      plan.groupOf[field] = group.index();
      plan.shifts[field] = width;
      width += analysis.entry.fields[field].width;
    }
    plan.groups.push_back({group.value(), width, cost(group.value(), analysis)});
  }
  return plan;
}
