// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "IntentionAnalysis.h"
#include "IntentionIR.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "llvm/ADT/STLExtras.h"
#include <optional>

using namespace circt;
using namespace circt::ExportCpp;
using namespace mlir;
namespace {
using Range = std::pair<unsigned, unsigned>;
std::optional<Range> selection(Value value, Value root) {
  if (value == root)
    return Range{
        0, *firrtl::getBitWidth(cast<firrtl::FIRRTLBaseType>(root.getType()))};
  auto *op = value.getDefiningOp();
  if (!op)
    return std::nullopt;
  if (auto sub = dyn_cast<firrtl::SubfieldOp>(op)) {
    auto parent = selection(op->getOperand(0), root);
    if (!parent)
      return std::nullopt;
    auto bundle = cast<firrtl::BundleType>(op->getOperand(0).getType());
    unsigned offset = parent->first;
    for (unsigned i = bundle.getNumElements(); i-- > sub.getFieldIndex() + 1;)
      offset += *firrtl::getBitWidth(bundle.getElement(i).type);
    return Range{offset, *firrtl::getBitWidth(
                             cast<firrtl::FIRRTLBaseType>(value.getType()))};
  }
  if (auto sub = dyn_cast<firrtl::SubindexOp>(op)) {
    auto parent = selection(op->getOperand(0), root);
    if (!parent)
      return std::nullopt;
    auto width =
        *firrtl::getBitWidth(cast<firrtl::FIRRTLBaseType>(value.getType()));
    return Range{parent->first + sub.getIndex() * width, width};
  }
  auto name = op->getName().getStringRef();
  if (name == "firrtl.node" || name == "firrtl.asUInt" ||
      name == "firrtl.asSInt")
    return selection(op->getOperand(0), root);
  if (auto bits = dyn_cast<firrtl::BitsPrimOp>(op)) {
    auto parent = selection(op->getOperand(0), root);
    if (parent)
      return Range{parent->first + bits.getLo(),
                   bits.getHi() - bits.getLo() + 1};
  }
  return std::nullopt;
}
Value aggregateRoot(Value value) {
  while (auto *op = value.getDefiningOp()) {
    if (!isa<firrtl::SubfieldOp, firrtl::SubindexOp>(op))
      break;
    value = op->getOperand(0);
  }
  return value;
}
} // namespace

namespace {
void analyzeFunction(firrtl::FModuleOp function, IntentionAnalysis &analysis,
                     unsigned &site, bool writeback, bool fieldWrite,
                     unsigned inputOffset = 0) {
  auto entry = function.getBodyBlock()->getArgument(0);
  unsigned bulk = site++;
  function.walk([&](Operation *op) {
    unsigned current = site++;
    auto mark = [&](std::optional<Range> range, bool write, bool compute,
                    unsigned at) {
      if (!range)
        return;
      range->first += inputOffset;
      for (auto field : llvm::enumerate(analysis.entry.fields))
        if (field.value().offset < range->first + range->second &&
            range->first < field.value().offset + field.value().width) {
          auto &access = analysis.accesses[field.index()];
          (write ? access.writes : access.reads).insert(at);
          if (compute)
            access.computes.insert(current);
        }
    };
    if (auto connect = dyn_cast<firrtl::FConnectLike>(op)) {
      auto source = selection(connect.getSrc(), entry);
      // StorageWrite_ modules encode a field-write operation, whose identity
      // default only describes preserved fields. Actual update callbacks keep
      // their complete ordered writeback, including identity fields.
      if (fieldWrite && source)
        return;
      mark(source, false, false, bulk);
      auto root = aggregateRoot(connect.getDest());
      if (writeback && root != entry && root.getType() == analysis.entry.type &&
          !(fieldWrite && source))
        mark(selection(connect.getDest(), root), true, false, bulk);
      return;
    }
    auto name = op->getName().getStringRef();
    if (name == "firrtl.subaccess") {
      auto range = selection(op->getOperand(0), entry);
      if (!range)
        range = selection(entry, entry);
      range->first += inputOffset;
      for (auto field : llvm::enumerate(analysis.entry.fields))
        if ((field.value().offset < range->first + range->second &&
             range->first < field.value().offset + field.value().width))
          analysis.accesses[field.index()].uncertain = true;
    }
    if (isa<firrtl::SubfieldOp, firrtl::SubindexOp>(op) ||
        name == "firrtl.node" || name == "firrtl.asUInt" ||
        name == "firrtl.asSInt")
      return;
    bool copy = name == "firrtl.cat";
    for (Value operand : op->getOperands())
      mark(selection(operand, entry), false, !copy, copy ? bulk : current);
  });
}
} // namespace

FailureOr<ExportCpp::IntentionAnalysis>
ExportCpp::analyzeIntention(ModuleOp module) {
  auto circuits = module.getOps<firrtl::CircuitOp>();
  if (!llvm::hasSingleElement(circuits)) {
    module.emitError("C++ layout requires one Storage context circuit");
    return failure();
  }
  auto circuit = *circuits.begin();
  auto modules = circuit.getOps<firrtl::FModuleOp>();
  if (modules.empty() || (*modules.begin()).getNumPorts() == 0) {
    module.emitError("C++ layout requires a typed Entry input");
    return failure();
  }
  IntentionAnalysis analysis;
  auto first = *modules.begin();
  auto schema =
      EntryLayout::get(first.getBodyBlock()->getArgument(0).getType());
  analysis.name = first.getName().str();
  if (failed(schema)) {
    first.emitError(
        "C++ layout requires nonempty passive fields with known widths");
    return failure();
  }
  analysis.entry = std::move(*schema);
  analysis.accesses.resize(analysis.entry.fields.size());
  unsigned site = 0;
  for (auto function : modules) {
    if (!function.getNumPorts())
      continue;
    auto entry = function.getBodyBlock()->getArgument(0);
    if (entry.getType() != analysis.entry.type) {
      function.emitError("Storage functions must share one Entry type");
      return failure();
    }
    analyzeFunction(function, analysis, site,
                    !function.getName().startswith("StorageRead_"),
                    function.getName().startswith("StorageWrite_"));
  }
  return analysis;
}

// Static costs describe IR sites rather than measured execution frequencies.
int64_t ExportCpp::intentionCost(llvm::ArrayRef<unsigned> group,
                                 const IntentionAnalysis &analysis) {
  constexpr int loadCost = 8, storeCost = 8, extractCost = 2, rmwCost = 5;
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
  int64_t result =
      (reads.size() * loadCost + writes.size() * storeCost) * words;
  if (group.size() > 1) {
    result += accesses * extractCost;
    for (unsigned write : writes)
      if (llvm::any_of(group, [&](unsigned i) {
            return !analysis.accesses[i].writes.count(write);
          }))
        result += rmwCost * words;
  }
  // Copying current/next includes the physical scalar's allocated bytes.
  result += width <= 8 ? 1 : width <= 16 ? 2 : width <= 32 ? 4 : words * 8;
  return result;
}

PredicateAnalysis::PredicateAnalysis(Value entry, const EntryLayout &schema)
    : entry(entry) {
  for (const auto &field : schema.fields)
    if (field.width == 1)
      eligibleBits.insert(field.offset);
}
bool PredicateAnalysis::dependsOnEntry(Value value) {
  if (value == entry)
    return true;
  if (auto found = dependencies.find(value); found != dependencies.end())
    return found->second;
  bool depends = false;
  if (auto *op = value.getDefiningOp())
    for (Value operand : op->getOperands())
      depends |= dependsOnEntry(operand);
  dependencies[value] = depends;
  return depends;
}
std::optional<unsigned> PredicateAnalysis::entryBit(Value value, unsigned bit) {
  if (value == entry)
    return bit;
  auto *op = value.getDefiningOp();
  if (!op)
    return std::nullopt;
  if (op->getName().getStringRef() == "comb.extract")
    return entryBit(op->getOperand(0),
                    bit + op->getAttrOfType<IntegerAttr>("lowBit").getInt());
  if (op->getName().getStringRef() == "comb.concat") {
    for (Value operand : llvm::reverse(op->getOperands())) {
      unsigned width = cast<IntegerType>(operand.getType()).getWidth();
      if (bit < width)
        return entryBit(operand, bit);
      bit -= width;
    }
  }
  return std::nullopt;
}
bool PredicateAnalysis::representable(Value value) {
  if (!value.getType().isInteger(1))
    return false;
  if (!dependsOnEntry(value))
    return true;
  if (auto bit = entryBit(value))
    return eligibleBits.count(*bit);
  auto *op = value.getDefiningOp();
  if (!op)
    return false;
  auto name = op->getName().getStringRef();
  if (name != "comb.and" && name != "comb.or" && name != "comb.xor" &&
      name != "comb.mux")
    return false;
  return llvm::all_of(op->getOperands(),
                      [&](Value v) { return representable(v); });
}
void PredicateAnalysis::collect(Value value) {
  if (representable(value)) {
    factors.push_back(value);
    return;
  }
  auto *op = value.getDefiningOp();
  if (op && op->getName().getStringRef() == "comb.and")
    for (Value operand : op->getOperands())
      collect(operand);
}

FailureOr<IntentionAnalysis>
ExportCpp::analyzeIntention(const IntentionIR &storage) {
  IntentionAnalysis analysis;
  analysis.entry = storage.entry;
  analysis.name = "Storage_" + std::to_string(storage.id);
  analysis.accesses.resize(analysis.entry.fields.size());
  unsigned site = 0;
  auto mark = [&](StringRef path, bool write) {
    auto field = intentionMember(storage.entry, path);
    unsigned at = site++;
    for (auto slice : analysis.entry.slices(field.offset, field.width)) {
      auto &access = analysis.accesses[slice.field];
      (write ? access.writes : access.reads).insert(at);
    }
  };
  for (auto &op : storage.operations) {
    if (op.kind == "ReadOp" || op.kind == "ReadFieldOp")
      mark(op.path, false);
    if (op.kind == "WriteOp" || op.kind == "WriteFieldOp" ||
        op.kind == "CamWriteOp")
      mark(op.path, true);
    if (op.kind == "UpdateOp" || op.kind == "UpdateFieldOp")
      mark(op.path, true);
  }
  for (auto &reset : storage.resets)
    mark(reset.field.path, true);
  for (auto &function : storage.functions) {
    auto circuit = *(*function.ir).getOps<firrtl::CircuitOp>().begin();
    auto module = *circuit.getOps<firrtl::FModuleOp>().begin();
    std::set<unsigned> offsets;
    for (auto &op : storage.operations) {
      if (op.kind == "ReadOp" || op.kind == "ReadFieldOp" ||
          op.kind == "WriteOp" || op.kind == "WriteFieldOp" ||
          op.function != function.id)
        continue;
      auto field = intentionMember(
          storage.entry,
          op.kind == "UpdateFieldOp" || op.kind == "ForeachFieldOp" ? op.path
                                                                    : "");
      offsets.insert(field.offset);
    }
    if (offsets.empty()) {
      if (module.getPortType(0) != analysis.entry.type) {
        module.emitError("unused Storage function must accept the Entry type");
        return failure();
      }
      offsets.insert(0);
    }
    for (unsigned offset : offsets)
      analyzeFunction(module, analysis, site, false, false, offset);
  }
  return analysis;
}

PhysicalLayout
ExportCpp::planPhysicalLayout(const IntentionAnalysis &analysis) {
  using Group = llvm::SmallVector<unsigned>;
  llvm::SmallVector<Group> groups;
  for (unsigned i = 0; i < analysis.entry.fields.size(); ++i)
    groups.push_back({i});
  for (;;) {
    int64_t gain = 0;
    unsigned selected = 0;
    for (unsigned i = 0; i + 1 < groups.size(); ++i) {
      Group merged = groups[i];
      merged.append(groups[i + 1]);
      unsigned width = 0;
      bool eligible = true;
      for (unsigned f : merged) {
        const auto &field = analysis.entry.fields[f];
        width += field.width;
        const auto &access = analysis.accesses[f];
        eligible &= field.width != 1 && !access.uncertain &&
                    (!access.reads.empty() || !access.writes.empty());
      }
      if (!eligible || width > 128)
        continue;
      auto improvement = intentionCost(groups[i], analysis) +
                         intentionCost(groups[i + 1], analysis) -
                         intentionCost(merged, analysis);
      if (improvement > gain) {
        gain = improvement;
        selected = i;
      }
    }
    if (!gain)
      break;
    groups[selected].append(groups[selected + 1]);
    groups.erase(groups.begin() + selected + 1);
  }
  PhysicalLayout plan;
  plan.groupOf.resize(analysis.entry.fields.size());
  plan.shifts.resize(analysis.entry.fields.size());
  for (auto group : llvm::enumerate(groups)) {
    unsigned width = 0;
    for (unsigned field : group.value()) {
      plan.groupOf[field] = group.index();
      plan.shifts[field] = width;
      width += analysis.entry.fields[field].width;
    }
    plan.groups.push_back(
        {group.value(), width, intentionCost(group.value(), analysis)});
  }
  return plan;
}
