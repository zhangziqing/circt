// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "StorageAnalysis.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "llvm/ADT/STLExtras.h"
#include <functional>
#include <optional>

using namespace circt;
using namespace mlir;
namespace {
using Range = std::pair<unsigned, unsigned>;
std::optional<Range> selection(Value value, Value root) {
  if (value == root) return Range{0, *firrtl::getBitWidth(cast<firrtl::FIRRTLBaseType>(root.getType()))};
  auto *op = value.getDefiningOp();
  if (!op) return std::nullopt;
  if (auto sub = dyn_cast<firrtl::SubfieldOp>(op)) {
    auto parent = selection(op->getOperand(0), root);
    if (!parent) return std::nullopt;
    auto bundle = cast<firrtl::BundleType>(op->getOperand(0).getType());
    unsigned offset = parent->first;
    for (unsigned i = bundle.getNumElements(); i-- > sub.getFieldIndex() + 1;)
      offset += *firrtl::getBitWidth(bundle.getElement(i).type);
    return Range{offset, *firrtl::getBitWidth(cast<firrtl::FIRRTLBaseType>(value.getType()))};
  }
  if (auto sub = dyn_cast<firrtl::SubindexOp>(op)) {
    auto parent = selection(op->getOperand(0), root);
    if (!parent) return std::nullopt;
    auto width = *firrtl::getBitWidth(cast<firrtl::FIRRTLBaseType>(value.getType()));
    return Range{parent->first + sub.getIndex() * width, width};
  }
  auto name = op->getName().getStringRef();
  if (name == "firrtl.node" || name == "firrtl.asUInt" || name == "firrtl.asSInt")
    return selection(op->getOperand(0), root);
  if (auto bits = dyn_cast<firrtl::BitsPrimOp>(op)) {
    auto parent = selection(op->getOperand(0), root);
    if (parent) return Range{parent->first + bits.getLo(), bits.getHi() - bits.getLo() + 1};
  }
  return std::nullopt;
}
Value aggregateRoot(Value value) {
  while (auto *op = value.getDefiningOp()) {
    if (!isa<firrtl::SubfieldOp, firrtl::SubindexOp>(op)) break;
    value = op->getOperand(0);
  }
  return value;
}
} // namespace

FailureOr<ExportCpp::StorageAnalysis> ExportCpp::analyzeStorage(ModuleOp module) {
  auto circuits = module.getOps<firrtl::CircuitOp>();
  if (!llvm::hasSingleElement(circuits)) {
    module.emitError("C++ layout requires one Storage context circuit"); return failure();
  }
  auto circuit = *circuits.begin();
  auto modules = circuit.getOps<firrtl::FModuleOp>();
  if (modules.empty() || (*modules.begin()).getNumPorts() == 0) {
    module.emitError("C++ layout requires a typed Entry input"); return failure();
  }
  StorageAnalysis analysis;
  auto first = *modules.begin();
  auto schema = EntrySchema::get(first.getBodyBlock()->getArgument(0).getType());
  analysis.name = first.getName().str();
  if (failed(schema)) {
    first.emitError("C++ layout requires nonempty passive fields with known widths"); return failure();
  }
  analysis.entry = std::move(*schema);
  analysis.accesses.resize(analysis.entry.fields.size());
  unsigned site = 0;
  for (auto function : modules) {
    if (!function.getNumPorts()) continue;
    auto entry = function.getBodyBlock()->getArgument(0);
    if (entry.getType() != analysis.entry.type) {
      function.emitError("Storage functions must share one Entry type"); return failure();
    }
    unsigned bulk = site++;
    function.walk([&](Operation *op) {
      unsigned current = site++;
      auto mark = [&](std::optional<Range> range, bool write, bool compute, unsigned at) {
        if (!range) return;
        for (auto field : llvm::enumerate(analysis.entry.fields))
          if (field.value().offset < range->first + range->second && range->first < field.value().offset + field.value().width) {
            auto &access = analysis.accesses[field.index()];
            (write ? access.writes : access.reads).insert(at);
            if (compute) access.computes.insert(current);
          }
      };
      if (auto connect = dyn_cast<firrtl::FConnectLike>(op)) {
        auto source = selection(connect.getSrc(), entry);
        // StorageWrite_ modules encode a field-write operation, whose identity
        // default only describes preserved fields. Actual update callbacks keep
        // their complete ordered writeback, including identity fields.
        if (function.getName().startswith("StorageWrite_") && source) return;
        mark(source, false, false, bulk);
        auto root = aggregateRoot(connect.getDest());
        if (!function.getName().startswith("StorageRead_") && root != entry && root.getType() == analysis.entry.type &&
            !(function.getName().startswith("StorageWrite_") && source))
          mark(selection(connect.getDest(), root), true, false, bulk);
        return;
      }
      auto name = op->getName().getStringRef();
      if (name == "firrtl.subaccess") {
        auto range = selection(op->getOperand(0), entry);
        for (auto field : llvm::enumerate(analysis.entry.fields))
          if (!range || (field.value().offset < range->first + range->second && range->first < field.value().offset + field.value().width)) analysis.accesses[field.index()].uncertain = true;
      }
      if (function.getName().startswith("StoragePredicate_") && name == "firrtl.eq") {
        // Estimate the maintenance of potential scalar equality indices. The
        // predicate exporter still decides which factors actually use them.
        std::function<bool(Value)> depends = [&](Value value) {
          if (value == entry) return true;
          if (auto *def = value.getDefiningOp()) {
            if (isa<firrtl::WireOp>(def)) return true;
            return llvm::any_of(def->getOperands(), depends);
          }
          return false;
        };
        for (unsigned i = 0; i < 2; ++i)
          if (auto range = selection(op->getOperand(i), entry); range && !depends(op->getOperand(1 - i)))
            for (auto field : llvm::enumerate(analysis.entry.fields))
              if (range->first == field.value().offset && range->second == field.value().width && field.value().width > 1 && field.value().width <= 64) analysis.accesses[field.index()].indexed = true;
      }
      if (isa<firrtl::SubfieldOp, firrtl::SubindexOp>(op) || name == "firrtl.node" ||
          name == "firrtl.asUInt" || name == "firrtl.asSInt") return;
      bool copy = name == "firrtl.cat";
      for (Value operand : op->getOperands()) mark(selection(operand, entry), false, !copy, copy ? bulk : current);
    });
  }
  return analysis;
}
