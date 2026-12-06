//===- Predicate.cpp - Predicate graph scheduling ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Target/ExportCpp.h"
#include "Emitter.h"
#include "Entry.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>

using namespace circt;
using namespace mlir;
using namespace circt::ExportCpp;

namespace {
// Only complete, representable conjunctive factors may be discharged. In
// particular, an Entry bit inside a mixed OR is not a necessary condition.
struct PredicatePlan {
  struct Node {
    StringRef operation;
    std::optional<unsigned> column, query;
    llvm::SmallVector<unsigned> inputs;
    unsigned cost = 0;
  };
  unsigned entryWidth;
  llvm::SmallVector<Value> factors, queries;
  llvm::SmallVector<Node> nodes;
  llvm::SmallVector<unsigned> roots;
};

class PredicateAnalysis {
public:
  PredicateAnalysis(Value entry, const EntrySchema &schema)
      : entry(entry), schema(schema) {
    result.entryWidth = cast<IntegerType>(entry.getType()).getWidth();
    for (const auto &field : schema.fields)
      if (field.width == 1) eligibleBits.insert(field.offset);
  }
  bool dependsOnEntry(Value value) {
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
  std::optional<unsigned> entryBit(Value value, unsigned bit = 0) {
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
  // Only complete layout leaves have an index. Slices, derived values and
  // comparisons between two Entry-dependent expressions retain scalar logic.
  std::optional<unsigned> entryColumn(Value value) {
    unsigned width = cast<IntegerType>(value.getType()).getWidth();
    if (width > 64) return std::nullopt; // Wide equality retains the Bits residual.
    for (auto column : llvm::enumerate(schema.fields)) {
      if (width == column.value().width) {
        bool matches = true;
        for (unsigned bit = 0; bit < width; ++bit)
          matches &= entryBit(value, bit) == column.value().offset + bit;
        if (matches)
          return column.index();
      }
    }
    return std::nullopt;
  }
  struct Equality {
    unsigned column;
    Value key;
  };
  std::optional<Equality> equality(Value value) {
    auto compare = value.getDefiningOp<comb::ICmpOp>();
    if (!compare || compare.getPredicate() != comb::ICmpPredicate::eq)
      return std::nullopt;
    for (unsigned i = 0; i < 2; ++i) {
      auto key = compare->getOperand(1 - i);
      if (!dependsOnEntry(key))
        if (auto column = entryColumn(compare->getOperand(i)))
          return Equality{*column, key};
    }
    return std::nullopt;
  }
  bool representable(Value value) {
    if (!value.getType().isInteger(1))
      return false;
    if (!dependsOnEntry(value))
      return true;
    if (auto bit = entryBit(value))
      return eligibleBits.count(*bit);
    if (equality(value))
      return true;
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
  void collect(Value value) {
    auto *op = value.getDefiningOp();
    if (op && op->getName().getStringRef() == "comb.and") {
      for (Value operand : op->getOperands())
        collect(operand);
      return;
    }
    if (representable(value))
      result.factors.push_back(value);
  }
  // Intern SSA values into a DAG. Query-only values are scalar nodes; Entry
  // bits, indexed equalities and Boolean operators produce masks. Shared nodes
  // execute only once; other Entry-dependent comparisons stay in residual IR.
  unsigned schedule(Value value) {
    if (auto found = scheduled.find(value); found != scheduled.end())
      return found->second;
    PredicatePlan::Node node;
    if (auto bit = entryBit(value); bit && eligibleBits.count(*bit)) {
      for (auto column : llvm::enumerate(schema.fields)) {
        if (column.value().offset == *bit) {
          node.column = column.index();
          node.cost = 1;
          break;
        }
      }
    } else if (!dependsOnEntry(value)) {
      node.query = result.queries.size();
      result.queries.push_back(value);
    } else if (auto equal = equality(value)) {
      node.column = equal->column;
      node.inputs.push_back(schedule(equal->key));
      node.cost = 2;
    } else {
      node.operation = value.getDefiningOp()->getName().getStringRef();
      for (Value operand : value.getDefiningOp()->getOperands()) {
        unsigned input = schedule(operand);
        node.inputs.push_back(input);
        node.cost = std::max(node.cost, result.nodes[input].cost);
      }
    }
    unsigned index = result.nodes.size();
    result.nodes.push_back(std::move(node));
    scheduled[value] = index;
    return index;
  }
  PredicatePlan plan() {
    auto &roots = result.roots;
    for (Value factor : result.factors)
      roots.push_back(schedule(factor));
    // Necessary conjuncts may commute: scalar gates, then bitmaps, then hash
    // lookups. Residual comparisons execute only on surviving candidates.
    std::stable_sort(roots.begin(), roots.end(), [&](unsigned a, unsigned b) {
      return result.nodes[a].cost < result.nodes[b].cost;
    });
    return std::move(result);
  }

private:
  Value entry;
  const EntrySchema &schema;
  std::set<unsigned> eligibleBits;
  llvm::DenseMap<Value, bool> dependencies;
  llvm::DenseMap<Value, unsigned> scheduled;
  PredicatePlan result;
};

class PredicateEmitter {
public:
  explicit PredicateEmitter(const PredicatePlan &plan) : plan(plan) {}
  uint64_t indexedFields() const {
    uint64_t fields = 0;
    for (const auto &node : plan.nodes)
      if (node.column && *node.column < 64 && !node.inputs.empty())
        fields |= uint64_t{1} << *node.column;
    return fields;
  }
  void emitIndexedFields(llvm::raw_ostream &os) const {
    std::set<unsigned> fields;
    for (const auto &node : plan.nodes)
      if (node.column && !node.inputs.empty()) fields.insert(*node.column);
    os << "  static constexpr bool indexed([[maybe_unused]] std::size_t field) { return false";
    for (unsigned field : fields) os << " || field == " << field;
    os << "; }\n";
  }
  std::string reference(unsigned index) {
    if (auto query = plan.nodes[index].query)
      return "(query" + std::to_string(*query) + " != 0 ? all : Mask{})";
    return "node" + std::to_string(index);
  }
  void emit(unsigned index, llvm::raw_ostream &os, StringRef symbol,
            unsigned numInputs) {
    if (!emitted.insert(index).second)
      return;
    const auto &node = plan.nodes[index];
    for (unsigned input : node.inputs)
      emit(input, os, symbol, numInputs);
    if (node.query) {
      os << "    const auto query" << *node.query << " = " << symbol << "_query"
         << *node.query << "(";
      auto width = plan.entryWidth;
      if (width <= 64) os << "0";
      else os << "intention::Bits<" << width << ">{0}";
      for (unsigned i = 1; i < numInputs; ++i)
        os << ", input" << i;
      os << ");\n";
      return;
    }
    os << "    const Mask node" << index << " = ";
    if (node.column) {
      if (node.inputs.empty())
        os << "current.template column<" << *node.column << ">();\n";
      else
        os << "current.template equal<" << *node.column << ">(query"
           << *plan.nodes[node.inputs.front()].query << ");\n";
      return;
    }
    auto name = node.operation;
    if (name == "comb.mux") {
      auto condition = reference(node.inputs[0]);
      os << "((" << condition << " & " << reference(node.inputs[1]) << ") | (~"
         << condition << " & " << reference(node.inputs[2]) << "));\n";
      return;
    }
    for (unsigned i = 0; i < node.inputs.size(); ++i) {
      if (i)
        os << (name == "comb.and" ? " & " : name == "comb.or" ? " | " : " ^ ");
      os << reference(node.inputs[i]);
    }
    os << ";\n";
  }

private:
  const PredicatePlan &plan;
  std::set<unsigned> emitted;
};

LogicalResult emitScalar(ModuleOp original, Value result, StringRef suffix,
                         ArrayRef<Value> assumptions, llvm::raw_ostream &os,
                         const EntrySchema *entry = nullptr) {
  IRMapping mapping;
  OwningOpRef<ModuleOp> copy(cast<ModuleOp>(original->clone(mapping)));
  auto module = *copy->getOps<hw::HWModuleOp>().begin();
  auto &body = module.getBody().front();
  body.getTerminator()->setOperand(0, mapping.lookup(result));
  // Query keys may be wider than the original one-bit predicate output.
  SmallVector<hw::ModulePort> ports(module.getModuleType().getPorts());
  for (auto &port : ports)
    if (port.dir == hw::ModulePort::Output)
      port.type = result.getType();
  module.setModuleType(hw::ModuleType::get(module.getContext(), ports));
  auto name = (module.getName() + suffix).str();
  module->setAttr(SymbolTable::getSymbolAttrName(),
                  StringAttr::get(module.getContext(), name));
  if (!assumptions.empty()) {
    OpBuilder builder(&body, body.begin());
    auto truth =
        builder.create<hw::ConstantOp>(module.getLoc(), llvm::APInt(1, 1));
    for (Value factor : assumptions)
      mapping.lookup(factor).replaceAllUsesWith(truth);
  }
  PassManager pm(module.getContext());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
  if (failed(pm.run(*copy)))
    return failure();
  if (failed(emitFunction(*copy, os)))
    return failure();
  return entry ? emitFunction(*copy, os, entry) : success();
}
} // namespace

LogicalResult
ExportCpp::exportCppPredicate(ModuleOp module, llvm::raw_ostream &os,
                              bool disableFilter) {
  auto entry = getCppEntry(module);
  if (failed(entry)) return failure();
  if (entry->fields.empty())
    return module.emitError("C++ predicate contract requires a typed Entry input");
  // Validate the complete function, including logic removed by factorization.
  std::string original;
  llvm::raw_string_ostream originalOS(original);
  if (failed(emitFunction(module, originalOS)))
    return failure();
  if (failed(emitFunction(module, originalOS, &*entry)))
    return failure();
  auto hwModule = *module.getOps<hw::HWModuleOp>().begin();
  auto &body = hwModule.getBody().front();
  if (body.getNumArguments() == 0)
    return hwModule.emitError("C++ predicate requires a typed Entry input");
  auto result = body.getTerminator()->getOperand(0);
  if (!result.getType().isInteger(1))
    return hwModule.emitError("predicate result must be one bit");
  if (entry->width != cast<IntegerType>(body.getArgument(0).getType()).getWidth())
    return hwModule.emitError(
        "predicate Entry type does not match its packed port");
  std::string generated = originalOS.str();
  llvm::raw_string_ostream generatedOS(generated);
  PredicateAnalysis analysis(body.getArgument(0), *entry);
  // Avoid reserved C++ identifiers when helper suffixes follow an underscore.
  if (!disableFilter && !hwModule.getName().endswith("_"))
    analysis.collect(result);
  auto symbol = hwModule.getName();
  auto plan = analysis.plan();
  if (!plan.factors.empty()) {
    PredicateEmitter emitter(plan);
    const auto &roots = plan.roots;
    if (failed(emitScalar(module, result, "_residual", plan.factors,
                          generatedOS, &*entry)))
      return failure();
    for (auto query : llvm::enumerate(plan.queries))
      if (failed(emitScalar(module, query.value(),
                            "_query" + std::to_string(query.index()), {},
                            generatedOS)))
        return failure();
    generatedOS << "\nstruct candidates_" << symbol
                << " {\n  template<class Columns>\n  typename Columns::Mask "
                   "operator()([[maybe_unused]] const Columns &current";
    for (unsigned i = 1; i < body.getNumArguments(); ++i) {
      unsigned width = cast<IntegerType>(body.getArgument(i).getType()).getWidth();
      generatedOS << ", [[maybe_unused]] ";
      if (width <= 64) generatedOS << "std::uint64_t";
      else generatedOS << "intention::Bits<" << width << ">";
      generatedOS << " input" << i;
    }
    generatedOS << ") const {\n    using Mask = typename Columns::Mask;\n"
                   "    const auto all = ~Mask{};\n    Mask matches = all;\n";
    for (unsigned root : roots) {
      emitter.emit(root, generatedOS, symbol, body.getNumArguments());
      generatedOS << "    matches &= " << emitter.reference(root)
                  << ";\n    if (matches.none()) return matches;\n";
    }
    generatedOS << "    return matches;\n  }\n};\n";
    generatedOS
        << "\nstruct predicate_" << symbol << " : columns_" << symbol
        << "_residual {\n  static constexpr std::uint64_t indexed_fields = "
        << emitter.indexedFields() << ";\n";
    emitter.emitIndexedFields(generatedOS);
    generatedOS << "  template<class Columns, class... Inputs>\n"
           "  typename Columns::Mask candidates(const Columns &current, "
           "Inputs... inputs) const {\n    return candidates_"
        << symbol << "{}(current, inputs...);\n  }\n};\n";
  } else {
    generatedOS << "\nusing predicate_" << symbol << " = columns_" << symbol
                << ";\n";
  }
  os << generatedOS.str();
  return success();
}
