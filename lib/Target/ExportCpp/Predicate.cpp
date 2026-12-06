//===- Predicate.cpp - Bitmap predicate decomposition ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Emitter.h"
#include "Entry.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Target/ExportCpp.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include <optional>
#include <set>

using namespace circt;
using namespace mlir;
using namespace circt::ExportCpp;

namespace {
// Only complete, representable conjunctive factors may be discharged. In
// particular, an Entry bit inside a mixed OR is not a necessary condition.
class PredicateAnalysis {
public:
  PredicateAnalysis(Value entry, const EntrySchema &schema)
      : entry(entry), schema(schema) {
    for (const auto &field : schema.fields)
      if (field.width == 1)
        eligibleBits.insert(field.offset);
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
  bool representable(Value value) {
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
  void collect(Value value) {
    if (representable(value)) {
      factors.push_back(value);
      return;
    }
    auto *op = value.getDefiningOp();
    if (op && op->getName().getStringRef() == "comb.and")
      for (Value operand : op->getOperands())
        collect(operand);
  }
  std::string expression(Value value) {
    if (auto bit = entryBit(value); bit && eligibleBits.count(*bit)) {
      for (auto field : llvm::enumerate(schema.fields))
        if (field.value().offset == *bit)
          return "current.template column<" + std::to_string(field.index()) +
                 ">()";
      llvm_unreachable("eligible bit must identify a one-bit column");
    }
    auto *op = value.getDefiningOp();
    if (op && op->getName().getStringRef() == "hw.constant")
      return op->getAttrOfType<IntegerAttr>("value").getValue().isZero()
                 ? "Mask{}"
                 : "all";
    if (!dependsOnEntry(value)) {
      auto it = llvm::find(queries, value);
      unsigned index = std::distance(queries.begin(), it);
      if (it == queries.end())
        queries.push_back(value);
      return "query" + std::to_string(index);
    }
    llvm::SmallVector<std::string> operands;
    for (Value operand : op->getOperands())
      operands.push_back(expression(operand));
    auto name = op->getName().getStringRef();
    if (name == "comb.mux")
      return "((" + operands[0] + " & " + operands[1] + ") | (~" + operands[0] +
             " & " + operands[2] + "))";
    std::string result = "(";
    for (unsigned i = 0; i < operands.size(); ++i) {
      if (i)
        result += name == "comb.and"  ? " & "
                  : name == "comb.or" ? " | "
                                      : " ^ ";
      result += operands[i];
    }
    return result + ")";
  }
  llvm::SmallVector<Value> factors, queries;

private:
  Value entry;
  const EntrySchema &schema;
  std::set<unsigned> eligibleBits;
  llvm::DenseMap<Value, bool> dependencies;
};

LogicalResult emitScalar(ModuleOp original, Value result, StringRef suffix,
                         ArrayRef<Value> assumptions, llvm::raw_ostream &os,
                         const EntrySchema *entry = nullptr) {
  IRMapping mapping;
  OwningOpRef<ModuleOp> copy(cast<ModuleOp>(original->clone(mapping)));
  auto module = *copy->getOps<hw::HWModuleOp>().begin();
  auto &body = module.getBody().front();
  body.getTerminator()->setOperand(0, mapping.lookup(result));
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

LogicalResult ExportCpp::exportCppPredicate(ModuleOp module,
                                            llvm::raw_ostream &os,
                                            bool disableFilter) {
  auto entry = getCppEntry(module);
  if (failed(entry))
    return failure();
  if (entry->fields.empty())
    return module.emitError(
        "C++ predicate contract requires a typed Entry input");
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
  if (entry->width !=
      cast<IntegerType>(body.getArgument(0).getType()).getWidth())
    return hwModule.emitError(
        "predicate Entry type does not match its packed port");
  std::string generated = originalOS.str();
  llvm::raw_string_ostream generatedOS(generated);
  PredicateAnalysis analysis(body.getArgument(0), *entry);
  // Avoid reserved C++ identifiers when helper suffixes follow an underscore.
  if (!disableFilter && !hwModule.getName().endswith("_"))
    analysis.collect(result);
  auto symbol = hwModule.getName();
  if (!analysis.factors.empty()) {
    std::string filter = "all";
    for (Value factor : analysis.factors)
      filter += " & " + analysis.expression(factor);
    if (failed(emitScalar(module, result, "_residual", analysis.factors,
                          generatedOS, &*entry)))
      return failure();
    for (auto query : llvm::enumerate(analysis.queries))
      if (failed(emitScalar(module, query.value(),
                            "_query" + std::to_string(query.index()), {},
                            generatedOS)))
        return failure();
    generatedOS << "\nstruct candidates_" << symbol
                << " {\n  template<class Columns>\n  typename Columns::Mask "
                   "operator()([[maybe_unused]] const Columns &current";
    for (unsigned i = 1; i < body.getNumArguments(); ++i) {
      unsigned width =
          cast<IntegerType>(body.getArgument(i).getType()).getWidth();
      generatedOS << ", [[maybe_unused]] ";
      if (width <= 64)
        generatedOS << "std::uint64_t";
      else
        generatedOS << "intention::Bits<" << width << ">";
      generatedOS << " input" << i;
    }
    generatedOS << ") const {\n    using Mask = typename Columns::Mask;\n"
                   "    [[maybe_unused]] const auto all = ~Mask{};\n";
    for (unsigned i = 0; i < analysis.queries.size(); ++i) {
      generatedOS << "    const Mask query" << i << " = " << symbol << "_query"
                  << i << "(";
      if (entry->width <= 64)
        generatedOS << "0";
      else
        generatedOS << "intention::Bits<" << entry->width << ">{0}";
      for (unsigned j = 1; j < body.getNumArguments(); ++j)
        generatedOS << ", input" << j;
      generatedOS << ") != 0 ? all : Mask{};\n";
    }
    generatedOS << "    return " << filter << ";\n  }\n};\n";
    generatedOS
        << "\nstruct predicate_" << symbol << " : columns_" << symbol
        << "_residual {\n  template<class Columns, class... Inputs>\n"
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
