//===- CppPredicate.cpp - Bitmap predicate decomposition ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/HW/HWOps.h"
#include "circt/Target/ExportCpp.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Support/JSON.h"
#include <optional>
#include <set>

using namespace circt;
using namespace mlir;

namespace {
// Only complete, representable conjunctive factors may be discharged. In
// particular, an Entry bit inside a mixed OR is not a necessary condition.
class PredicateAnalysis {
public:
  PredicateAnalysis(Value entry, llvm::ArrayRef<unsigned> bits) : entry(entry) {
    eligibleBits.insert(bits.begin(), bits.end());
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
  std::string expression(Value value, llvm::ArrayRef<unsigned> columns = {}) {
    if (auto bit = entryBit(value); bit && eligibleBits.count(*bit)) {
      fields.insert(*bit);
      if (!columns.empty()) {
        unsigned offset = 0;
        for (auto column : llvm::enumerate(columns)) {
          if (offset == *bit)
            return "current.template column<" + std::to_string(column.index()) +
                   ">()";
          offset += column.value();
        }
        llvm_unreachable("eligible bit must identify a one-bit column");
      }
      return "plane" + std::to_string(*bit);
    }
    auto *op = value.getDefiningOp();
    if (op && op->getName().getStringRef() == "hw.constant")
      return op->getAttrOfType<IntegerAttr>("value").getValue().isZero()
                 ? (columns.empty() ? "std::uint64_t{0}" : "Mask{}")
                 : (columns.empty() ? "~std::uint64_t{0}" : "all");
    if (!dependsOnEntry(value)) {
      auto it = llvm::find(queries, value);
      unsigned index = std::distance(queries.begin(), it);
      if (it == queries.end())
        queries.push_back(value);
      return "query" + std::to_string(index);
    }
    llvm::SmallVector<std::string> operands;
    for (Value operand : op->getOperands())
      operands.push_back(expression(operand, columns));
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
  std::set<unsigned> fields;

private:
  Value entry;
  std::set<unsigned> eligibleBits;
  llvm::DenseMap<Value, bool> dependencies;
};

LogicalResult emitScalar(ModuleOp original, Value result, StringRef suffix,
                         ArrayRef<Value> assumptions, llvm::raw_ostream &os,
                         ArrayRef<unsigned> columnWidths = {}) {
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
  if (failed(ExportCpp::exportCpp(*copy, os)))
    return failure();
  return columnWidths.empty()
             ? success()
             : ExportCpp::exportCppColumns(*copy, os, columnWidths);
}
} // namespace

LogicalResult ExportCpp::exportCppPredicate(
    ModuleOp module, llvm::raw_ostream &os, llvm::raw_ostream &planOS,
    unsigned entryInput, llvm::ArrayRef<unsigned> fieldBits,
    llvm::ArrayRef<unsigned> columnWidths, llvm::StringRef layoutText,
    bool contract, bool disableFilter) {
  // Validate the complete original function before attempting an optimization.
  std::string original;
  llvm::raw_string_ostream originalOS(original);
  if (failed(exportCpp(module, originalOS)))
    return failure();
  auto hwModule = *module.getOps<hw::HWModuleOp>().begin();
  auto &body = hwModule.getBody().front();
  if (entryInput >= body.getNumArguments())
    return hwModule.emitError("predicate Entry input is out of range");
  auto entryWidth =
      cast<IntegerType>(body.getArgument(entryInput).getType()).getWidth();
  llvm::SmallVector<unsigned> layoutBits;
  if (!columnWidths.empty()) {
    if (entryInput != 0 || !fieldBits.empty())
      return hwModule.emitError(
          "column predicates require Entry port 0 and no bit list");
    unsigned offset = 0;
    for (unsigned width : columnWidths) {
      if (width == 1)
        layoutBits.push_back(offset);
      offset += width;
    }
    fieldBits = layoutBits;
  }
  if (!body.getTerminator()->getOperand(0).getType().isInteger(1))
    return hwModule.emitError("predicate result must be one bit");
  llvm::SmallSet<unsigned, 8> unique;
  for (unsigned bit : fieldBits)
    if (bit >= entryWidth || !unique.insert(bit).second)
      return hwModule.emitError(
          "predicate field bit is out of range or duplicated");

  llvm::json::Array widths;
  for (auto arg : body.getArguments())
    widths.push_back(cast<IntegerType>(arg.getType()).getWidth());
  llvm::json::Object plan{{"version", 1},
                          {"module", hwModule.getName().str()},
                          {"entry_input", entryInput},
                          {"input_widths", std::move(widths)},
                          {"fields", llvm::json::Array{}},
                          {"mode", "scan"}};
  if (!columnWidths.empty() && !layoutText.empty()) {
    auto layout = llvm::json::parse(layoutText);
    if (!layout) {
      hwModule.emitError("invalid column layout: ")
          << llvm::toString(layout.takeError());
      return failure();
    }
    plan["version"] = 2;
    plan["layout"] = std::move(*layout);
    plan["columns"] = "columns_" + hwModule.getName().str();
  }
  std::string generated = originalOS.str();
  llvm::raw_string_ostream generatedOS(generated);
  auto result = body.getTerminator()->getOperand(0);
  PredicateAnalysis analysis(body.getArgument(entryInput), fieldBits);
  // Appending the public helper suffixes to a trailing underscore would create
  // reserved C++ identifiers. Preserve the valid original function in that
  // case.
  if (!disableFilter && !hwModule.getName().endswith("_"))
    analysis.collect(result);
  if (!analysis.factors.empty()) {
    std::string filter = columnWidths.empty() ? "~std::uint64_t{0}" : "all";
    llvm::json::Array discharged;
    for (Value factor : analysis.factors) {
      filter += " & " + analysis.expression(factor, columnWidths);
      std::string source;
      llvm::raw_string_ostream sourceOS(source);
      factor.print(sourceOS);
      std::string location;
      llvm::raw_string_ostream locationOS(location);
      factor.getLoc().print(locationOS);
      discharged.push_back(llvm::json::Object{{"expression", sourceOS.str()},
                                              {"location", locationOS.str()}});
    }
    if (failed(emitScalar(module, result, "_residual", analysis.factors,
                          generatedOS, columnWidths)))
      return failure();
    for (auto indexed : llvm::enumerate(analysis.queries))
      if (failed(emitScalar(module, indexed.value(),
                            "_query" + std::to_string(indexed.index()), {},
                            generatedOS)))
        return failure();
    auto symbol = hwModule.getName().str();
    if (columnWidths.empty())
      generatedOS << "\nstatic inline std::uint64_t " << symbol << "_filter(";
    else
      generatedOS << "\nstruct candidates_" << symbol
                  << " {\n  template<class Columns>\n  typename Columns::Mask "
                     "operator()([[maybe_unused]] const Columns &current";
    bool comma = false;
    auto parameter = [&](const std::string &name) {
      if (comma)
        generatedOS << ", ";
      generatedOS << "[[maybe_unused]] std::uint64_t " << name;
      comma = true;
    };
    llvm::json::Array fields;
    for (unsigned bit : analysis.fields) {
      if (columnWidths.empty()) {
        parameter("plane" + std::to_string(bit));
        fields.push_back(bit);
      } else {
        unsigned offset = 0;
        for (auto column : llvm::enumerate(columnWidths)) {
          if (offset == bit)
            fields.push_back(column.index());
          offset += column.value();
        }
      }
    }
    if (columnWidths.empty()) {
      for (unsigned i = 0; i < analysis.queries.size(); ++i)
        parameter("query" + std::to_string(i));
      generatedOS << ") {\n";
    } else {
      for (unsigned i = 1; i < body.getNumArguments(); ++i)
        generatedOS << ", [[maybe_unused]] std::uint64_t input" << i;
      generatedOS << ") const {\n    using Mask = typename Columns::Mask;\n"
                     "    [[maybe_unused]] const auto all = ~Mask{};\n";
      for (unsigned i = 0; i < analysis.queries.size(); ++i) {
        generatedOS << "    const Mask query" << i << " = " << symbol
                    << "_query" << i << "(0";
        for (unsigned j = 1; j < body.getNumArguments(); ++j)
          generatedOS << ", input" << j;
        generatedOS << ") != 0 ? all : Mask{};\n";
      }
    }
    generatedOS << "  return " << filter << ";\n}\n";
    if (!columnWidths.empty())
      generatedOS << "};\n";
    plan["fields"] = std::move(fields);
    plan["mode"] = "bitmap";
    plan["filter"] =
        columnWidths.empty() ? symbol + "_filter" : "candidates_" + symbol;
    plan["residual"] = symbol + "_residual";
    plan["filter_expression"] = filter;
    plan["discharged"] = std::move(discharged);
    plan["query_count"] = static_cast<int64_t>(analysis.queries.size());
  }
  if (contract) {
    auto symbol = hwModule.getName();
    if (analysis.factors.empty()) {
      generatedOS << "\nusing predicate_" << symbol << " = columns_" << symbol
                  << ";\n";
    } else {
      generatedOS
          << "\nstruct predicate_" << symbol << " : columns_" << symbol
          << "_residual {\n  template<class Columns, class... Inputs>\n"
             "  typename Columns::Mask candidates(const Columns &current, "
             "Inputs... inputs) const {\n    return candidates_"
          << symbol << "{}(current, inputs...);\n  }\n};\n";
    }
  }
  os << generatedOS.str();
  planOS << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(plan)));
  return success();
}
