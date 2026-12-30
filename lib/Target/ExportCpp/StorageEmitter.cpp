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
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/APInt.h"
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

namespace {
// Only complete, representable conjunctive factors may be discharged. In
// particular, an Entry bit inside a mixed OR is not a necessary condition.
class PredicateEmitter : public PredicateAnalysis {
public:
  PredicateEmitter(Value entry, const EntryLayout &schema)
      : PredicateAnalysis(entry, schema), schema(schema) {}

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
    SmallVector<std::string> operands;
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

  SmallVector<Value> queries;

private:
  const EntryLayout &schema;
};

LogicalResult emitScalar(ModuleOp original, Value result, StringRef suffix,
                         ArrayRef<Value> assumptions, raw_ostream &os,
                         const EntryLayout *entry = nullptr) {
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
        builder.create<hw::ConstantOp>(module.getLoc(), APInt(1, 1));
    for (Value factor : assumptions)
      mapping.lookup(factor).replaceAllUsesWith(truth);
  }
  PassManager pm(module.getContext());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
  if (failed(pm.run(*copy)))
    return failure();
  if (failed(emitCallbackFunction(*copy, os)))
    return failure();
  return entry ? emitStorageColumnsFunction(*copy, *entry, os) : success();
}
} // namespace

LogicalResult ExportCpp::exportCppPredicate(ModuleOp module, raw_ostream &os,
                                            bool disableFilter) {
  auto entry = getCppEntry(module);
  if (failed(entry))
    return failure();
  if (entry->fields.empty())
    return module.emitError(
        "C++ predicate contract requires a typed Entry input");
  // Validate the complete function, including logic removed by factorization.
  std::string original;
  raw_string_ostream originalOS(original);
  if (failed(emitCallbackFunction(module, originalOS)))
    return failure();
  if (failed(emitStorageColumnsFunction(module, *entry, originalOS)))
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
  raw_string_ostream generatedOS(generated);
  PredicateEmitter analysis(body.getArgument(0), *entry);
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
      generatedOS << ", [[maybe_unused]] " << abiType(width) << " input" << i;
    }
    generatedOS << ") const {\n    using Mask = typename Columns::Mask;\n"
                   "    [[maybe_unused]] const auto all = ~Mask{};\n";
    for (unsigned i = 0; i < analysis.queries.size(); ++i) {
      generatedOS << "    const Mask query" << i << " = " << symbol << "_query"
                  << i << "(";
      if (entry->width <= nativeIntegerWidth)
        generatedOS << "0";
      else
        generatedOS << bitsType(entry->width) << "{0}";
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
