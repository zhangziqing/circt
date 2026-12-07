//===- CppEmitter.cpp - C++ function emission
//-------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Emitter.h"
#include "Entry.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/raw_ostream.h"
#include <string>

using namespace circt;
using namespace llvm;
using namespace mlir;

namespace {

constexpr unsigned nativeIntegerWidth = 64;

int64_t getIntegerWidth(Type type) {
  auto integerType = type.dyn_cast<IntegerType>();
  if (!integerType || !hw::isHWIntegerType(type))
    return -1;
  auto width = integerType.getWidth();
  if (width == 0)
    return -1;
  return static_cast<int64_t>(width);
}

std::string maskForWidth(unsigned width) {
  if (width == nativeIntegerWidth)
    return "~std::uint64_t{0}";
  return "((std::uint64_t{1} << " + std::to_string(width) +
         ") - std::uint64_t{1})";
}

std::string signBitForWidth(unsigned width) {
  return "(std::uint64_t{1} << " + std::to_string(width - 1) + ")";
}

std::string bitsType(unsigned width) {
  return "intention::Bits<" + std::to_string(width) + ">";
}

class FunctionEmitter {
public:
  FunctionEmitter(hw::HWModuleOp module, raw_ostream &os,
                  const ExportCpp::EntrySchema *entry, bool useBits)
      : module(module), os(os), entry(entry), useBits(useBits) {}

  LogicalResult run() {
    Block &body = module.getBody().front();
    if (module.getNumOutputPorts() != 1) {
      module.emitError("--emit-cpp requires exactly one output port");
      return failure();
    }
    if (body.getNumArguments() != module.getNumInputPorts()) {
      module.emitError("--emit-cpp requires scalar input ports");
      return failure();
    }

    auto *terminator = body.getTerminator();
    if (!terminator || !isa<hw::OutputOp>(terminator) ||
        terminator->getNumOperands() != 1) {
      module.emitError("--emit-cpp requires one scalar hw.output");
      return failure();
    }

    for (auto argument : llvm::enumerate(body.getArguments())) {
      if (getIntegerWidth(argument.value().getType()) < 0) {
        module.emitError("unsupported input type for --emit-cpp: ")
            << argument.value().getType();
        return failure();
      }
      valueNames[argument.value()] = "arg" + std::to_string(argument.index());
    }
    if (getIntegerWidth(terminator->getOperand(0).getType()) < 0) {
      terminator->emitError("unsupported output type for --emit-cpp: ")
          << terminator->getOperand(0).getType();
      return failure();
    }
    if (entry) {
      auto argument = body.getArgument(0);
      valueNames[argument] =
          useBits ? bitsType(getIntegerWidth(argument.getType())) +
                        "{columns.read(index)}"
                  : "columns.read(index)";
    }

    std::string functionBody;
    raw_string_ostream bodyOS(functionBody);
    for (Operation &op : body) {
      if (&op == terminator)
        continue;
      if (failed(emitOperation(&op, bodyOS)))
        return failure();
    }

    Value result = terminator->getOperand(0);
    auto resultName = valueNames.find(result);
    if (resultName == valueNames.end()) {
      terminator->emitError("hw.output references a value not emitted by "
                            "--emit-cpp");
      return failure();
    }

    auto outputWidth = static_cast<unsigned>(getIntegerWidth(result.getType()));
    emitSignature(body, outputWidth);
    emitArguments(body);
    os << bodyOS.str() << "  return " << resultName->second;
    if (!useBits)
      os << " & " << maskForWidth(outputWidth);
    else if (outputWidth <= nativeIntegerWidth)
      os << ".to_uint64()";
    os << ";\n}\n";
    if (entry)
      os << "};\n";
    return success();
  }

private:
  std::string abiType(unsigned width) const {
    return width <= nativeIntegerWidth ? "std::uint64_t" : bitsType(width);
  }

  void emitSignature(Block &body, unsigned outputWidth) {
    os << "#pragma once\n";
    if (useBits)
      ExportCpp::emitBitsRuntime(os);
    else
      os << "#include <cstdint>\n";
    if (entry)
      os << "#include <cstddef>\n";
    os << "\n";
    if (!entry)
      os << "static inline " << abiType(outputWidth) << " " << module.getName()
         << "(";
    else
      os << "struct columns_" << module.getName()
         << " {\n  template<class Columns>\n  " << abiType(outputWidth)
         << " operator()([[maybe_unused]] const Columns &columns, "
            "[[maybe_unused]] std::size_t index";
    for (auto argument : llvm::enumerate(body.getArguments())) {
      if (entry && argument.index() == 0)
        continue;
      if (argument.index())
        os << ", ";
      os << abiType(getIntegerWidth(argument.value().getType()));
      if (!argument.value().use_empty())
        os << " input" << argument.index();
    }
    os << (!entry ? ") {\n" : ") const {\n");
  }

  void emitArguments(Block &body) {
    for (auto argument : llvm::enumerate(body.getArguments())) {
      if ((entry && argument.index() == 0) || argument.value().use_empty())
        continue;
      auto width =
          static_cast<unsigned>(getIntegerWidth(argument.value().getType()));
      os << "  const " << valueType(width) << " arg" << argument.index();
      if (useBits)
        os << "{input" << argument.index() << "};\n";
      else
        os << " = input" << argument.index() << " & " << maskForWidth(width)
           << ";\n";
    }
  }

  LogicalResult emitOperation(Operation *op, raw_ostream &bodyOS) {
    if (op->getNumResults() != 1)
      return emitUnsupported(op);
    auto resultType = op->getResult(0).getType();
    auto resultWidth = getIntegerWidth(resultType);
    if (resultWidth < 0) {
      op->emitOpError("unsupported result type for --emit-cpp: ") << resultType;
      return failure();
    }

    for (Value operand : op->getOperands()) {
      if (getIntegerWidth(operand.getType()) < 0)
        return op->emitOpError("unsupported operand type for --emit-cpp: ")
               << operand.getType();
      if (!valueNames.count(operand))
        return op->emitOpError("uses a value not emitted by --emit-cpp");
    }

    std::string expressionText;
    raw_string_ostream expression(expressionText);
    auto emitted =
        llvm::TypeSwitch<Operation *, LogicalResult>(op)
            .Case<hw::ConstantOp>([&](auto constant) {
              emitConstantExpression(constant, expression);
              return success();
            })
            .Case<comb::AddOp>([&](auto op) {
              return emitFoldExpression(op, expression, "+");
            })
            .Case<comb::MulOp>([&](auto op) {
              return emitFoldExpression(op, expression, "*");
            })
            .Case<comb::AndOp>([&](auto op) {
              return emitFoldExpression(op, expression, "&");
            })
            .Case<comb::OrOp>([&](auto op) {
              return emitFoldExpression(op, expression, "|");
            })
            .Case<comb::XorOp>([&](auto op) {
              return emitFoldExpression(op, expression, "^");
            })
            .Case<comb::SubOp>([&](auto op) {
              return emitBinaryExpression(op, expression, "-");
            })
            .Case<comb::ShlOp, comb::ShrUOp, comb::ShrSOp>([&](auto op) {
              return emitShiftExpression(op, expression, resultWidth);
            })
            .Case<comb::ICmpOp>(
                [&](auto op) { return emitCompareExpression(op, expression); })
            .Case<comb::ExtractOp>([&](auto op) {
              return emitExtractExpression(op, expression, resultWidth);
            })
            .Case<comb::ConcatOp>(
                [&](auto op) { return emitConcatExpression(op, expression); })
            .Case<comb::ReplicateOp>([&](auto op) {
              return emitReplicateExpression(op, expression, resultWidth);
            })
            .Case<comb::ParityOp>(
                [&](auto op) { return emitParityExpression(op, expression); })
            .Case<comb::MuxOp>(
                [&](auto op) { return emitMuxExpression(op, expression); })
            .Default([&](Operation *op) { return emitUnsupported(op); });
    if (failed(emitted))
      return failure();

    expression.flush();
    std::string valueName = "v" + std::to_string(nextValue++);
    bodyOS << "  const " << valueType(resultWidth) << " " << valueName;
    if (useBits)
      bodyOS << "{" << expressionText << "};\n";
    else
      bodyOS << " = (" << expressionText << ") & " << maskForWidth(resultWidth)
             << ";\n";
    valueNames[op->getResult(0)] = std::move(valueName);
    return success();
  }

  LogicalResult emitReference(Operation *user, Value value, raw_ostream &expr) {
    auto it = valueNames.find(value);
    if (it == valueNames.end()) {
      user->emitOpError("uses a value not emitted by --emit-cpp");
      return failure();
    }
    expr << it->second;
    return success();
  }

  std::string valueType(unsigned width) const {
    return useBits ? bitsType(width) : "std::uint64_t";
  }

  void emitConstantExpression(hw::ConstantOp op, raw_ostream &expr) {
    auto value = op.getValue();
    if (!useBits) {
      expr << "std::uint64_t{0x" << llvm::utohexstr(value.getZExtValue())
           << "ULL}";
      return;
    }
    expr << bitsType(value.getBitWidth())
         << "::from_words(std::array<std::uint64_t, " << value.getNumWords()
         << ">{{";
    for (unsigned i = 0; i < value.getNumWords(); ++i) {
      if (i)
        expr << ", ";
      expr << "UINT64_C(0x" << llvm::utohexstr(value.getRawData()[i]) << ")";
    }
    expr << "}})";
  }

  LogicalResult emitFoldExpression(Operation *op, raw_ostream &expr,
                                   StringRef token) {
    if (op->getNumOperands() == 0)
      return emitUnsupported(op);
    expr << "(";
    for (auto indexed : llvm::enumerate(op->getOperands())) {
      if (indexed.index())
        expr << " " << token << " ";
      if (failed(emitReference(op, indexed.value(), expr)))
        return failure();
    }
    expr << ")";
    return success();
  }

  LogicalResult emitBinaryExpression(Operation *op, raw_ostream &expr,
                                     StringRef token) {
    if (op->getNumOperands() != 2)
      return emitUnsupported(op);
    expr << "(";
    if (failed(emitReference(op, op->getOperand(0), expr)))
      return failure();
    expr << " " << token << " ";
    if (failed(emitReference(op, op->getOperand(1), expr)))
      return failure();
    expr << ")";
    return success();
  }

  LogicalResult emitShiftExpression(Operation *op, raw_ostream &expr,
                                    unsigned width) {
    if (op->getNumOperands() != 2)
      return emitUnsupported(op);
    std::string lhs, amount;
    raw_string_ostream lhsOS(lhs), amountOS(amount);
    if (failed(emitReference(op, op->getOperand(0), lhsOS)) ||
        failed(emitReference(op, op->getOperand(1), amountOS)))
      return failure();
    lhsOS.flush();
    amountOS.flush();
    bool isLeft = isa<comb::ShlOp>(op);
    bool isArithmetic = isa<comb::ShrSOp>(op);
    if (useBits) {
      if (isLeft)
        expr << "(" << lhs << ").shift_left(" << amount << ")";
      else
        expr << "((" << lhs << ")" << (isArithmetic ? ".as_sint()" : "")
             << " >> " << amount << ").as_uint()";
      return success();
    }
    expr << "(" << amount << " >= " << width << " ? ";
    if (isArithmetic)
      expr << "((" << lhs << " & " << signBitForWidth(width) << ") != 0 ? "
           << maskForWidth(width) << " : std::uint64_t{0})";
    else
      expr << "std::uint64_t{0}";
    expr << " : ";
    if (isArithmetic) {
      expr << "((" << lhs << " >> " << amount << ") | ((" << lhs << " & "
           << signBitForWidth(width) << ") != 0 ? (" << maskForWidth(width)
           << " ^ (" << maskForWidth(width) << " >> " << amount
           << ")) : std::uint64_t{0}))";
    } else {
      expr << "(" << lhs << (isLeft ? " << " : " >> ") << amount << ")";
    }
    expr << ")";
    return success();
  }

  LogicalResult emitCompareExpression(comb::ICmpOp op, raw_ostream &expr) {
    std::string lhs, rhs;
    raw_string_ostream lhsOS(lhs), rhsOS(rhs);
    if (failed(emitReference(op, op->getOperand(0), lhsOS)) ||
        failed(emitReference(op, op->getOperand(1), rhsOS)))
      return failure();
    lhsOS.flush();
    rhsOS.flush();

    auto width = getIntegerWidth(op->getOperand(0).getType());
    if (width < 0) {
      op->emitOpError("unsupported comparison operand type for --emit-cpp: ")
          << op->getOperand(0).getType();
      return failure();
    }
    StringRef token;
    switch (op.getPredicate()) {
    case comb::ICmpPredicate::eq:
      token = "==";
      break;
    case comb::ICmpPredicate::ne:
      token = "!=";
      break;
    case comb::ICmpPredicate::ult:
    case comb::ICmpPredicate::slt:
      token = "<";
      break;
    case comb::ICmpPredicate::ule:
    case comb::ICmpPredicate::sle:
      token = "<=";
      break;
    case comb::ICmpPredicate::ugt:
    case comb::ICmpPredicate::sgt:
      token = ">";
      break;
    case comb::ICmpPredicate::uge:
    case comb::ICmpPredicate::sge:
      token = ">=";
      break;
    default:
      return emitUnsupported(op);
    }
    bool isSigned = comb::ICmpOp::isPredicateSigned(op.getPredicate());
    auto operand = [&](StringRef value) {
      expr << "(" << value;
      if (isSigned && !useBits)
        expr << " ^ " << signBitForWidth(width);
      expr << ")";
      if (isSigned && useBits)
        expr << ".as_sint()";
    };
    expr << "(";
    operand(lhs);
    expr << " " << token << " ";
    operand(rhs);
    expr << ")";
    return success();
  }

  LogicalResult emitExtractExpression(comb::ExtractOp op, raw_ostream &expr,
                                      unsigned resultWidth) {
    unsigned lowBit = op.getLowBit();
    int64_t inputWidth = getIntegerWidth(op.getInput().getType());
    if (inputWidth < 0 || lowBit + resultWidth > inputWidth) {
      op->emitOpError("unsupported extract range for --emit-cpp");
      return failure();
    }
    if (entry && op->getOperand(0) == module.getBody().front().getArgument(0)) {
      bool comma = false;
      for (auto slice : entry->slices(lowBit, resultWidth)) {
        if (comma)
          expr << " | ";
        comma = true;
        if (useBits)
          expr << bitsType(resultWidth) << "{"
               << bitsType(entry->fields[slice.field].width)
               << "{columns.template field<" << slice.field
               << ">(index)}.template slice<" << slice.offset + slice.width - 1
               << ", " << slice.offset << ">()}.shift_left(intention::Bits<64>{"
               << slice.resultOffset << "})";
        else
          expr << "(((columns.template field<" << slice.field << ">(index) >> "
               << slice.offset << ") & " << maskForWidth(slice.width) << ") << "
               << slice.resultOffset << ")";
      }
      return success();
    }
    if (useBits)
      expr << "(";
    if (failed(emitReference(op, op.getInput(), expr)))
      return failure();
    if (useBits)
      expr << ").template slice<" << lowBit + resultWidth - 1 << ", " << lowBit
           << ">()";
    else
      expr << " >> " << lowBit;
    return success();
  }

  LogicalResult emitConcatExpression(Operation *op, raw_ostream &expr) {
    if (op->getNumOperands() < 2)
      return emitUnsupported(op);
    unsigned totalWidth = 0;
    for (Value operand : op->getOperands()) {
      auto width = getIntegerWidth(operand.getType());
      if (width < 0) {
        op->emitOpError("unsupported concat operand type for --emit-cpp: ")
            << operand.getType();
        return failure();
      }
      totalWidth += width;
    }
    if (totalWidth != getIntegerWidth(op->getResult(0).getType())) {
      op->emitOpError("concat width does not match operand widths");
      return failure();
    }
    if (useBits) {
      expr << "(";
      if (failed(emitReference(op, op->getOperand(0), expr)))
        return failure();
      expr << ")";
      for (Value operand : op->getOperands().drop_front()) {
        expr << ".concat(";
        if (failed(emitReference(op, operand, expr)))
          return failure();
        expr << ")";
      }
      return success();
    }
    unsigned offset = 0;
    for (Value operand : llvm::reverse(op->getOperands())) {
      auto width = getIntegerWidth(operand.getType());
      if (offset)
        expr << " | ";
      expr << "(";
      if (failed(emitReference(op, operand, expr)))
        return failure();
      expr << " & " << maskForWidth(width) << ")";
      if (offset)
        expr << " << " << offset;
      offset += width;
    }
    return success();
  }

  LogicalResult emitMuxExpression(Operation *op, raw_ostream &expr) {
    if (op->getNumOperands() != 3)
      return emitUnsupported(op);
    expr << "(";
    if (failed(emitReference(op, op->getOperand(0), expr)))
      return failure();
    expr << " ? ";
    if (failed(emitReference(op, op->getOperand(1), expr)))
      return failure();
    expr << " : ";
    if (failed(emitReference(op, op->getOperand(2), expr)))
      return failure();
    expr << ")";
    return success();
  }

  LogicalResult emitReplicateExpression(comb::ReplicateOp op, raw_ostream &expr,
                                        unsigned resultWidth) {
    auto inputWidth = getIntegerWidth(op.getInput().getType());
    if (inputWidth < 0 || resultWidth % inputWidth != 0)
      return emitUnsupported(op);
    if (useBits) {
      if (inputWidth == 1)
        expr << bitsType(resultWidth) << "{0} - " << bitsType(resultWidth)
             << "{";
      else
        expr << "(";
      if (failed(emitReference(op, op.getInput(), expr)))
        return failure();
      expr << (inputWidth == 1 ? "}" : ")");
      if (inputWidth != 1)
        for (unsigned offset = inputWidth; offset < resultWidth;
             offset += inputWidth) {
          expr << ".concat(";
          if (failed(emitReference(op, op.getInput(), expr)))
            return failure();
          expr << ")";
        }
      return success();
    }
    expr << "(" << maskForWidth(resultWidth) << " / "
         << maskForWidth(inputWidth) << " * ";
    if (failed(emitReference(op, op.getInput(), expr)))
      return failure();
    expr << ")";
    return success();
  }

  LogicalResult emitParityExpression(comb::ParityOp op, raw_ostream &expr) {
    if (useBits) {
      expr << "(";
      if (failed(emitReference(op, op.getInput(), expr)))
        return failure();
      expr << ").parity()";
      return success();
    }
    expr << "[](std::uint64_t bits) {\n";
    for (unsigned shift : {32, 16, 8, 4, 2, 1})
      expr << "    bits ^= bits >> " << shift << ";\n";
    expr << "    return bits & 1;\n  }(";
    if (failed(emitReference(op, op.getInput(), expr)))
      return failure();
    expr << ")";
    return success();
  }

  LogicalResult emitUnsupported(Operation *op) {
    auto diag =
        op->emitOpError("unsupported by --emit-cpp; operand types are ");
    llvm::interleaveComma(op->getOperandTypes(), diag,
                          [&](Type type) { diag << type; });
    diag << "; result types are ";
    llvm::interleaveComma(op->getResultTypes(), diag,
                          [&](Type type) { diag << type; });
    return failure();
  }

  hw::HWModuleOp module;
  raw_ostream &os;
  const ExportCpp::EntrySchema *entry;
  bool useBits;
  llvm::DenseMap<Value, std::string> valueNames;
  unsigned nextValue = 0;
};

bool requiresBits(hw::HWModuleOp module) {
  bool wide = false;
  for (auto argument : module.getBody().front().getArguments())
    if (auto integer = dyn_cast<IntegerType>(argument.getType()))
      wide |= integer.getWidth() > 64;
  module.walk([&](Operation *op) {
    for (Type type : op->getOperandTypes())
      if (auto integer = dyn_cast<IntegerType>(type))
        wide |= integer.getWidth() > 64;
    for (Type type : op->getResultTypes())
      if (auto integer = dyn_cast<IntegerType>(type))
        wide |= integer.getWidth() > 64;
  });
  return wide;
}

} // namespace

LogicalResult ExportCpp::emitFunction(hw::HWModuleOp module,
                                      llvm::raw_ostream &os,
                                      const ExportCpp::EntrySchema *entry) {
  return FunctionEmitter(module, os, entry, requiresBits(module)).run();
}

using namespace circt;
using namespace mlir;
namespace {
std::string member(StringRef name) {
  std::string result = "f_";
  for (unsigned char c : name)
    if (llvm::isAlnum(c) && c != 'Z')
      result += c;
    else
      result += "Z" + llvm::utohexstr(c);
  return result;
}
std::string valueType(firrtl::FIRRTLBaseType type, llvm::raw_ostream &os,
                      unsigned &next) {
  if (auto bundle = dyn_cast<firrtl::BundleType>(type)) {
    llvm::SmallVector<std::pair<std::string, std::string>> members;
    for (auto field : bundle.getElements())
      members.push_back(
          {valueType(field.type, os, next), member(field.name.getValue())});
    auto name = "Record" + std::to_string(next++);
    os << "  struct " << name << " {\n";
    for (auto &field : members)
      os << "    " << field.first << " " << field.second << "{};\n";
    os << "  };\n";
    return name;
  }
  if (auto vector = dyn_cast<firrtl::FVectorType>(type))
    return "std::array<" + valueType(vector.getElementType(), os, next) + ", " +
           std::to_string(vector.getNumElements()) + ">";
  return "intention::Bits<" + std::to_string(type.getBitWidthOrSentinel()) +
         (isa<firrtl::SIntType>(type) ? ", true>" : ">");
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
  emitBitsRuntime(os);
  os << "#include <bitset>\n#include <utility>\n\nstruct layout_" << name
     << " {\n";
  os << "  using FieldWidths = std::integer_sequence<unsigned";
  for (auto &field : entry.fields)
    os << ", " << field.width;
  os << ">;\n  static constexpr unsigned field_count = " << entry.fields.size()
     << ";\n";
  auto array = [&](StringRef name, auto get) {
    os << "  inline static constexpr unsigned " << name << "[field_count]{";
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
  auto entryType = valueType(entry.type, os, next);
  os << "  using Entry = " << entryType << ";\n";
  llvm::SmallVector<std::string> paths;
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
  llvm::SmallVector<unsigned> groupWidths;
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
