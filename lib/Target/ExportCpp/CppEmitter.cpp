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
#include "IntentionAnalysis.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Target/ExportCpp.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Support/raw_ostream.h"
#include <optional>
#include <set>
#include <string>

using namespace circt;
using namespace circt::ExportCpp;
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
                  const ExportCpp::EntryLayout *entry, bool useBits)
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
    if (usesArrays && !useBits)
      os << "#include <array>\n";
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
    if (auto create = dyn_cast<hw::ArrayCreateOp>(op))
      return emitArrayCreate(create, bodyOS);
    if (auto get = dyn_cast<hw::ArrayGetOp>(op))
      return emitArrayGet(get, bodyOS);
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

  LogicalResult emitArrayCreate(hw::ArrayCreateOp op, raw_ostream &bodyOS) {
    auto type = cast<hw::ArrayType>(op.getType());
    auto width = getIntegerWidth(type.getElementType());
    if (width < 0)
      return op.emitOpError("--emit-cpp requires integer array elements");
    usesArrays = true;
    std::string name = "v" + std::to_string(nextValue++);
    bodyOS << "  const std::array<" << valueType(width) << ", "
           << type.getNumElements() << "> " << name << "{{";
    // HW operands are ordered from the most significant element to index zero.
    for (auto element : llvm::enumerate(llvm::reverse(op.getInputs()))) {
      if (element.index())
        bodyOS << ", ";
      if (failed(emitReference(op, element.value(), bodyOS)))
        return failure();
    }
    bodyOS << "}};\n";
    valueNames[op.getResult()] = std::move(name);
    return success();
  }

  LogicalResult emitArrayGet(hw::ArrayGetOp op, raw_ostream &bodyOS) {
    auto type = cast<hw::ArrayType>(op.getInput().getType());
    auto width = getIntegerWidth(type.getElementType());
    auto indexWidth = getIntegerWidth(op.getIndex().getType());
    if (width < 0 || indexWidth < 0 || indexWidth > nativeIntegerWidth)
      return op.emitOpError("--emit-cpp requires integer array elements and an "
                            "index of at most 64 bits");
    // The two-state exporter cannot represent an out-of-range packed-array X.
    // Reject accesses whose bounds cannot be proved rather than inventing a
    // value or allowing an out-of-bounds C++ access.
    auto maxIndex = comb::computeKnownBits(op.getIndex()).getMaxValue();
    if (maxIndex.getZExtValue() >= type.getNumElements())
      return op.emitOpError(
          "--emit-cpp requires a provably in-bounds array "
          "index; out-of-range reads have no two-state value");
    auto array = valueNames.find(op.getInput());
    auto index = valueNames.find(op.getIndex());
    if (array == valueNames.end() || index == valueNames.end())
      return op.emitOpError("uses a value not emitted by --emit-cpp");
    std::string name = "v" + std::to_string(nextValue++);
    bodyOS << "  const " << valueType(width) << " " << name << " = "
           << array->second << "[" << index->second
           << (useBits ? ".to_uint64()" : "") << "];\n";
    valueNames[op.getResult()] = std::move(name);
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
  const ExportCpp::EntryLayout *entry;
  bool useBits;
  bool usesArrays = false;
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
                                      const ExportCpp::EntryLayout *entry) {
  return FunctionEmitter(module, os, entry, requiresBits(module)).run();
}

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
std::string valuePath(const ExportCpp::EntryLayout &entry,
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

LogicalResult ExportCpp::emitIntention(const EntryLayout &entry, StringRef name,
                                       const PhysicalLayout &layout,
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
  os << "    }\n    void copyEntry(const State &current, std::size_t index) {\n";
  for (unsigned g = 0; g < groups.size(); ++g)
    os << "      group_" << g << "[index] = current.group_" << g
       << "[index];\n";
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
unsigned words(unsigned width) { return (width + 63) / 64; }
std::string constant(unsigned width, StringRef decimal) {
  APInt bits;
  const bool invalid = decimal.getAsInteger(10, bits);
  assert(!invalid && "validated reset constant");
  (void)invalid;
  bits = bits.zextOrTrunc(width);
  auto word = [&](unsigned i) {
    return "UINT64_C(" +
           std::to_string(bits.extractBitsAsZExtValue(
               std::min(64u, width - i * 64), i * 64)) +
           ")";
  };
  if (width <= 64)
    return word(0);
  std::string result = "intention::Bits<" + std::to_string(width) +
                       ">::from_words(std::array<std::uint64_t, " +
                       std::to_string(words(width)) + ">{{";
  for (unsigned i = 0; i < words(width); ++i)
    result += (i ? ", " : "") + word(i);
  return result + "}})";
}
void readFunctions(raw_ostream &os, const IntentionIR &s,
                   ArrayRef<IntentionBridge> interfaces) {
  std::vector<const IntentionOperation *> reads;
  for (auto &op : s.operations)
    if (op.kind == "ReadOp" || op.kind == "ReadFieldOp")
      reads.push_back(&op);
  if (reads.empty())
    return;
  auto current = "storage_" + std::to_string(s.id) + "[epoch != 0]";
  auto access = [&](const IntentionOperation &op, StringRef index) {
    std::string method = "read";
    if (op.kind == "ReadFieldOp") {
      auto field = intentionMember(s.entry, op.path);
      method = "readField<" + std::to_string(field.offset) + ", " +
               std::to_string(field.width) + ">";
    }
    return current + "." + method + "(" + index.str() + ")";
  };
  std::set<std::string> emitted;
  for (auto &bridge : interfaces) {
    if (bridge.kind != "read" && bridge.kind != "read_field")
      continue;
    if (!emitted.insert(bridge.symbol).second)
      continue;
    auto op = *llvm::find_if(
        reads, [&](auto *op) { return op->id == uint64_t(bridge.op); });
    if (bridge.width <= 64)
      os << "extern \"C\" unsigned long long " << bridge.symbol << "("
         << intentionCppArguments(bridge.arguments) << ") { return "
         << access(*op, "index") << "; }\n";
    else {
      os << "extern \"C\" void " << bridge.symbol << "("
         << intentionCppArguments(bridge.arguments)
         << ") {\n  const auto value = " << access(*op, "index") << ";\n";
      for (unsigned i = 0; i < words(bridge.width); ++i)
        os << "  *word_" << i << " = value.word(" << i << ");\n";
      os << "}\n";
    }
  }
  const auto &batch =
      *llvm::find_if(interfaces, [](auto &b) { return b.kind == "batch"; });
  os << "extern \"C\" void " << batch.symbol << "("
     << intentionCppArguments(batch.arguments) << ") {\n";
  for (auto item : llvm::enumerate(reads)) {
    auto i = item.index();
    auto width = batch.results[i];
    os << "  const auto value_" << i << " = "
       << access(*item.value(), "index_" + std::to_string(i)) << ";\n";
    for (unsigned j = 0; j < words(width); ++j) {
      os << "  *value_" << i << "_word_" << j << " = value_" << i;
      if (width > 64)
        os << ".word(" << j << ")";
      os << ";\n";
    }
  }
  os << "}\n";
}

void cycleFunction(raw_ostream &os, const IntentionIR &s,
                   const IntentionBridge &bridge) {
  const auto &ports = bridge.ports;
  os << "extern \"C\" void " << bridge.symbol << "("
     << intentionCppArguments(bridge.arguments) << ") {\n"
     << intentionCppAliases(ports, bridge.arguments)
     << "  auto &next = storage_" << s.id << "[epoch == 0];\n"
     << "  const auto &current = storage_" << s.id
     << "[epoch != 0];\n  next.beginCycle(current);\n";
  unsigned index = 0;
  for (auto &op : s.operations) {
    auto field = intentionMember(s.entry, op.path);
    if (op.kind == "WriteOp" || op.kind == "WriteFieldOp") {
      os << "  next.write<" << field.offset << ", " << field.width << ">(guard_"
         << index << " != 0, index_" << index << ", value_" << index << ");\n";
      ++index;
    } else if (op.kind == "UpdateOp" || op.kind == "UpdateFieldOp" ||
               op.kind == "CamWriteOp") {
      auto suffix = std::to_string(op.id);
      os << "  next.";
      if (op.kind == "UpdateOp")
        os << "update(current, ";
      else if (op.kind == "UpdateFieldOp")
        os << "updateField<" << field.offset << ", " << field.width
           << ">(current, ";
      else
        os << "camWrite<" << field.offset << ", " << field.width
           << ">(current, ";
      os << "function_guard_" << suffix << " != 0, ";
      if (op.kind == "CamWriteOp")
        os << "function_value_" << suffix << ", ";
      if (op.kind == "UpdateFieldOp")
        os << llvm::find_if(s.functions, [&](const auto &function) {
                return function.id == op.function;
              })->module;
      else
        os << "intention_function_" << op.function << "_columns{}";
      for (unsigned i = 0; i < op.parameters.size(); ++i)
        os << ", function_parameter_" << suffix << "_" << i;
      os << ");\n";
    }
  }
  if (s.resets.empty())
    os << "  (void)reset;\n";
  else {
    os << "  if (reset != 0) {\n";
    for (auto &r : s.resets)
      os << "    next.write<" << r.field.offset << ", " << r.field.width
         << ">(true, " << r.index << ", " << constant(r.field.width, r.value)
         << ");\n";
    os << "  }\n";
  }
  os << "}\n";
}
} // namespace
std::string circt::ExportCpp::intentionExecutionCpp(
    ArrayRef<IntentionIR> models,
    ArrayRef<std::vector<IntentionBridge>> interfaces) {
  std::string result;
  raw_string_ostream os(result);
  os << "// Generated by CIRCT from captured Storage semantics. Do not edit.\n"
     << "// Callbacks read committed state; ordered writes precede "
        "clock-sampled reset.\n"
     << "#include \"storage.hpp\"\n#include \"svdpi.h\"\n";
  bool functions = false;
  for (auto &s : models) {
    os << "#include \"storage_layout_" << s.id << ".hpp\"\n";
    functions |= !s.functions.empty();
  }
  if (functions)
    os << "#include \"storage_functions.hpp\"\n";
  for (auto item : llvm::enumerate(models)) {
    const auto &s = item.value();
    const auto &bridges = interfaces[item.index()];
    os << "using Model_" << s.id << " = intention::IntentionModelWithLayout<"
       << s.entries << ", layout_Storage_" << s.id << ">;\n"
       << "static std::array<Model_" << s.id << ", 2> storage_" << s.id
       << ";\n";
    readFunctions(os, s, bridges);
    for (auto &op : s.operations)
      if (op.kind == "ForeachOp" || op.kind == "ForeachFieldOp" ||
          op.kind == "CamQueryOp")
        os << intentionQueryCpp(s, op, *llvm::find_if(bridges, [&](auto &b) {
                                  return b.kind == "query" &&
                                         b.op == int64_t(op.id);
                                }));
    cycleFunction(os, s, bridges.back());
  }
  return result;
}

std::string circt::ExportCpp::intentionQueryCpp(const IntentionIR &s,
                                                const IntentionOperation &op,
                                                const IntentionBridge &bridge) {
  const auto &widths = bridge.results;
  const auto &packing = bridge.packing;
  const auto &parameters = bridge.ports;
  std::string values;
  for (auto &parameter : parameters)
    values += ", " + parameter.name;
  std::string result;
  raw_string_ostream os(result);
  os << "extern \"C\" void " << bridge.symbol << "("
     << intentionCppArguments(bridge.arguments) << ") {\n"
     << intentionCppAliases(parameters, bridge.arguments)
     << "  *overflow = 0;\n  unsigned long long *outputs[]{";
  for (unsigned i = 0; i < packing.words; ++i)
    os << (i ? ", " : "") << "word_" << i;
  os << "};\n  for (auto *word : outputs) *word = 0;\n"
     << "  [[maybe_unused]] const unsigned offsets[]{";
  for (auto item : llvm::enumerate(packing.fields))
    os << (item.index() ? ", " : "") << item.value().offset;
  os << "};\n  [[maybe_unused]] const unsigned widths[]{";
  for (auto item : llvm::enumerate(widths))
    os << (item.index() ? ", " : "") << item.value();
  os << R"cpp(};
  [[maybe_unused]] std::size_t rank = 0;
  [[maybe_unused]] const auto append = [&](const auto &value) {
    const auto offset = offsets[rank];
    const auto width = widths[rank++];
    if constexpr (std::is_integral_v<std::decay_t<decltype(value)>>)
      *outputs[offset / 64] |= (std::uint64_t(value) & intention::mask(width)) << (offset % 64);
    else
      for (unsigned i = 0; i < (width + 63) / 64; ++i)
        *outputs[offset / 64 + i] |= value.word(i);
  };
)cpp";
  auto current = "storage_" + std::to_string(s.id) + "[epoch != 0]";
  auto callback =
      "intention_function_" + std::to_string(op.function) + "_columns{}";
  if (op.kind == "ForeachFieldOp") {
    auto field = intentionMember(s.entry, op.path);
    auto &function = *llvm::find_if(s.functions, [&](const auto &function) {
      return function.id == op.function;
    });
    os << "  " << current << ".foreachFieldInto<" << field.offset << ", "
       << field.width << ">(" << function.module
       << ", [&](std::size_t, const auto &value) { append(value); }" << values
       << ");\n";
  } else if (op.kind == "ForeachOp")
    os << "  " << current << ".foreachInto(" << callback
       << ", [&](std::size_t, const auto &value) { append(value); }" << values
       << ");\n";
  else if (op.query == "AnyMatch")
    os << "  append(" << current << ".camAny(" << callback << values << "));\n";
  else if (op.query == "HitVector") {
    os << "  const auto mask = " << current << ".camHitMask(" << callback
       << values << ");\n";
    for (unsigned i = 0; i < packing.words; ++i)
      os << "  *word_" << i << " = Model_" << s.id << "::maskWord<" << i
         << ">(mask);\n";
  } else if (op.query == "HitIndices")
    os << "  " << current << ".camHitIdxInto(" << callback
       << ", [&](std::size_t, std::uint64_t value) { append(value); }" << values
       << ");\n";
  else
    os << "  *overflow = " << current << ".camReadInto<" << op.maxHits << ">("
       << callback
       << ", [&](std::size_t, const auto &value, bool hit) { append(value); "
          "append(hit); }"
       << values << ");\n";
  os << "}\n";
  return result;
}

namespace {
using Group = llvm::SmallVector<unsigned>;
}
PhysicalLayout
ExportCpp::planPhysicalLayout(const IntentionAnalysis &analysis) {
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
  llvm::SmallVector<Value> queries;

private:
  const EntryLayout &schema;
};

LogicalResult emitScalar(ModuleOp original, Value result, StringRef suffix,
                         ArrayRef<Value> assumptions, llvm::raw_ostream &os,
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

std::string
circt::ExportCpp::intentionCppArguments(ArrayRef<IntentionPort> ports) {
  std::string result;
  for (auto &port : ports) {
    if (!result.empty())
      result += ", ";
    result += std::string(port.width == 1 ? "svBit " : "unsigned long long ") +
              (port.output ? "*" : "") + port.name;
  }
  return result;
}
std::string
circt::ExportCpp::intentionCppAliases(ArrayRef<IntentionPort> ports,
                                      ArrayRef<IntentionPort> arguments) {
  std::string result;
  for (auto &port : ports)
    if (port.width > 64) {
      std::vector<std::string> names;
      for (auto &argument : arguments)
        if (argument.source == port.name)
          names.push_back(argument.name);
      result += "  const auto " + port.name + " = intention::Bits<" +
                std::to_string(port.width) +
                ">::from_words(std::array<std::uint64_t, " +
                std::to_string(names.size()) + ">{{" + llvm::join(names, ", ") +
                "}});\n";
    }
  return result;
}

void ExportCpp::emitBitsRuntime(llvm::raw_ostream &os) {
  static constexpr const char runtime[] =
#include "Runtime.inc"
      ;
  os << runtime << "\n";
}

void circt::ExportCpp::emitIntentionRuntime(llvm::raw_ostream &os) {
  emitBitsRuntime(os);
  static constexpr const char runtime[] =
#include "IntentionRuntime.inc"
      ;
  os << runtime;
}
std::string circt::ExportCpp::intentionFunctionBindings(
    const std::map<uint64_t, const IntentionFunction *> &functions,
    const std::set<uint64_t> &predicates) {
  std::string header =
      "// Generated Storage callables. Do not edit.\n#pragma once\n";
  for (auto &item : functions) {
    const auto &f = *item.second;
    header += "#include \"storage_functions/function_" + std::to_string(f.id) +
              ".hpp\"\n";
    header +=
        "using intention_function_" + std::to_string(f.id) +
        "_columns = " + (predicates.count(f.id) ? "predicate_" : "columns_") +
        f.module + ";\n";
  }
  return header;
}
