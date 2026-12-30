//===- CppEmitter.cpp - C++ function emission
//-------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CallbackEmitter.h"
#include "CppSupport.h"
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

int64_t getIntegerWidth(Type type) {
  auto integerType = type.dyn_cast<IntegerType>();
  if (!integerType || !hw::isHWIntegerType(type))
    return -1;
  auto width = integerType.getWidth();
  if (width == 0)
    return -1;
  return static_cast<int64_t>(width);
}

class FunctionEmitter {
public:
  FunctionEmitter(hw::HWModuleOp module, raw_ostream &os,
                  const CallbackArg0Hook *arg0Hook, bool useBits)
      : module(module), os(os), arg0Hook(arg0Hook), useBits(useBits) {}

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
    if (arg0Hook) {
      assert(body.getNumArguments() > 0 && "arg0 hook requires an input");
      auto argument = body.getArgument(0);
      valueNames[argument] = arg0Hook->emitArg0Value(
          static_cast<unsigned>(getIntegerWidth(argument.getType())), useBits);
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
    if (arg0Hook)
      arg0Hook->emitSuffix(os);
    return success();
  }

private:
  void emitSignature(Block &body, unsigned outputWidth) {
    os << "#pragma once\n";
    if (useBits)
      ExportCpp::emitBitsRuntime(os);
    else
      os << "#include <cstdint>\n";
    if (usesArrays && !useBits)
      os << "#include <array>\n";
    if (arg0Hook && arg0Hook->needsCstddef())
      os << "#include <cstddef>\n";
    os << "\n";
    if (!arg0Hook)
      os << "static inline " << abiType(outputWidth) << " " << module.getName()
         << "(";
    else
      arg0Hook->emitPrefix(os, module.getName(), abiType(outputWidth));
    for (auto argument : llvm::enumerate(body.getArguments())) {
      if (arg0Hook && argument.index() == 0)
        continue;
      if (argument.index())
        os << ", ";
      os << abiType(getIntegerWidth(argument.value().getType()));
      if (!argument.value().use_empty())
        os << " input" << argument.index();
    }
    os << (!arg0Hook ? ") {\n" : ") const {\n");
  }

  void emitArguments(Block &body) {
    for (auto argument : llvm::enumerate(body.getArguments())) {
      if ((arg0Hook && argument.index() == 0) || argument.value().use_empty())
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
    if (arg0Hook &&
        op->getOperand(0) == module.getBody().front().getArgument(0)) {
      arg0Hook->emitArg0Extract(lowBit, resultWidth, useBits, expr);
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
  const CallbackArg0Hook *arg0Hook;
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

FailureOr<hw::HWModuleOp> ExportCpp::findSingleCppModule(ModuleOp module) {
  SmallVector<hw::HWModuleOp> modules;
  for (Operation &op : module.getBody()->getOperations()) {
    if (auto hwModule = dyn_cast<hw::HWModuleOp>(op)) {
      modules.push_back(hwModule);
      continue;
    }
    if (isMetadataOperation(op))
      continue;
    op.emitOpError("unsupported top-level operation for --emit-cpp");
    return failure();
  }
  if (modules.size() != 1) {
    module.emitError("--emit-cpp requires exactly one hw.module; found ")
        << modules.size();
    return failure();
  }
  auto function = modules.front();
  if (!isCppIdentifier(function.getName())) {
    function.emitError(
        "top module name is not a supported C++ identifier: '")
        << function.getName() << "'";
    return failure();
  }
  return function;
}

LogicalResult ExportCpp::emitCallbackFunction(hw::HWModuleOp module,
                                              raw_ostream &os,
                                              const CallbackArg0Hook *arg0Hook) {
  return FunctionEmitter(module, os, arg0Hook, requiresBits(module)).run();
}

LogicalResult ExportCpp::emitCallbackFunction(ModuleOp module, raw_ostream &os,
                                              const CallbackArg0Hook *arg0Hook) {
  auto function = findSingleCppModule(module);
  if (failed(function))
    return failure();
  return emitCallbackFunction(*function, os, arg0Hook);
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
