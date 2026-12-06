//===- ExportCpp.cpp - Restricted C++ function emitter -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Target/ExportCpp.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"
#include <string>

using namespace circt;
using namespace llvm;
using namespace mlir;

namespace {

constexpr unsigned maxIntegerWidth = 64;

bool isCXXKeyword(StringRef name) {
  static const char *keywords[] = {
      "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand",
      "bitor", "bool", "break", "case", "catch", "char", "char16_t",
      "char32_t", "class", "compl", "concept", "const", "consteval",
      "constexpr", "constinit", "const_cast", "continue", "co_await",
      "co_return", "co_yield", "decltype", "default", "delete", "do",
      "double", "dynamic_cast", "else", "enum", "explicit", "export",
      "extern", "false", "float", "for", "friend", "goto", "if",
      "import", "inline", "int", "long", "module", "mutable",
      "namespace", "new", "noexcept", "not", "not_eq", "nullptr",
      "operator", "or", "or_eq", "private", "protected", "public",
      "register", "reinterpret_cast", "requires", "return", "short",
      "signed", "sizeof", "static", "static_assert", "static_cast",
      "struct", "switch", "synchronized", "template", "this",
      "thread_local", "throw", "true", "try", "typedef", "typeid",
      "typename", "union", "unsigned", "using", "virtual", "void",
      "volatile", "wchar_t", "while", "xor", "xor_eq"};
  for (const char *keyword : keywords)
    if (name == keyword)
      return true;
  return false;
}

bool isCXXIdentifier(StringRef name) {
  if (name.empty() || name.front() == '_' || name.contains("__"))
    return false;
  auto isStart = [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  };
  auto isContinue = [&](char c) { return isStart(c) || isDigit(c) || c == '_'; };
  return isStart(name.front()) && llvm::all_of(name.drop_front(), isContinue) &&
         !isCXXKeyword(name) && name != "std" && name != "main";
}

int64_t getSupportedWidth(Type type) {
  auto integerType = type.dyn_cast<IntegerType>();
  if (!integerType || !hw::isHWIntegerType(type))
    return -1;
  auto width = integerType.getWidth();
  if (width == 0 || width > maxIntegerWidth)
    return -1;
  return static_cast<int64_t>(width);
}

std::string maskForWidth(unsigned width) {
  if (width == maxIntegerWidth)
    return "~std::uint64_t{0}";
  return "((std::uint64_t{1} << " + std::to_string(width) +
         ") - std::uint64_t{1})";
}

std::string signBitForWidth(unsigned width) {
  return "(std::uint64_t{1} << " + std::to_string(width - 1) + ")";
}

bool isMetadataOperation(Operation &op) {
  // FIRRTL lowering retains this documentation-only object-model declaration.
  return op.getName().getStringRef() == "om.class";
}

bool requiresBits(hw::HWModuleOp module) {
  bool wide = false;
  for (auto argument : module.getBody().front().getArguments())
    if (auto integer = dyn_cast<IntegerType>(argument.getType())) wide |= integer.getWidth() > 64;
  module.walk([&](Operation *op) {
    for (Type type : op->getOperandTypes())
      if (auto integer = dyn_cast<IntegerType>(type)) wide |= integer.getWidth() > 64;
    for (Type type : op->getResultTypes())
      if (auto integer = dyn_cast<IntegerType>(type)) wide |= integer.getWidth() > 64;
  });
  return wide;
}

class FunctionEmitter {
public:
  FunctionEmitter(hw::HWModuleOp module, raw_ostream &os,
                  ArrayRef<unsigned> fieldWidths = {})
      : module(module), os(os), fieldWidths(fieldWidths) {}

  LogicalResult run() {
    if (!isCXXIdentifier(module.getName())) {
      module.emitError("top module name is not a supported C++ identifier: '")
          << module.getName() << "'";
      return failure();
    }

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
    if (!terminator || terminator->getName().getStringRef() != "hw.output" ||
        terminator->getNumOperands() != 1) {
      module.emitError("--emit-cpp requires one scalar hw.output");
      return failure();
    }

    unsigned inputIndex = 0;
    for (BlockArgument arg : body.getArguments()) {
      if (getSupportedWidth(arg.getType()) < 0) {
        module.emitError("unsupported input type for --emit-cpp: ")
            << arg.getType();
        return failure();
      }
      ++inputIndex;
    }
    if (getSupportedWidth(terminator->getOperand(0).getType()) < 0) {
      terminator->emitError("unsupported output type for --emit-cpp: ")
          << terminator->getOperand(0).getType();
      return failure();
    }

    inputIndex = 0;
    for (BlockArgument arg : body.getArguments())
      valueNames[arg] = "arg" + std::to_string(inputIndex++);
    if (!fieldWidths.empty())
      valueNames[body.getArgument(0)] = "columns.read(index)";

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

    auto outputWidth =
        static_cast<unsigned>(getSupportedWidth(result.getType()));
    os << "#pragma once\n#include <cstdint>\n";
    if (!fieldWidths.empty())
      os << "#include <cstddef>\n";
    os << "\n";
    if (fieldWidths.empty())
      os << "static inline std::uint64_t " << module.getName() << "(";
    else
      os << "struct columns_" << module.getName()
         << " {\n  template<class Columns>\n  std::uint64_t operator()("
            "[[maybe_unused]] const Columns &columns, "
            "[[maybe_unused]] std::size_t index";
    for (unsigned i = 0; i < inputIndex; ++i) {
      if (!fieldWidths.empty() && i == 0)
        continue;
      if (i)
        os << ", ";
      os << "std::uint64_t";
      if (!body.getArgument(i).use_empty())
        os << " input" << i;
    }
    os << (fieldWidths.empty() ? ") {\n" : ") const {\n");
    inputIndex = 0;
    for (BlockArgument arg : body.getArguments()) {
      if (!fieldWidths.empty() && inputIndex == 0) {
        ++inputIndex;
        continue;
      }
      auto width = static_cast<unsigned>(getSupportedWidth(arg.getType()));
      auto name = "arg" + std::to_string(inputIndex);
      if (arg.use_empty()) {
        ++inputIndex;
        continue;
      }
      os << "  const std::uint64_t " << name << " = input" << inputIndex
         << " & " << maskForWidth(width) << ";\n";
      ++inputIndex;
    }
    os << bodyOS.str();
    os << "  return " << resultName->second << " & "
       << maskForWidth(outputWidth) << ";\n}\n";
    if (!fieldWidths.empty())
      os << "};\n";
    return success();
  }

private:
  LogicalResult emitOperation(Operation *op, raw_ostream &bodyOS) {
    if (op->getNumResults() != 1)
      return emitUnsupported(op);
    auto resultType = op->getResult(0).getType();
    auto resultWidth = getSupportedWidth(resultType);
    if (resultWidth < 0) {
      op->emitOpError("unsupported result type for --emit-cpp: ") << resultType;
      return failure();
    }

    std::string expressionText;
    raw_string_ostream expression(expressionText);
    StringRef name = op->getName().getStringRef();
    if (name == "hw.constant") {
      auto value = op->getAttrOfType<IntegerAttr>("value");
      if (!value)
        return emitUnsupported(op);
      expression << "std::uint64_t{0x"
                 << llvm::utohexstr(value.getValue().getZExtValue())
                 << "ULL}";
    } else if (name == "comb.add" || name == "comb.mul" ||
               name == "comb.and" || name == "comb.or" ||
               name == "comb.xor") {
      if (failed(emitFoldExpression(op, expression, name)))
        return failure();
    } else if (name == "comb.sub") {
      if (failed(emitBinaryExpression(op, expression, "-")))
        return failure();
    } else if (name == "comb.shl" || name == "comb.shru" ||
               name == "comb.shrs") {
      if (failed(emitShiftExpression(op, expression, name,
                                    static_cast<unsigned>(resultWidth))))
        return failure();
    } else if (name == "comb.icmp") {
      if (failed(emitCompareExpression(op, expression)))
        return failure();
    } else if (name == "comb.extract") {
      if (failed(emitExtractExpression(op, expression,
                                       static_cast<unsigned>(resultWidth))))
        return failure();
    } else if (name == "comb.concat") {
      if (failed(emitConcatExpression(op, expression)))
        return failure();
    } else if (name == "comb.mux") {
      if (failed(emitMuxExpression(op, expression)))
        return failure();
    } else {
      return emitUnsupported(op);
    }

    expression.flush();
    std::string valueName = "v" + std::to_string(nextValue++);
    bodyOS << "  const std::uint64_t " << valueName << " = ("
           << expressionText << ") & "
           << maskForWidth(static_cast<unsigned>(resultWidth)) << ";\n";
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

  LogicalResult emitFoldExpression(Operation *op, raw_ostream &expr,
                                   StringRef name) {
    if (op->getNumOperands() == 0)
      return emitUnsupported(op);
    StringRef token = name == "comb.add"   ? "+"
                      : name == "comb.mul" ? "*"
                      : name == "comb.and" ? "&"
                      : name == "comb.or"  ? "|"
                                            : "^";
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
                                    StringRef name, unsigned width) {
    if (op->getNumOperands() != 2)
      return emitUnsupported(op);
    std::string lhs, amount;
    raw_string_ostream lhsOS(lhs), amountOS(amount);
    if (failed(emitReference(op, op->getOperand(0), lhsOS)) ||
        failed(emitReference(op, op->getOperand(1), amountOS)))
      return failure();
    lhsOS.flush();
    amountOS.flush();
    bool isLeft = name == "comb.shl";
    bool isArithmetic = name == "comb.shrs";
    expr << "(" << amount << " >= " << width << " ? ";
    if (isArithmetic)
      expr << "((" << lhs << " & " << signBitForWidth(width)
           << ") != 0 ? " << maskForWidth(width) << " : std::uint64_t{0})";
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

  LogicalResult emitCompareExpression(Operation *op, raw_ostream &expr) {
    if (op->getNumOperands() != 2)
      return emitUnsupported(op);
    auto cmp = dyn_cast<comb::ICmpOp>(op);
    if (!cmp)
      return emitUnsupported(op);
    std::string lhs, rhs;
    raw_string_ostream lhsOS(lhs), rhsOS(rhs);
    if (failed(emitReference(op, op->getOperand(0), lhsOS)) ||
        failed(emitReference(op, op->getOperand(1), rhsOS)))
      return failure();
    lhsOS.flush();
    rhsOS.flush();

    auto width = getSupportedWidth(op->getOperand(0).getType());
    if (width < 0) {
      op->emitOpError("unsupported comparison operand type for --emit-cpp: ")
          << op->getOperand(0).getType();
      return failure();
    }
    auto signedLess = [&](StringRef left, StringRef right) {
      expr << "((" << left << " ^ " << signBitForWidth(width) << ") < ("
           << right << " ^ " << signBitForWidth(width) << "))";
    };
    switch (cmp.getPredicate()) {
    case comb::ICmpPredicate::eq:
      expr << "(" << lhs << " == " << rhs << ")";
      return success();
    case comb::ICmpPredicate::ne:
      expr << "(" << lhs << " != " << rhs << ")";
      return success();
    case comb::ICmpPredicate::ult:
      expr << "(" << lhs << " < " << rhs << ")";
      return success();
    case comb::ICmpPredicate::ule:
      expr << "(" << lhs << " <= " << rhs << ")";
      return success();
    case comb::ICmpPredicate::ugt:
      expr << "(" << lhs << " > " << rhs << ")";
      return success();
    case comb::ICmpPredicate::uge:
      expr << "(" << lhs << " >= " << rhs << ")";
      return success();
    case comb::ICmpPredicate::slt:
      signedLess(lhs, rhs);
      return success();
    case comb::ICmpPredicate::sle:
      expr << "(";
      signedLess(lhs, rhs);
      expr << " || " << lhs << " == " << rhs << ")";
      return success();
    case comb::ICmpPredicate::sgt:
      signedLess(rhs, lhs);
      return success();
    case comb::ICmpPredicate::sge:
      expr << "!(";
      signedLess(lhs, rhs);
      expr << ")";
      return success();
    default:
      return emitUnsupported(op);
    }
  }

  LogicalResult emitExtractExpression(Operation *op, raw_ostream &expr,
                                      unsigned resultWidth) {
    if (op->getNumOperands() != 1)
      return emitUnsupported(op);
    auto lowBitAttr = op->getAttrOfType<IntegerAttr>("lowBit");
    if (!lowBitAttr)
      return emitUnsupported(op);
    int64_t lowBit = lowBitAttr.getInt();
    int64_t inputWidth = getSupportedWidth(op->getOperand(0).getType());
    if (inputWidth < 0 || lowBit < 0 || lowBit + resultWidth > inputWidth) {
      op->emitOpError("unsupported extract range for --emit-cpp");
      return failure();
    }
    if (!fieldWidths.empty() &&
        op->getOperand(0) == module.getBody().front().getArgument(0)) {
      unsigned begin = 0;
      bool comma = false;
      for (auto field : llvm::enumerate(fieldWidths)) {
        unsigned end = begin + field.value();
        unsigned low = std::max<unsigned>(lowBit, begin);
        unsigned high = std::min<unsigned>(lowBit + resultWidth, end);
        if (low < high) {
          if (comma)
            expr << " | ";
          comma = true;
          expr << "(((columns.template field<" << field.index()
               << ">(index) >> " << low - begin << ") & "
               << maskForWidth(high - low) << ") << " << low - lowBit << ")";
        }
        begin = end;
      }
      return success();
    }
    if (failed(emitReference(op, op->getOperand(0), expr)))
      return failure();
    expr << " >> " << lowBit;
    return success();
  }

  LogicalResult emitConcatExpression(Operation *op, raw_ostream &expr) {
    if (op->getNumOperands() < 2)
      return emitUnsupported(op);
    unsigned offset = 0;
    for (Value operand : llvm::reverse(op->getOperands())) {
      auto width = getSupportedWidth(operand.getType());
      if (width < 0) {
        op->emitOpError("unsupported concat operand type for --emit-cpp: ")
            << operand.getType();
        return failure();
      }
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
    if (offset != getSupportedWidth(op->getResult(0).getType())) {
      op->emitOpError("concat width does not match operand widths");
      return failure();
    }
    return success();
  }

  LogicalResult emitMuxExpression(Operation *op, raw_ostream &expr) {
    if (op->getNumOperands() != 3)
      return emitUnsupported(op);
    expr << "(";
    if (failed(emitReference(op, op->getOperand(0), expr)))
      return failure();
    expr << " != 0 ? ";
    if (failed(emitReference(op, op->getOperand(1), expr)))
      return failure();
    expr << " : ";
    if (failed(emitReference(op, op->getOperand(2), expr)))
      return failure();
    expr << ")";
    return success();
  }

  LogicalResult emitUnsupported(Operation *op) {
    auto diag = op->emitOpError("unsupported by --emit-cpp; operand types are ");
    llvm::interleaveComma(op->getOperandTypes(), diag,
                          [&](Type type) { diag << type; });
    diag << "; result types are ";
    llvm::interleaveComma(op->getResultTypes(), diag,
                          [&](Type type) { diag << type; });
    return failure();
  }

  hw::HWModuleOp module;
  raw_ostream &os;
  ArrayRef<unsigned> fieldWidths;
  llvm::DenseMap<Value, std::string> valueNames;
  unsigned nextValue = 0;
};

} // namespace

LogicalResult ExportCpp::exportCpp(ModuleOp module, raw_ostream &os) {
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

  std::string generatedCode;
  raw_string_ostream generatedOS(generatedCode);
  if (!isCXXIdentifier(modules.front().getName()))
    return modules.front().emitError("top module name is not a supported C++ identifier: '") << modules.front().getName() << "'";
  if (requiresBits(modules.front()))
    return exportCppBits(modules.front(), os);
  if (failed(FunctionEmitter(modules.front(), generatedOS).run()))
    return failure();
  os << generatedOS.str();
  return success();
}

LogicalResult ExportCpp::exportCppColumns(ModuleOp module, raw_ostream &os,
                                          ArrayRef<unsigned> fieldWidths) {
  if (failed(exportCpp(module, llvm::nulls())))
    return failure();
  unsigned total = 0;
  for (unsigned width : fieldWidths) {
    if (width == 0)
      return module.emitError("invalid C++ column width");
    total += width;
  }
  auto hwModule = *module.getOps<hw::HWModuleOp>().begin();
  auto &body = hwModule.getBody().front();
  if (fieldWidths.empty() || !body.getNumArguments() ||
      total != cast<IntegerType>(body.getArgument(0).getType()).getWidth())
    return module.emitError("column emission requires a complete Entry layout");
  if (requiresBits(hwModule))
    return exportCppBits(hwModule, os, fieldWidths);
  return FunctionEmitter(*module.getOps<hw::HWModuleOp>().begin(), os,
                         fieldWidths)
      .run();
}
