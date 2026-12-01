//===- ExportCpp.cpp - Restricted C++ function emitter -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Target/ExportCpp.h"
#include "circt/Dialect/HW/HWOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"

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
  if (name.empty() || name.front() == '_')
    return false;
  auto isStart = [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  };
  auto isContinue = [&](char c) { return isStart(c) || isDigit(c) || c == '_'; };
  return isStart(name.front()) && llvm::all_of(name.drop_front(), isContinue) &&
         !isCXXKeyword(name);
}

int64_t getSupportedWidth(Type type) {
  auto integerType = type.dyn_cast<IntegerType>();
  if (!integerType || !hw::isHWIntegerType(type))
    return -1;
  auto width = integerType.getWidth();
  return width > 0 && width <= maxIntegerWidth ? width : -1;
}

std::string maskForWidth(unsigned width) {
  if (width == maxIntegerWidth)
    return "~std::uint64_t{0}";
  return "((std::uint64_t{1} << " + std::to_string(width) +
         ") - std::uint64_t{1})";
}

bool isMetadataOperation(Operation &op) {
  return op.getName().getStringRef() == "om.class";
}

class FunctionEmitter {
public:
  FunctionEmitter(hw::HWModuleOp module, raw_ostream &os)
      : module(module), os(os) {}

  LogicalResult run() {
    if (!isCXXIdentifier(module.getName())) {
      module.emitError("top module name is not a supported C++ identifier: '")
          << module.getName() << "'";
      return failure();
    }

    Block &body = module.getBody().front();
    if (module.getNumOutputPorts() != 1 ||
        body.getNumArguments() != module.getNumInputPorts()) {
      module.emitError("--emit-cpp requires scalar inputs and exactly one output");
      return failure();
    }
    auto *terminator = body.getTerminator();
    if (!terminator || terminator->getName().getStringRef() != "hw.output" ||
        terminator->getNumOperands() != 1) {
      module.emitError("--emit-cpp requires one scalar hw.output");
      return failure();
    }

    unsigned index = 0;
    for (BlockArgument arg : body.getArguments()) {
      if (getSupportedWidth(arg.getType()) < 0) {
        module.emitError("unsupported input type for --emit-cpp: ")
            << arg.getType();
        return failure();
      }
      valueNames[arg] = "arg" + std::to_string(index++);
    }
    auto outputWidth = getSupportedWidth(terminator->getOperand(0).getType());
    if (outputWidth < 0) {
      terminator->emitError("unsupported output type for --emit-cpp: ")
          << terminator->getOperand(0).getType();
      return failure();
    }

    std::string generatedBody;
    raw_string_ostream bodyOS(generatedBody);
    for (Operation &op : body) {
      if (&op != terminator && failed(emitConstant(&op, bodyOS)))
        return failure();
    }
    auto result = valueNames.find(terminator->getOperand(0));
    if (result == valueNames.end()) {
      terminator->emitError("hw.output references an unsupported value");
      return failure();
    }

    os << "#pragma once\n#include <cstdint>\n\nstatic inline std::uint64_t "
       << module.getName() << "(";
    for (unsigned i = 0; i < index; ++i) {
      if (i)
        os << ", ";
      os << "std::uint64_t input" << i;
    }
    os << ") {\n";
    index = 0;
    for (BlockArgument arg : body.getArguments()) {
      auto width = static_cast<unsigned>(getSupportedWidth(arg.getType()));
      os << "  const std::uint64_t arg" << index << " = input" << index
         << " & " << maskForWidth(width) << ";\n";
      ++index;
    }
    os << bodyOS.str() << "  return " << result->second << " & "
       << maskForWidth(static_cast<unsigned>(outputWidth)) << ";\n}\n";
    return success();
  }

private:
  LogicalResult emitConstant(Operation *op, raw_ostream &bodyOS) {
    if (op->getNumResults() != 1 ||
        op->getName().getStringRef() != "hw.constant")
      return emitUnsupported(op);
    auto width = getSupportedWidth(op->getResult(0).getType());
    auto value = op->getAttrOfType<IntegerAttr>("value");
    if (width < 0 || !value) {
      op->emitOpError("unsupported constant type or value for --emit-cpp: ")
          << op->getResult(0).getType();
      return failure();
    }
    auto name = "v" + std::to_string(nextValue++);
    bodyOS << "  const std::uint64_t " << name << " = std::uint64_t{0x"
           << llvm::utohexstr(value.getValue().getZExtValue()) << "ULL} & "
           << maskForWidth(static_cast<unsigned>(width)) << ";\n";
    valueNames[op->getResult(0)] = std::move(name);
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
  return FunctionEmitter(modules.front(), os).run();
}
