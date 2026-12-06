//===- FunctionEmitter.cpp - C++ function emission ---------------===//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "Emitter.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringExtras.h"

using namespace circt;
using namespace mlir;

static LogicalResult emitBitsFunction(hw::HWModuleOp module,
                                      llvm::raw_ostream &os,
                                      llvm::ArrayRef<unsigned> fields) {
  auto width = [](Value value) -> unsigned {
    auto type = dyn_cast<IntegerType>(value.getType());
    return type && hw::isHWIntegerType(type) ? type.getWidth() : 0;
  };
  auto type = [](unsigned width) {
    return "intention::Bits<" + std::to_string(width) + ">";
  };
  auto abi = [&](unsigned w) { return w <= 64 ? "std::uint64_t" : type(w); };
  auto &body = module.getBody().front();
  auto *output = body.getTerminator();
  if (module.getNumOutputPorts() != 1 || output->getNumOperands() != 1)
    return module.emitError("--emit-cpp requires exactly one output port");
  for (Value arg : body.getArguments())
    if (!width(arg)) return module.emitError("unsupported input type for --emit-cpp: ") << arg.getType();
  if (!width(output->getOperand(0)))
    return output->emitError("unsupported output type for --emit-cpp");

  llvm::DenseMap<Value, std::string> names;
  for (auto arg : llvm::enumerate(body.getArguments()))
    names[arg.value()] = !fields.empty() && arg.index() == 0
        ? type(width(arg.value())) + "{columns.read(index)}"
        : "arg" + std::to_string(arg.index());
  std::string text;
  llvm::raw_string_ostream code(text);
  unsigned next = 0;
  for (Operation &op : body) {
    if (&op == output) continue;
    if (op.getNumResults() != 1 || !width(op.getResult(0)))
      return op.emitOpError("unsupported by --emit-cpp");
    for (Value operand : op.getOperands())
      if (!names.count(operand)) return op.emitOpError("uses a value not emitted by --emit-cpp");
    auto ref = [&](unsigned i) { return names[op.getOperand(i)]; };
    auto name = op.getName().getStringRef();
    unsigned w = width(op.getResult(0));
    std::string expression;
    llvm::raw_string_ostream expr(expression);
    if (auto constant = dyn_cast<hw::ConstantOp>(op)) {
      auto value = constant.getValue();
      expr << type(w) << "::from_words(std::array<std::uint64_t, " << (w + 63) / 64 << ">{{";
      for (unsigned i = 0; i < value.getNumWords(); ++i) {
        if (i) expr << ", ";
        expr << "UINT64_C(0x" << llvm::utohexstr(value.getRawData()[i]) << ")";
      }
      expr << "}})";
    } else if (name == "comb.add" || name == "comb.mul" || name == "comb.and" || name == "comb.or" || name == "comb.xor" || name == "comb.sub") {
      auto token = name == "comb.add" ? "+" : name == "comb.mul" ? "*" : name == "comb.and" ? "&" : name == "comb.or" ? "|" : name == "comb.xor" ? "^" : "-";
      if (op.getNumOperands() == 0) return op.emitOpError("empty C++ operation");
      expr << "(";
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        if (i) expr << " " << token << " ";
        expr << ref(i);
      }
      expr << ")";
    } else if (name == "comb.replicate") {
      if (width(op.getOperand(0)) == 1) expr << type(w) << "{0} - " << type(w) << "{" << ref(0) << "}";
      else {
        expr << "(" << ref(0) << ")";
        for (unsigned i = width(op.getOperand(0)); i < w; i += width(op.getOperand(0))) expr << ".concat(" << ref(0) << ")";
      }
    } else if (name == "comb.parity") {
      expr << "(" << ref(0) << ").parity()";
    } else if (name == "comb.shl") {
      expr << "(" << ref(0) << ").shift_left(" << ref(1) << ")";
    } else if (name == "comb.shru" || name == "comb.shrs") {
      expr << "((" << ref(0) << ")" << (name == "comb.shrs" ? ".as_sint()" : "")
           << " >> " << ref(1) << ").as_uint()";
    } else if (auto compare = dyn_cast<comb::ICmpOp>(op)) {
      StringRef token;
      bool sign = false;
      switch (compare.getPredicate()) {
      case comb::ICmpPredicate::eq: token = "=="; break;
      case comb::ICmpPredicate::ne: token = "!="; break;
      case comb::ICmpPredicate::ult: token = "<"; break;
      case comb::ICmpPredicate::ule: token = "<="; break;
      case comb::ICmpPredicate::ugt: token = ">"; break;
      case comb::ICmpPredicate::uge: token = ">="; break;
      case comb::ICmpPredicate::slt: token = "<"; sign = true; break;
      case comb::ICmpPredicate::sle: token = "<="; sign = true; break;
      case comb::ICmpPredicate::sgt: token = ">"; sign = true; break;
      case comb::ICmpPredicate::sge: token = ">="; sign = true; break;
      default: return op.emitOpError("unsupported comparison by --emit-cpp");
      }
      expr << "(" << ref(0) << ")" << (sign ? ".as_sint()" : "") << " " << token
           << " (" << ref(1) << ")" << (sign ? ".as_sint()" : "");
    } else if (auto extract = dyn_cast<comb::ExtractOp>(op)) {
      unsigned low = extract.getLowBit();
      if (!fields.empty() && op.getOperand(0) == body.getArgument(0)) {
        unsigned begin = 0;
        bool first = true;
        for (auto field : llvm::enumerate(fields)) {
          unsigned lo = std::max(begin, low), hi = std::min(begin + field.value(), low + w);
          if (lo < hi) {
            if (!first) expr << " | ";
            first = false;
            expr << type(w) << "{" << type(field.value()) << "{columns.template field<"
                 << field.index() << ">(index)}.template slice<" << hi - begin - 1
                 << ", " << lo - begin << ">()}.shift_left(intention::Bits<64>{" << lo - low << "})";
          }
          begin += field.value();
        }
      } else {
        expr << "(" << ref(0) << ").template slice<" << low + w - 1 << ", " << low << ">()";
      }
    } else if (name == "comb.concat") {
      expr << "(" << ref(0) << ")";
      for (unsigned i = 1; i < op.getNumOperands(); ++i) expr << ".concat(" << ref(i) << ")";
    } else if (name == "comb.mux") {
      expr << "intention::mux(" << ref(0) << ", " << ref(1) << ", " << ref(2) << ")";
    } else {
      return op.emitOpError("unsupported by --emit-cpp; operand types are ") << op.getOperandTypes();
    }
    auto result = "v" + std::to_string(next++);
    code << "  const " << type(w) << " " << result << "{" << expr.str() << "};\n";
    names[op.getResult(0)] = result;
  }
  auto result = output->getOperand(0);
  if (!names.count(result)) return output->emitError("output value was not emitted");
  ExportCpp::emitRuntime(os);
  os << "\n#pragma once\n";
  if (fields.empty()) os << "static inline " << abi(width(result)) << " " << module.getName() << "(";
  else os << "struct columns_" << module.getName() << " {\n  template<class Columns>\n  "
          << abi(width(result)) << " operator()([[maybe_unused]] const Columns &columns, [[maybe_unused]] std::size_t index";
  for (auto arg : llvm::enumerate(body.getArguments())) {
    if (!fields.empty() && arg.index() == 0) continue;
    if (arg.index()) os << ", ";
    os << "[[maybe_unused]] " << abi(width(arg.value())) << " input" << arg.index();
  }
  os << (fields.empty() ? ") {\n" : ") const {\n");
  for (auto arg : llvm::enumerate(body.getArguments())) {
    if ((!fields.empty() && arg.index() == 0) || arg.value().use_empty()) continue;
    os << "  const " << type(width(arg.value())) << " arg" << arg.index() << "{input" << arg.index() << "};\n";
  }
  os << code.str() << "  return " << names[result] << (width(result) <= 64 ? ".to_uint64()" : "") << ";\n}\n";
  if (!fields.empty()) os << "};\n";
  return success();
}

namespace {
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

} // namespace

LogicalResult ExportCpp::emitFunction(hw::HWModuleOp module,
                                      llvm::raw_ostream &os,
                                      llvm::ArrayRef<unsigned> fields) {
  if (requiresBits(module)) return emitBitsFunction(module, os, fields);
  return emitNativeFunction(module, os, fields);
}
