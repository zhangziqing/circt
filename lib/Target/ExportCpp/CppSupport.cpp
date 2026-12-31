//===- CppSupport.cpp - Shared C++17 formatting and runtime helpers -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CppSupport.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include <string>

using namespace circt;
using namespace circt::ExportCpp;
using namespace llvm;
using namespace mlir;

std::string ExportCpp::maskForWidth(unsigned width) {
  if (width == nativeIntegerWidth)
    return "~std::uint64_t{0}";
  return "((std::uint64_t{1} << " + std::to_string(width) +
         ") - std::uint64_t{1})";
}

std::string ExportCpp::signBitForWidth(unsigned width) {
  return "(std::uint64_t{1} << " + std::to_string(width - 1) + ")";
}

std::string ExportCpp::bitsType(unsigned width) {
  return "intention::Bits<" + std::to_string(width) + ">";
}

std::string ExportCpp::abiType(unsigned width) {
  return width <= nativeIntegerWidth ? "std::uint64_t" : bitsType(width);
}

static bool isCXXKeyword(StringRef name) {
  static constexpr StringLiteral keywords[] = {
      "alignas",     "alignof",      "and",          "and_eq",
      "asm",         "auto",         "bitand",       "bitor",
      "bool",        "break",        "case",         "catch",
      "char",        "char16_t",     "char32_t",     "class",
      "compl",       "concept",      "const",        "consteval",
      "constexpr",   "constinit",    "const_cast",   "continue",
      "co_await",    "co_return",    "co_yield",     "decltype",
      "default",     "delete",       "do",           "double",
      "dynamic_cast","else",         "enum",         "explicit",
      "export",      "extern",       "false",        "float",
      "for",         "friend",       "goto",         "if",
      "import",      "inline",       "int",          "long",
      "module",      "mutable",      "namespace",    "new",
      "noexcept",    "not",          "not_eq",       "nullptr",
      "operator",    "or",           "or_eq",        "private",
      "protected",   "public",       "register",     "reinterpret_cast",
      "requires",    "return",       "short",        "signed",
      "sizeof",      "static",       "static_assert","static_cast",
      "struct",      "switch",       "synchronized", "template",
      "this",        "thread_local", "throw",        "true",
      "try",         "typedef",      "typeid",       "typename",
      "union",       "unsigned",     "using",        "virtual",
      "void",        "volatile",     "wchar_t",      "while",
      "xor",         "xor_eq"};
  return llvm::is_contained(keywords, name);
}

bool ExportCpp::isCppIdentifier(StringRef name) {
  if (name.empty() || name.front() == '_' || name.contains("__"))
    return false;
  auto isStart = [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  };
  auto isContinue = [&](char c) {
    return isStart(c) || isDigit(c) || c == '_';
  };
  return isStart(name.front()) && llvm::all_of(name.drop_front(), isContinue) &&
         !isCXXKeyword(name) && name != "std" && name != "main";
}

bool ExportCpp::isMetadataOperation(Operation &op) {
  // FIRRTL lowering retains this documentation-only object-model declaration.
  return op.getName().getStringRef() == "om.class";
}

void ExportCpp::emitBitsRuntime(raw_ostream &os) {
  static constexpr const char runtime[] =
#include "Runtime.inc"
      ;
  os << runtime << "\n";
}
