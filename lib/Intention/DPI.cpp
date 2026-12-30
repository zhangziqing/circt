//===- DPI.cpp - Shared DPI-C port and formatting utilities ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Storage/Emitter.h"
#include "circt/Target/ExportCpp.h"
#include "llvm/ADT/StringExtras.h"
#include <string>
#include <vector>

using namespace circt;
using namespace circt::ExportCpp;
using namespace llvm;

std::string
circt::ExportCpp::intentionCppArguments(ArrayRef<IntentionPort> ports) {
  std::string result;
  for (const auto &port : ports) {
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
  for (const auto &port : ports) {
    if (port.output || port.width <= nativeIntegerWidth)
      continue;
    std::vector<std::string> names;
    for (const auto &argument : arguments)
      if (!argument.output && argument.source == port.name)
        names.push_back(argument.name);
    result += "  const auto " + port.name + " = " + bitsType(port.width) +
              "::from_words(std::array<std::uint64_t, " +
              std::to_string(names.size()) + ">{{" + llvm::join(names, ", ") +
              "}});\n";
  }
  return result;
}
