//===- DPI.cpp - Shared DPI-C port, packing, and formatting utilities -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "IntentionInternals.h"
#include "circt/Target/ExportCpp.h"
#include "llvm/ADT/StringExtras.h"
#include <algorithm>
#include <string>
#include <vector>

using namespace circt;
using namespace circt::ExportCpp;
using namespace circt::intention;
using namespace llvm;

IntentionResultPacking::IntentionResultPacking(ArrayRef<unsigned> widths) {
  unsigned next = 0;
  for (unsigned width : widths) {
    if (next % 64 && next % 64 + width > 64)
      next += 64 - next % 64;
    fields.push_back({width, next});
    next += width;
  }
  words = bitWords(next);
}

std::vector<IntentionPort>
circt::intention::expandWidePorts(ArrayRef<IntentionPort> ports) {
  std::vector<IntentionPort> result;
  for (const auto &port : ports) {
    if (port.width <= nativeIntegerWidth) {
      result.push_back(port);
      result.back().source = port.name;
      result.back().bits = port.width;
      continue;
    }
    for (unsigned i = 0; i < bitWords(port.width); ++i) {
      unsigned sliceWidth = std::min(nativeIntegerWidth, port.width - i * 64);
      IntentionPort slice;
      slice.name = port.name + "_word_" + std::to_string(i);
      slice.width = sliceWidth;
      slice.output = port.output;
      slice.source = port.name;
      slice.offset = i * 64;
      slice.bits = sliceWidth;
      result.push_back(std::move(slice));
    }
  }
  return result;
}

std::string
circt::intention::formatCppDpiArguments(ArrayRef<IntentionPort> ports) {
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
circt::intention::formatCppWideAliases(ArrayRef<IntentionPort> ports,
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

std::string
circt::intention::formatSvDpiArguments(ArrayRef<IntentionPort> ports) {
  std::string result;
  for (const auto &port : ports) {
    if (!result.empty())
      result += ", ";
    result += std::string(port.output ? "output " : "input ") +
              (port.width == 1 ? "bit " : "longint unsigned ") + port.name;
  }
  return result;
}

std::string
circt::intention::formatSvDpiValues(ArrayRef<IntentionPort> arguments) {
  std::string result;
  for (const auto &argument : arguments) {
    if (argument.output || argument.source.empty())
      continue;
    auto value = argument.source;
    if (argument.source != argument.name)
      value += "[" + std::to_string(argument.offset + argument.bits - 1) + ":" +
               std::to_string(argument.offset) + "]";
    result += ", " + (argument.bits == 1 ? value : "64'(" + value + ")");
  }
  return result;
}
