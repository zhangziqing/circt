// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Emitter.h"
#include "circt/Target/ExportCpp.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include <tuple>

using namespace llvm;
using namespace circt::ExportCpp;

static unsigned words(unsigned width) { return (width + 63) / 64; }
static std::string join(ArrayRef<std::string> names,
                        StringRef separator = ", ") {
  return llvm::join(names, separator);
}
static std::string svArguments(ArrayRef<IntentionPort> ports) {
  std::string result;
  for (auto &port : ports) {
    if (!result.empty())
      result += ", ";
    result += std::string(port.output ? "output " : "input ") +
              (port.width == 1 ? "bit " : "longint unsigned ") + port.name;
  }
  return result;
}
static std::string svValues(ArrayRef<IntentionPort> arguments) {
  std::string result;
  for (auto &argument : arguments) {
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
static std::string readBridge(const IntentionBridge &bridge, StringRef name) {
  const bool batch = bridge.kind == IntentionBridgeKind::Batch;
  const unsigned count = batch ? bridge.results.size() : 1;
  const auto &symbol = bridge.symbol;
  std::string ports, locals, call = "epoch", outputs;
  if (!batch && bridge.width <= 64)
    return "module " + name.str() +
           "(input epoch, input [63:0] index, output logic [" +
           std::to_string(bridge.width - 1) +
           ":0] value);\n"
           "  import \"DPI-C\" function longint unsigned " +
           symbol + "(" + svArguments(bridge.arguments) +
           ");\n  always_comb "
           "begin\n    value = " +
           std::to_string(bridge.width) + "'(" + symbol +
           "(index, epoch));\n  end\nendmodule\n";
  if (!batch) {
    call = "index, epoch";
  }
  for (unsigned i = 0; i < count; ++i) {
    auto width = batch ? bridge.results[i] : bridge.width;
    auto index = batch ? "index_" + std::to_string(i) : "index";
    auto value = batch ? "value_" + std::to_string(i) : "value";
    ports += ", input [63:0] " + index + ", output logic [" +
             std::to_string(width - 1) + ":0] " + value;
    if (batch) {
      call += ", " + index;
    }
    std::vector<std::string> names;
    for (unsigned j = 0; j < words(width); ++j) {
      auto bits = "bits_" + std::to_string(i) +
                  (width > 64 && batch ? "_word_" + std::to_string(j)
                   : !batch            ? "_" + std::to_string(j)
                                       : "");
      names.push_back(bits);
      locals += "  longint unsigned " + bits + ";\n";
      call += ", " + bits;
    }
    std::reverse(names.begin(), names.end());
    outputs += "    " + value + " = " + std::to_string(width) + "'({" +
               join(names) + "});\n";
  }
  return "module " + name.str() + "(input epoch" + ports +
         ");\n  import \"DPI-C\" function void " + symbol + "(" +
         svArguments(bridge.arguments) + ");\n" + locals +
         "  always_comb begin\n    " + symbol + "(" + call + ");\n" + outputs +
         "  end\nendmodule\n";
}
static std::string queryBridge(const IntentionBridge &bridge, StringRef name) {
  const auto &packing = bridge.packing;
  auto &params = bridge.ports;
  const auto &symbol = bridge.symbol;
  std::string ports, locals, call = svValues(bridge.arguments), outputs, zeros;
  for (auto &port : params)
    ports += ", input [" + std::to_string(port.width - 1) + ":0] " + port.name;
  for (unsigned i = 0; i < packing.words; ++i) {
    auto n = std::to_string(i);
    ports += ", output logic [63:0] word_" + n;
    locals += "  longint unsigned bits_" + n + ";\n";
    call += ", bits_" + n;
    outputs += "    word_" + n + " = bits_" + n + ";\n";
    zeros += "    bits_" + n + " = 64'd0;\n";
  }
  if (bridge.overflow)
    ports += ", output bit overflow";
  else
    locals += "  bit overflow;\n";
  return "module " + name.str() + "(input epoch, input active" + ports +
         ");\n"
         "  import \"DPI-C\" function void " +
         symbol + "(" + svArguments(bridge.arguments) + ");\n" + locals +
         "  always_comb begin\n" + zeros +
         "    overflow = 0;\n    if (active) begin\n      " + symbol +
         "(epoch" + call + ", overflow);\n    end\n" + outputs +
         "  end\nendmodule\n";
}
static std::string cycleBridge(const IntentionBridge &bridge, StringRef name) {
  const auto &symbol = bridge.symbol;
  std::string ports;
  for (auto &port : ArrayRef<IntentionPort>(bridge.ports).drop_front())
    ports +=
        ", input " +
        (port.width == 1 ? "" : "[" + std::to_string(port.width - 1) + ":0] ") +
        port.name;
  auto active = bridge.guards.empty() ? "1'b0" : join(bridge.guards, " || ");
  return "module " + name.str() +
         "(input clock, input reset, output bit epoch" + ports +
         ");\n"
         "  import \"DPI-C\" function void " +
         symbol + "(" + svArguments(bridge.arguments) +
         ");\n"
         "  initial epoch = 0;\n  always @(posedge clock) begin\n    if (" +
         active + ") begin\n    " + symbol + "(epoch" +
         svValues(bridge.arguments) +
         ");\n    epoch <= ~epoch;\n    end\n  end\nendmodule\n";
}
std::string circt::ExportCpp::emitIntentionBridge(const IntentionBridge &bridge,
                                                  StringRef name) {
  if (bridge.kind == IntentionBridgeKind::Read ||
      bridge.kind == IntentionBridgeKind::ReadField ||
      bridge.kind == IntentionBridgeKind::Batch)
    return readBridge(bridge, name);
  if (bridge.kind == IntentionBridgeKind::Query)
    return queryBridge(bridge, name);
  return cycleBridge(bridge, name);
}
