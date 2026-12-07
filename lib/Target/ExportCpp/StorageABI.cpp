// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "StorageABI.h"
#include "circt/Target/ExportCpp.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include <limits>
#include <set>
#include <tuple>

using namespace llvm;
using namespace circt::ExportCpp;
StorageResultPacking::StorageResultPacking(ArrayRef<unsigned> widths) {
  unsigned next = 0;
  for (unsigned width : widths) {
    if (next % 64 && next % 64 + width > 64)
      next += 64 - next % 64;
    fields.push_back({width, next});
    next += width;
  }
  words = (next + 63) / 64;
}
std::string circt::ExportCpp::storageSymbol(StringRef kind, uint64_t storage) {
  return ("intention_storage_" + kind + "_" + Twine(storage)).str();
}
namespace circt::ExportCpp {
bool fromJSON(const json::Value &value, StoragePort &port, json::Path path) {
  json::ObjectMapper map(value, path);
  int64_t width = 0;
  if (!map || !map.map("name", port.name) || !map.map("width", width))
    return false;
  if (width <= 0 || width > std::numeric_limits<int>::max() ||
      port.name.empty() ||
      (!isAlpha(port.name.front()) && port.name.front() != '_') ||
      !llvm::all_of(port.name, [](char c) { return isAlnum(c) || c == '_'; })) {
    path.report("invalid Storage port name or width");
    return false;
  }
  port.width = width;
  return true;
}
} // namespace circt::ExportCpp
namespace {
unsigned words(unsigned width) { return (width + 63) / 64; }
// Pin binding order is frontend metadata; positional DPI order is
// backend-owned.
std::vector<StoragePort> orderCyclePorts(std::vector<StoragePort> ports) {
  const auto number = [](StringRef text) {
    uint64_t value = 0;
    return text.getAsInteger(10, value) ? std::numeric_limits<uint64_t>::max()
                                        : value;
  };
  const auto key = [&](const StoragePort &port) {
    using Key = std::tuple<unsigned, uint64_t, unsigned, uint64_t, std::string>;
    StringRef name(port.name);
    if (name == "reset")
      return Key{0, 0, 0, 0, {}};
    bool function = name.consume_front("function_");
    unsigned kind = 0;
    if (name.consume_front("guard_"))
      kind = 0;
    else if (name.consume_front(function ? "parameter_" : "index_"))
      kind = 1;
    else if (name.consume_front("value_"))
      kind = 2;
    else
      return Key{3, 0, 0, 0, port.name};
    auto pieces = name.split('_');
    return Key{function ? 2 : 1, number(pieces.first), kind,
               pieces.second.empty() ? 0 : number(pieces.second), port.name};
  };
  llvm::sort(ports, [&](auto &a, auto &b) { return key(a) < key(b); });
  return ports;
}

std::vector<StoragePort> expand(ArrayRef<StoragePort> ports) {
  std::vector<StoragePort> result;
  for (auto &port : ports) {
    if (port.width <= 64) {
      result.push_back(port);
      continue;
    }
    for (unsigned i = 0; i < words(port.width); ++i)
      result.push_back({port.name + "_word_" + std::to_string(i),
                        std::min(64u, port.width - i * 64)});
  }
  return result;
}
std::string join(ArrayRef<std::string> names, StringRef separator = ", ") {
  return llvm::join(names, separator);
}
std::string svArguments(ArrayRef<StoragePort> ports) {
  std::string result;
  for (auto &word : expand(ports))
    result += ", input " +
              std::string(word.width == 1 ? "bit " : "longint unsigned ") +
              word.name;
  return result;
}
std::string svValues(ArrayRef<StoragePort> ports) {
  std::string result;
  for (auto &port : ports) {
    if (port.width <= 64)
      result += ", " + (port.width == 1 ? port.name : "64'(" + port.name + ")");
    else
      for (unsigned i = 0; i < words(port.width); ++i) {
        auto size = std::min(64u, port.width - i * 64);
        auto slice = port.name + "[" + std::to_string(i * 64 + size - 1) + ":" +
                     std::to_string(i * 64) + "]";
        result += ", " + (size == 1 ? slice : "64'(" + slice + ")");
      }
  }
  return result;
}
std::vector<StoragePort> named(StringRef prefix, ArrayRef<int64_t> widths) {
  std::vector<StoragePort> ports;
  for (unsigned i = 0; i < widths.size(); ++i)
    ports.push_back({(prefix + Twine(i)).str(), unsigned(widths[i])});
  return ports;
}
struct Bridge {
  std::string kind;
  int64_t storage = 0, op = 0, function = 0;
  int64_t width = 0, count = 0;
  bool overflow = false;
  std::vector<int64_t> parameters, results;
  std::vector<StoragePort> ports;
  std::vector<std::string> guards;
};
bool fromJSON(const json::Value &value, Bridge &bridge, json::Path path) {
  json::ObjectMapper map(value, path);
  const auto id = [&](StringRef key, int64_t &out, bool optional = false) {
    auto *object = value.getAsObject();
    auto *field = object ? object->get(key) : nullptr;
    if (!field && optional)
      return true;
    if (field) {
      if (auto text = field->getAsString()) {
        if (!text->getAsInteger(10, out))
          return true;
      } else if (auto number = field->getAsInteger()) {
        out = *number;
        return true;
      }
    }
    path.field(key).report("expected Storage integer identity");
    return false;
  };
  return map && map.map("kind", bridge.kind) && id("storage", bridge.storage) &&
         id("op", bridge.op, true) && id("function", bridge.function, true) &&
         map.mapOptional("width", bridge.width) &&
         map.mapOptional("count", bridge.count) &&
         map.mapOptional("overflow", bridge.overflow) &&
         map.mapOptional("parameters", bridge.parameters) &&
         map.mapOptional("results", bridge.results) &&
         map.mapOptional("ports", bridge.ports) &&
         map.mapOptional("guards", bridge.guards);
}
std::string readBridge(const Bridge &bridge, StringRef name) {
  const bool batch = bridge.kind == "batch";
  const unsigned count = batch ? bridge.count : 1;
  const bool field = bridge.kind == "read_field";
  auto symbol = storageSymbol(batch   ? "read_batch"
                              : field ? "read_field"
                                      : "read",
                              bridge.storage);
  if (field)
    symbol += "_" + std::to_string(bridge.op);
  std::string ports, args, locals, call = "epoch", outputs;
  if (!batch && bridge.width <= 64)
    return "module " + name.str() +
           "(input epoch, input [63:0] index, output logic [" +
           std::to_string(bridge.width - 1) +
           ":0] value);\n"
           "  import \"DPI-C\" function longint unsigned " +
           symbol +
           "(input longint unsigned index, input bit epoch);\n  always_comb "
           "begin\n    value = " +
           symbol + "(index, epoch);\n  end\nendmodule\n";
  if (!batch) {
    call = "index, epoch";
    args = "input longint unsigned index, input bit epoch";
  } else
    args = "input bit epoch";
  for (unsigned i = 0; i < count; ++i) {
    auto width =
        batch && !bridge.results.empty() ? bridge.results[i] : bridge.width;
    auto index = batch ? "index_" + std::to_string(i) : "index";
    auto value = batch ? "value_" + std::to_string(i) : "value";
    ports += ", input [63:0] " + index + ", output logic [" +
             std::to_string(width - 1) + ":0] " + value;
    if (batch) {
      args += ", input longint unsigned " + index;
      call += ", " + index;
    }
    std::vector<std::string> names;
    for (unsigned j = 0; j < words(width); ++j) {
      auto bits = "bits_" + std::to_string(i) +
                  (width > 64 && batch ? "_word_" + std::to_string(j)
                   : !batch            ? "_" + std::to_string(j)
                                       : "");
      names.push_back(bits);
      args += ", output longint unsigned " + bits;
      locals += "  longint unsigned " + bits + ";\n";
      call += ", " + bits;
    }
    std::reverse(names.begin(), names.end());
    outputs += "    " + value + " = {" + join(names) + "};\n";
  }
  return "module " + name.str() + "(input epoch" + ports +
         ");\n  import \"DPI-C\" function void " + symbol + "(" + args +
         ");\n" + locals + "  always_comb begin\n    " + symbol + "(" + call +
         ");\n" + outputs + "  end\nendmodule\n";
}
std::string queryBridge(const Bridge &bridge, StringRef name) {
  StorageResultPacking packing(
      std::vector<unsigned>(bridge.results.begin(), bridge.results.end()));
  auto params = named("parameter_", bridge.parameters);
  auto symbol =
      storageSymbol("query", bridge.storage) + "_" + std::to_string(bridge.op);
  std::string ports, locals, args = svArguments(params),
                             call = svValues(params), outputs, zeros;
  for (auto &port : params)
    ports += ", input [" + std::to_string(port.width - 1) + ":0] " + port.name;
  for (unsigned i = 0; i < packing.words; ++i) {
    auto n = std::to_string(i);
    ports += ", output logic [63:0] word_" + n;
    locals += "  longint unsigned bits_" + n + ";\n";
    args += ", output longint unsigned bits_" + n;
    call += ", bits_" + n;
    outputs += "      word_" + n + " = bits_" + n + ";\n";
    zeros += "      word_" + n + " = 64'd0;\n";
  }
  if (bridge.overflow)
    ports += ", output bit overflow";
  else
    locals += "  bit overflow;\n";
  return "module " + name.str() + "(input epoch, input active" + ports +
         ");\n"
         "  import \"DPI-C\" function void " +
         symbol + "(input bit epoch" + args + ", output bit overflow);\n" +
         locals + "  always_comb begin\n    if (active) begin\n      " +
         symbol + "(epoch" + call + ", overflow);\n" + outputs +
         "    end else begin\n" + zeros +
         "      overflow = 0;\n    end\n  end\nendmodule\n";
}
std::string cycleBridge(const Bridge &bridge, StringRef name) {
  auto symbol = storageSymbol("cycle", bridge.storage);
  std::string ports;
  for (auto &port : ArrayRef<StoragePort>(bridge.ports).drop_front())
    ports +=
        ", input " +
        (port.width == 1 ? "" : "[" + std::to_string(port.width - 1) + ":0] ") +
        port.name;
  auto active = bridge.guards.empty() ? "1'b0" : join(bridge.guards, " || ");
  return "module " + name.str() +
         "(input clock, input reset, output bit epoch" + ports +
         ");\n"
         "  import \"DPI-C\" function void " +
         symbol + "(input bit epoch" + svArguments(bridge.ports) +
         ");\n"
         "  initial epoch = 0;\n  always @(posedge clock) begin\n    if (" +
         active + ") begin\n    " + symbol + "(epoch" + svValues(bridge.ports) +
         ");\n    epoch <= ~epoch;\n    end\n  end\nendmodule\n";
}
} // namespace
std::string circt::ExportCpp::storageCppArguments(ArrayRef<StoragePort> ports) {
  std::string result;
  for (auto &word : expand(ports))
    result += ", " +
              std::string(word.width == 1 ? "svBit " : "unsigned long long ") +
              word.name;
  return result;
}
std::string circt::ExportCpp::storageCppAliases(ArrayRef<StoragePort> ports) {
  std::string result;
  for (auto &port : ports)
    if (port.width > 64) {
      std::vector<std::string> names;
      for (unsigned i = 0; i < words(port.width); ++i)
        names.push_back(port.name + "_word_" + std::to_string(i));
      result += "  const auto " + port.name + " = intention::Bits<" +
                std::to_string(port.width) +
                ">::from_words(std::array<std::uint64_t, " +
                std::to_string(names.size()) + ">{{" + join(names) + "}});\n";
    }
  return result;
}
std::vector<StoragePort>
circt::ExportCpp::storageCyclePorts(const StorageDescriptor &storage) {
  std::vector<StoragePort> ports{{"reset", 1}};
  unsigned index = 0;
  for (auto &op : storage.operations)
    if (op.kind == "WriteOp" || op.kind == "WriteFieldOp") {
      auto suffix = std::to_string(index++);
      ports.push_back({"guard_" + suffix, 1});
      ports.push_back({"index_" + suffix, storage.values.at(op.index).width});
      ports.push_back({"value_" + suffix, storage.values.at(op.value).width});
    }
  for (auto &op : storage.operations) {
    auto suffix = std::to_string(op.id);
    if (op.kind == "UpdateOp" || op.kind == "UpdateFieldOp" ||
        op.kind == "CamWriteOp")
      ports.push_back({"function_guard_" + suffix, 1});
    if (op.kind == "CamWriteOp" || op.kind == "UpdateOp" ||
        op.kind == "UpdateFieldOp") {
      for (unsigned i = 0; i < op.parameters.size(); ++i)
        ports.push_back(
            {"function_parameter_" + suffix + "_" + std::to_string(i),
             storage.values.at(op.parameters[i]).width});
      if (op.kind == "CamWriteOp")
        ports.push_back(
            {"function_value_" + suffix, storage.values.at(op.value).width});
    }
  }
  return orderCyclePorts(std::move(ports));
}
Expected<json::Object>
circt::ExportCpp::storageBridge(const json::Value &request) {
  Bridge bridge;
  json::Path::Root path;
  if (!fromJSON(request, bridge, path))
    return path.getError();
  auto positive = [](int64_t width) {
    return width > 0 && width <= std::numeric_limits<int>::max();
  };
  if (bridge.storage < 0 || bridge.op < 0 || bridge.function < 0)
    return createStringError(inconvertibleErrorCode(),
                             "invalid Storage bridge identity");
  if (!llvm::all_of(bridge.parameters, positive) ||
      !llvm::all_of(bridge.results, positive))
    return createStringError(inconvertibleErrorCode(),
                             "invalid Storage bridge width");
  uint64_t total = 0;
  for (auto width : bridge.results)
    total += uint64_t(width) + 63;
  if (total > unsigned(std::numeric_limits<int>::max()))
    return createStringError(inconvertibleErrorCode(),
                             "Storage result packing overflow");
  std::set<std::string> portNames;
  for (auto &port : bridge.ports)
    if (!portNames.insert(port.name).second)
      return createStringError(inconvertibleErrorCode(),
                               "duplicate Storage bridge port");
  for (auto &guard : bridge.guards)
    if (!llvm::any_of(bridge.ports,
                      [&](auto &p) { return p.name == guard && p.width == 1; }))
      return createStringError(inconvertibleErrorCode(),
                               "invalid Storage cycle guard");
  if (bridge.kind == "cycle")
    bridge.ports = orderCyclePorts(std::move(bridge.ports));
  std::string name, source;
  if (bridge.kind == "read" || bridge.kind == "read_field" ||
      bridge.kind == "batch") {
    if ((bridge.results.empty() && !positive(bridge.width)) ||
        (bridge.kind == "batch" &&
         (!positive(bridge.count) ||
          (!bridge.results.empty() &&
           bridge.results.size() != unsigned(bridge.count)))) ||
        (bridge.kind != "batch" && !positive(bridge.width)))
      return createStringError(inconvertibleErrorCode(),
                               "invalid Storage read bridge");
    name = bridge.kind != "batch"
               ? "StorageReadBridge_" + std::to_string(bridge.storage) + "_" +
                     std::to_string(bridge.op)
               : "StorageReadBatchBridge_" + std::to_string(bridge.storage);
    source = readBridge(bridge, name);
  } else if (bridge.kind == "query" && !bridge.results.empty()) {
    name = "StorageFunctionQuery_" + std::to_string(bridge.storage) + "_" +
           std::to_string(bridge.op) + "_fn_" + std::to_string(bridge.function);
    source = queryBridge(bridge, name);
  } else if (bridge.kind == "cycle" && !bridge.ports.empty() &&
             bridge.ports.front().name == "reset" &&
             bridge.ports.front().width == 1) {
    name = "StorageCycleBridge_" + std::to_string(bridge.storage);
    source = cycleBridge(bridge, name);
  } else
    return createStringError(inconvertibleErrorCode(),
                             "invalid Storage bridge kind or ports");
  StorageResultPacking packing(
      std::vector<unsigned>(bridge.results.begin(), bridge.results.end()));
  json::Array fields;
  for (auto &field : packing.fields)
    fields.push_back(
        json::Object{{"width", field.width}, {"offset", field.offset}});
  return json::Object{{"name", name},
                      {"source", source},
                      {"words", packing.words},
                      {"fields", std::move(fields)}};
}
mlir::LogicalResult circt::ExportCpp::exportCppStorageABI(StringRef input,
                                                          raw_ostream &os) {
  auto json = json::parse(input);
  if (!json) {
    errs() << toString(json.takeError()) << "\n";
    return mlir::failure();
  }
  auto bridge = storageBridge(*json);
  if (!bridge) {
    errs() << toString(bridge.takeError()) << "\n";
    return mlir::failure();
  }
  os << formatv("{0:2}", json::Value(std::move(*bridge)));
  return mlir::success();
}
