//===- StorageBridge.cpp - Storage SV bridge and FIRRTL composition -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Storage/StorageInternals.h"
#include "circt/Dialect/FIRRTL/AnnotationDetails.h"
#include "circt/Dialect/Intention/StorageOps.h"
#include "circt/Target/ExportCpp.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/Twine.h"
#include <limits>
#include <map>
#include <tuple>

using namespace circt;
using namespace circt::ExportCpp;
using namespace circt::firrtl;
using namespace mlir;

std::vector<IntentionPort> IntentionBridge::getModulePorts() const {
  if (kind == "cycle") {
    IntentionPort clock{"clock", 1};
    clock.isClock = true;
    std::vector<IntentionPort> result{
        std::move(clock), {"reset", 1}, {"epoch", 1, true}};
    llvm::append_range(result, ArrayRef<IntentionPort>(ports).drop_front());
    return result;
  }
  std::vector<IntentionPort> result{{"epoch", 1}};
  if (kind == "query") {
    result.push_back({"active", 1});
    llvm::append_range(result, ports);
    for (unsigned i = 0; i < packing.words; ++i)
      result.push_back({"word_" + std::to_string(i), 64, true});
    if (overflow)
      result.push_back({"overflow", 1, true});
    return result;
  }
  bool batch = kind == "batch";
  for (unsigned i = 0, end = batch ? count : 1; i < end; ++i) {
    auto suffix = batch ? "_" + std::to_string(i) : "";
    auto bits = batch && !results.empty() ? results[i] : width;
    result.push_back({"index" + suffix, 64});
    result.push_back({"value" + suffix, unsigned(bits), true});
  }
  return result;
}

static std::string svModulePorts(const IntentionBridge &bridge) {
  std::string result;
  for (auto &port : bridge.getModulePorts()) {
    if (!result.empty())
      result += ", ";
    result += port.output ? "output " : "input ";
    bool bit = port.output && (port.name == "epoch" || port.name == "overflow");
    if (bit)
      result += "bit ";
    else if (port.output)
      result += "logic ";
    if (!bit && (port.output || port.width > 1 ||
                 (bridge.kind == "query" && port.name != "epoch" &&
                  port.name != "active")))
      result += "[" + std::to_string(port.width - 1) + ":0] ";
    result += port.name;
  }
  return result;
}

static std::string join(ArrayRef<std::string> names,
                        StringRef separator = ", ") {
  return llvm::join(names, separator);
}
static std::string readBridge(const IntentionBridge &bridge, StringRef name) {
  const bool batch = bridge.kind == "batch";
  const unsigned count = batch ? bridge.count : 1;
  const auto &symbol = bridge.symbol;
  std::string locals, call = "epoch", outputs;
  if (!batch && bridge.width <= 64)
    return "module " + name.str() + "(" + svModulePorts(bridge) +
           ");\n"
           "  import \"DPI-C\" function longint unsigned " +
           symbol + "(" + formatSvDpiArguments(bridge.arguments) +
           ");\n  always_comb "
           "begin\n    value = " +
           std::to_string(bridge.width) + "'(" + symbol +
           "(index, epoch));\n  end\nendmodule\n";
  if (!batch) {
    call = "index, epoch";
  }
  for (unsigned i = 0; i < count; ++i) {
    auto width =
        batch && !bridge.results.empty() ? bridge.results[i] : bridge.width;
    auto value = batch ? "value_" + std::to_string(i) : "value";
    if (batch) {
      call += ", index_" + std::to_string(i);
    }
    std::vector<std::string> names;
    for (unsigned j = 0; j < bitWords(width); ++j) {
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
  return "module " + name.str() + "(" + svModulePorts(bridge) +
         ");\n  import \"DPI-C\" function void " + symbol + "(" +
         formatSvDpiArguments(bridge.arguments) + ");\n" + locals +
         "  always_comb begin\n    " + symbol + "(" + call + ");\n" + outputs +
         "  end\nendmodule\n";
}
static std::string queryBridge(const IntentionBridge &bridge, StringRef name) {
  const auto &packing = bridge.packing;
  const auto &symbol = bridge.symbol;
  std::string locals, call = formatSvDpiValues(bridge.arguments), outputs,
                      zeros;
  for (unsigned i = 0; i < packing.words; ++i) {
    auto n = std::to_string(i);
    locals += "  longint unsigned bits_" + n + ";\n";
    call += ", bits_" + n;
    outputs += "    word_" + n + " = bits_" + n + ";\n";
    zeros += "    bits_" + n + " = 64'd0;\n";
  }
  if (!bridge.overflow)
    locals += "  bit overflow;\n";
  return "module " + name.str() + "(" + svModulePorts(bridge) +
         ");\n"
         "  import \"DPI-C\" function void " +
         symbol + "(" + formatSvDpiArguments(bridge.arguments) + ");\n" +
         locals + "  always_comb begin\n" + zeros +
         "    overflow = 0;\n    if (active) begin\n      " + symbol +
         "(epoch" + call + ", overflow);\n    end\n" + outputs +
         "  end\nendmodule\n";
}
static std::string cycleBridge(const IntentionBridge &bridge, StringRef name) {
  const auto &symbol = bridge.symbol;
  auto active = bridge.guards.empty() ? "1'b0" : join(bridge.guards, " || ");
  return "module " + name.str() + "(" + svModulePorts(bridge) +
         ");\n"
         "  import \"DPI-C\" function void " +
         symbol + "(" + formatSvDpiArguments(bridge.arguments) +
         ");\n"
         "  initial epoch = 0;\n  always @(posedge clock) begin\n    if (" +
         active + ") begin\n    " + symbol + "(epoch" +
         formatSvDpiValues(bridge.arguments) +
         ");\n    epoch <= ~epoch;\n    end\n  end\nendmodule\n";
}
std::string circt::ExportCpp::emitIntentionBridge(const IntentionBridge &bridge,
                                                  StringRef name) {
  if (bridge.kind == "read" || bridge.kind == "read_field" ||
      bridge.kind == "batch")
    return readBridge(bridge, name);
  if (bridge.kind == "query")
    return queryBridge(bridge, name);
  return cycleBridge(bridge, name);
}

static std::string storageSymbol(StringRef kind, uint64_t storage) {
  return ("intention_storage_" + kind + "_" + llvm::Twine(storage)).str();
}

// Pin binding order is frontend metadata; positional DPI order is
// backend-owned.
static std::vector<IntentionPort>
orderCyclePorts(std::vector<IntentionPort> ports) {
  const auto number = [](StringRef text) {
    uint64_t value = 0;
    return text.getAsInteger(10, value) ? std::numeric_limits<uint64_t>::max()
                                        : value;
  };
  const auto key = [&](const IntentionPort &port) {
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

static llvm::Error validateStorageBridgeRequest(IntentionBridge &bridge) {
  auto positive = [](int64_t width) {
    return width > 0 && width <= std::numeric_limits<int>::max();
  };
  if (bridge.storage < 0 || bridge.op < 0 || bridge.function < 0)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "invalid Storage bridge identity");
  if (!llvm::all_of(bridge.parameters, positive) ||
      !llvm::all_of(bridge.results, positive))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "invalid Storage bridge width");
  llvm::StringSet<> portNames;
  for (const auto &port : bridge.ports)
    if (!portNames.insert(port.name).second)
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "duplicate Storage bridge port");
  for (const auto &guard : bridge.guards)
    if (!llvm::any_of(bridge.ports,
                      [&](auto &p) { return p.name == guard && p.width == 1; }))
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "invalid Storage cycle guard");
  if (bridge.kind == "cycle")
    bridge.ports = orderCyclePorts(std::move(bridge.ports));
  if (bridge.kind == "read" || bridge.kind == "read_field" ||
      bridge.kind == "batch") {
    if ((bridge.results.empty() && !positive(bridge.width)) ||
        (bridge.kind != "batch" && !positive(bridge.width)) ||
        (bridge.kind == "batch" &&
         (!positive(bridge.count) ||
          (!bridge.results.empty() &&
           bridge.results.size() != unsigned(bridge.count)))))
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "invalid Storage read bridge");
  } else if (bridge.kind == "query" && !bridge.results.empty()) {
    return llvm::Error::success();
  } else if (bridge.kind != "cycle" || bridge.ports.empty() ||
             bridge.ports.front().name != "reset" ||
             bridge.ports.front().width != 1)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "invalid Storage bridge kind or ports");
  return llvm::Error::success();
}

static llvm::Expected<IntentionBridge>
prepareIntentionBridge(IntentionBridge bridge) {
  uint64_t total = 0;
  for (auto width : bridge.results)
    total += uint64_t(width) + 63;
  if (total > unsigned(std::numeric_limits<int>::max()))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "Storage result packing overflow");
  std::string name;
  if (bridge.kind == "read" || bridge.kind == "read_field" ||
      bridge.kind == "batch") {
    name = bridge.kind != "batch"
               ? "StorageReadBridge_" + std::to_string(bridge.storage) + "_" +
                     std::to_string(bridge.op)
               : "StorageReadBatchBridge_" + std::to_string(bridge.storage);
  } else if (bridge.kind == "query") {
    name = "StorageFunctionQuery_" + std::to_string(bridge.storage) + "_" +
           std::to_string(bridge.op) + "_fn_" + std::to_string(bridge.function);
  } else {
    name = "StorageCycleBridge_" + std::to_string(bridge.storage);
  }
  bridge.name = name;
  bridge.packing = IntentionResultPacking(
      std::vector<unsigned>(bridge.results.begin(), bridge.results.end()));
  auto add = [&](std::string portName, unsigned width, bool output = false) {
    bridge.arguments.push_back(
        {std::move(portName), width == 1 ? 1u : 64u, output});
  };
  auto inputs = [&](ArrayRef<IntentionPort> ports) {
    for (const auto &port : expandWidePorts(ports)) {
      add(port.name, port.width, port.output);
      bridge.arguments.back().source = port.source;
      bridge.arguments.back().offset = port.offset;
      bridge.arguments.back().bits = port.bits;
    }
  };
  if (bridge.kind == "read" || bridge.kind == "read_field") {
    bridge.symbol = storageSymbol(bridge.kind, bridge.storage);
    if (bridge.kind == "read_field")
      bridge.symbol += "_" + std::to_string(bridge.op);
    add("index", 64);
    add("epoch", 1);
    if (bridge.width > 64)
      for (unsigned i = 0; i < bitWords(bridge.width); ++i)
        add("word_" + std::to_string(i), 64, true);
  } else {
    add("epoch", 1);
    if (bridge.kind == "batch") {
      bridge.symbol = storageSymbol("read_batch", bridge.storage);
      for (unsigned i = 0; i < bridge.count; ++i) {
        add("index_" + std::to_string(i), 64);
        auto width = bridge.results.empty() ? bridge.width : bridge.results[i];
        for (unsigned j = 0; j < bitWords(width); ++j)
          add("value_" + std::to_string(i) + "_word_" + std::to_string(j), 64,
              true);
      }
    } else if (bridge.kind == "query") {
      bridge.symbol = storageSymbol("query", bridge.storage) + "_" +
                      std::to_string(bridge.op);
      bridge.ports.clear();
      for (unsigned i = 0; i < bridge.parameters.size(); ++i)
        bridge.ports.push_back(
            {"parameter_" + std::to_string(i), unsigned(bridge.parameters[i])});
      inputs(bridge.ports);
      for (unsigned i = 0; i < bridge.packing.words; ++i)
        add("word_" + std::to_string(i), 64, true);
      add("overflow", 1, true);
    } else {
      bridge.symbol = storageSymbol("cycle", bridge.storage);
      inputs(bridge.ports);
    }
  }
  return bridge;
}

llvm::Expected<IntentionBridge>
circt::ExportCpp::readIntentionBridge(intention::BridgeOp request) {
  IntentionBridge bridge;
  bridge.kind = request.getKind().str();
  bridge.storage = request.getStorageAttr().getInt();
  auto integer = [&](StringRef key, int64_t &value) {
    if (auto attr = request->getAttr(key)) {
      auto number = dyn_cast<IntegerAttr>(attr);
      if (!number || !number.getValue().isSignedIntN(64))
        return false;
      value = number.getInt();
    }
    return true;
  };
  auto array = [&](StringRef key, std::vector<int64_t> &values) {
    if (auto attr = request->getAttr(key)) {
      auto numbers = dyn_cast<DenseI64ArrayAttr>(attr);
      if (!numbers)
        return false;
      values.assign(numbers.asArrayRef().begin(), numbers.asArrayRef().end());
    }
    return true;
  };
  if (!integer("op", bridge.op) || !integer("function", bridge.function) ||
      !integer("width", bridge.width) || !integer("count", bridge.count) ||
      !array("parameters", bridge.parameters) ||
      !array("results", bridge.results))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "invalid Storage bridge integer attributes");
  if (auto attr = request->getAttr("overflow")) {
    auto flag = dyn_cast<BoolAttr>(attr);
    if (!flag)
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "invalid Storage overflow flag");
    bridge.overflow = flag.getValue();
  }
  if (auto attr = request->getAttr("ports")) {
    auto ports = dyn_cast<ArrayAttr>(attr);
    if (!ports)
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "expected Storage bridge port array");
    for (auto item : ports) {
      auto port = dyn_cast<DictionaryAttr>(item);
      auto name = port ? port.getAs<StringAttr>("name") : StringAttr();
      auto width = port ? port.getAs<IntegerAttr>("width") : IntegerAttr();
      if (!name || name.getValue().empty() || !width ||
          !width.getValue().isSignedIntN(64) || width.getInt() <= 0 ||
          width.getInt() > std::numeric_limits<int>::max() ||
          !intention::isValidCallbackIdentifier(name.getValue()))
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                       "invalid Storage port name or width");
      bridge.ports.push_back({name.getValue().str(), unsigned(width.getInt())});
    }
  }
  if (auto attr = request->getAttr("guards")) {
    auto guards = dyn_cast<ArrayAttr>(attr);
    if (!guards)
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "expected Storage guard array");
    for (auto item : guards) {
      auto name = dyn_cast<StringAttr>(item);
      if (!name)
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                       "invalid Storage guard name");
      bridge.guards.push_back(name.getValue().str());
    }
  }
  if (auto error = validateStorageBridgeRequest(bridge))
    return std::move(error);
  return prepareIntentionBridge(std::move(bridge));
}

static std::vector<IntentionPort>
storageCyclePorts(const StorageModel &storage) {
  std::vector<IntentionPort> ports{{"reset", 1}};
  unsigned index = 0;
  for (const auto &op : storage.operations)
    if (op.kind == StorageOpKind::Write ||
        op.kind == StorageOpKind::WriteField) {
      auto suffix = std::to_string(index++);
      ports.push_back({"guard_" + suffix, 1});
      ports.push_back({"index_" + suffix, storage.valueWidths.at(op.index)});
      ports.push_back({"value_" + suffix, storage.valueWidths.at(op.value)});
    }
  for (const auto &op : storage.operations) {
    auto suffix = std::to_string(op.id);
    if (op.kind == StorageOpKind::Update ||
        op.kind == StorageOpKind::UpdateField ||
        op.kind == StorageOpKind::CamWrite) {
      ports.push_back({"function_guard_" + suffix, 1});
      for (unsigned i = 0; i < op.parameters.size(); ++i)
        ports.push_back(
            {"function_parameter_" + suffix + "_" + std::to_string(i),
             storage.valueWidths.at(op.parameters[i])});
      if (op.kind == StorageOpKind::CamWrite)
        ports.push_back(
            {"function_value_" + suffix, storage.valueWidths.at(op.value)});
    }
  }
  return orderCyclePorts(std::move(ports));
}

llvm::Expected<std::vector<IntentionBridge>>
circt::ExportCpp::prepareIntentionInterfaces(const StorageModel &storage) {
  std::vector<IntentionBridge> requests;
  std::vector<int64_t> reads;
  for (const auto &op : storage.operations) {
    IntentionBridge bridge;
    bridge.storage = storage.id;
    bridge.op = op.id;
    if (op.kind == StorageOpKind::Read || op.kind == StorageOpKind::ReadField) {
      if (reads.size() == unsigned(std::numeric_limits<int>::max()))
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                       "Storage read batch count overflow");
      bridge.kind = op.kind == StorageOpKind::Read ? "read" : "read_field";
      bridge.width = storageMember(storage.entry, op.path).width;
      reads.push_back(bridge.width);
    } else if (op.kind == StorageOpKind::Foreach ||
               op.kind == StorageOpKind::ForeachField ||
               op.kind == StorageOpKind::CamQuery) {
      bridge.kind = "query";
      bridge.function = op.function;
      bridge.overflow = op.query == "ReadMatches";
      for (auto id : op.parameters)
        bridge.parameters.push_back(storage.valueWidths.at(id));
      for (auto id : op.results)
        bridge.results.push_back(storage.valueWidths.at(id));
    } else
      continue;
    requests.push_back(std::move(bridge));
  }
  if (!reads.empty()) {
    IntentionBridge bridge;
    bridge.storage = storage.id;
    bridge.kind = "batch";
    bridge.count = reads.size();
    bridge.width = storage.entry.width;
    bridge.results = std::move(reads);
    requests.push_back(std::move(bridge));
  }
  IntentionBridge cycle;
  cycle.storage = storage.id;
  cycle.kind = "cycle";
  cycle.ports = storageCyclePorts(storage);
  if (storage.initialized)
    cycle.guards.push_back("reset");
  unsigned write = 0;
  for (const auto &op : storage.operations)
    if (op.kind == StorageOpKind::Write || op.kind == StorageOpKind::WriteField)
      cycle.guards.push_back("guard_" + std::to_string(write++));
  for (const auto &op : storage.operations)
    if (op.kind == StorageOpKind::Update ||
        op.kind == StorageOpKind::UpdateField ||
        op.kind == StorageOpKind::CamWrite)
      cycle.guards.push_back("function_guard_" + std::to_string(op.id));
  requests.push_back(std::move(cycle));
  for (auto &bridge : requests) {
    auto prepared = prepareIntentionBridge(std::move(bridge));
    if (!prepared)
      return prepared.takeError();
    bridge = std::move(*prepared);
  }
  return requests;
}

namespace {

/// Compose captured Storage contracts into their FIRRTL owner modules using
/// shared CircuitComposer primitives.
class StorageComposition {
public:
  explicit StorageComposition(CircuitOp circuit);

  LogicalResult compose(const StorageModel &storage,
                        ArrayRef<IntentionBridge> bridges, bool batchReads);

private:
  llvm::StringMap<Value> instantiateBridge(const IntentionBridge &bridge,
                                           const llvm::StringMap<Value> &inputs,
                                           FModuleOp owner,
                                           ImplicitLocOpBuilder &builder);
  Value composeCycle(const StorageModel &storage, const IntentionBridge &bridge,
                     Value clock, Value reset, FModuleOp owner,
                     const DenseMap<Value, Value> &values,
                     ImplicitLocOpBuilder &builder);
  LogicalResult composeReads(const IntentionBridge &bridge,
                             ArrayRef<Operation *> reads, Value epoch,
                             FModuleOp owner,
                             const DenseMap<Value, Value> &values,
                             ImplicitLocOpBuilder &builder);
  LogicalResult composeQuery(const StorageModel &storage,
                             const IntentionBridge &bridge, Operation *op,
                             StringRef path, Value epoch, FModuleOp owner,
                             const DenseMap<Value, Value> &values,
                             ImplicitLocOpBuilder &builder);

  intention::CircuitComposer composer;
  std::map<std::pair<uint64_t, uint64_t>, StringAttr> overflowTargets;
};

} // namespace

StorageComposition::StorageComposition(CircuitOp circuit) : composer(circuit) {
  if (auto annotations = circuit->getAttrOfType<ArrayAttr>(rawAnnotations)) {
    SmallVector<Attribute> retained;
    for (auto attribute : annotations) {
      auto annotation = cast<DictionaryAttr>(attribute);
      if (annotation.getAs<StringAttr>("class").getValue() ==
          "IntentionModel.IntentionOverflowAnnotation")
        overflowTargets[{annotation.getAs<IntegerAttr>("storage").getInt(),
                         annotation.getAs<IntegerAttr>("op").getInt()}] =
            annotation.getAs<StringAttr>("target");
      else
        retained.push_back(attribute);
    }
    circuit->setAttr(rawAnnotations,
                     ArrayAttr::get(circuit.getContext(), retained));
  }
}

llvm::StringMap<Value> StorageComposition::instantiateBridge(
    const IntentionBridge &bridge, const llvm::StringMap<Value> &inputs,
    FModuleOp owner, ImplicitLocOpBuilder &builder) {
  return composer.instantiateInlineModule(
      bridge.name, emitIntentionBridge(bridge, bridge.name),
      bridge.getModulePorts(), inputs, owner, builder);
}

Value StorageComposition::composeCycle(const StorageModel &storage,
                                       const IntentionBridge &bridge,
                                       Value clock, Value reset,
                                       FModuleOp owner,
                                       const DenseMap<Value, Value> &values,
                                       ImplicitLocOpBuilder &builder) {
  llvm::StringMap<Value> inputs;
  inputs["clock"] = clock;
  inputs["reset"] = reset;
  unsigned write = 0;
  auto declaration = storage.operation;
  for (auto &op : declaration.getBody().front()) {
    if (intention::isStorageWriteOp(&op)) {
      auto suffix = std::to_string(write++);
      inputs["guard_" + suffix] =
          composer.packToUInt(values.lookup(op.getOperand(0)), builder);
      inputs["index_" + suffix] =
          composer.packToUInt(values.lookup(op.getOperand(1)), builder);
      inputs["value_" + suffix] =
          composer.packToUInt(values.lookup(op.getOperand(2)), builder);
    } else if (isa<intention::UpdateOp, intention::UpdateFieldOp,
                   intention::CamWriteOp>(op)) {
      auto id = std::to_string(op.getAttrOfType<IntegerAttr>("id").getInt());
      inputs["function_guard_" + id] =
          composer.packToUInt(values.lookup(op.getOperand(0)), builder);
      bool camWrite = isa<intention::CamWriteOp>(op);
      for (auto [i, parameter] :
           llvm::enumerate(op.getOperands().drop_front(camWrite ? 2 : 1)))
        inputs["function_parameter_" + id + "_" + std::to_string(i)] =
            composer.packToUInt(values.lookup(parameter), builder);
      if (camWrite)
        inputs["function_value_" + id] =
            composer.packToUInt(values.lookup(op.getOperand(1)), builder);
    }
  }
  return instantiateBridge(bridge, inputs, owner, builder).lookup("epoch");
}

LogicalResult StorageComposition::composeReads(
    const IntentionBridge &bridge, ArrayRef<Operation *> reads, Value epoch,
    FModuleOp owner, const DenseMap<Value, Value> &values,
    ImplicitLocOpBuilder &builder) {
  bool batch = bridge.kind == "batch";
  llvm::StringMap<Value> inputs;
  inputs["epoch"] = epoch;
  for (auto [i, read] : llvm::enumerate(reads)) {
    auto suffix = batch ? "_" + std::to_string(i) : "";
    inputs["index" + suffix] =
        composer.packToUInt(values.lookup(read->getOperand(0)), builder);
  }
  auto outputs = instantiateBridge(bridge, inputs, owner, builder);
  for (auto [i, read] : llvm::enumerate(reads)) {
    auto name = batch ? "value_" + std::to_string(i) : "value";
    if (failed(composer.driveAnchor(values.lookup(read->getResult(0)),
                                    outputs.lookup(name), builder)))
      return failure();
  }
  return success();
}

LogicalResult StorageComposition::composeQuery(
    const StorageModel &storage, const IntentionBridge &bridge, Operation *op,
    StringRef path, Value epoch, FModuleOp owner,
    const DenseMap<Value, Value> &values, ImplicitLocOpBuilder &builder) {
  Value overflowSink;
  if (bridge.overflow) {
    auto overflow = overflowTargets.find({storage.id, uint64_t(bridge.op)});
    if (overflow == overflowTargets.end())
      return op->emitError(
                 "missing IntentionOverflowAnnotation for Storage query ")
             << storage.id << " operation " << bridge.op;
    auto signal = builder.getDictionaryAttr(
        {builder.getNamedAttr("target", overflow->second),
         builder.getNamedAttr(
             "type", TypeAttr::get(UIntType::get(builder.getContext(), 1)))});
    overflowSink = composer.bindLocalSignal(signal, path, owner, builder);
    if (!overflowSink)
      return failure();
  }
  llvm::StringMap<Value> inputs;
  inputs["epoch"] = epoch;
  auto query = dyn_cast<intention::CamQueryOp>(op);
  inputs["active"] =
      query && query.getHasEnable()
          ? composer.packToUInt(values.lookup(query.getInputs().front()),
                                builder)
          : builder.create<firrtl::ConstantOp>(
                UIntType::get(builder.getContext(), 1), APInt(1, 1));
  for (auto [port, parameter] : llvm::zip(
           bridge.ports, op->getOperands().take_back(bridge.ports.size())))
    inputs[port.name] = composer.packToUInt(values.lookup(parameter), builder);
  auto outputs = instantiateBridge(bridge, inputs, owner, builder);
  Value packedResult =
      outputs.lookup("word_" + std::to_string(bridge.packing.words - 1));
  for (unsigned i = bridge.packing.words - 1; i-- > 0;)
    packedResult = builder.create<CatPrimOp>(
        packedResult, outputs.lookup("word_" + std::to_string(i)));
  for (auto [field, result] :
       llvm::zip(bridge.packing.fields, op->getResults())) {
    Value value = builder.create<BitsPrimOp>(
        packedResult, field.offset + field.width - 1, field.offset);
    if (failed(composer.driveAnchor(values.lookup(result), value, builder)))
      return failure();
  }
  if (bridge.overflow)
    return composer.driveAnchor(overflowSink, outputs.lookup("overflow"),
                                builder);
  return success();
}

LogicalResult StorageComposition::compose(const StorageModel &storage,
                                          ArrayRef<IntentionBridge> bridges,
                                          bool batchReads) {
  auto declaration = storage.operation;
  auto path = intention::getStorageOwnerPath(declaration);
  auto resolvedOwner = composer.getOrSpecializeOwner(path);
  if (failed(resolvedOwner))
    return failure();
  auto owner = *resolvedOwner;
  ImplicitLocOpBuilder builder(declaration.getLoc(), owner.getBodyBlock(),
                               owner.getBodyBlock()->end());
  DenseMap<Value, Value> values;
  for (auto &op : declaration.getBody().front()) {
    if (auto signal = dyn_cast<intention::SignalOp>(op))
      values[signal.getValue()] =
          composer.bindLocalSignal(signal.getSignal(), path, owner, builder);
    else if (auto constant = dyn_cast<intention::ConstantOp>(op))
      values[constant.getValue()] = builder.create<firrtl::ConstantOp>(
          UIntType::get(builder.getContext(),
                        *intention::getLogicalBitWidth(
                            constant.getValue().getType())),
          constant.getBits());
    else if (auto signals = op.getAttrOfType<ArrayAttr>("result_signals"))
      for (auto [value, signal] : llvm::zip(op.getResults(), signals))
        values[value] = composer.bindLocalSignal(cast<DictionaryAttr>(signal),
                                                 path, owner, builder);
  }
  if (llvm::any_of(values, [](auto &binding) { return !binding.second; }))
    return failure();
  auto clock =
      composer.bindLocalSignal(declaration.getClock(), path, owner, builder);
  auto reset =
      composer.bindLocalSignal(declaration.getReset(), path, owner, builder);
  if (!clock || !reset)
    return failure();
  if (!isa<ClockType>(clock.getType()))
    clock = builder.create<AsClockPrimOp>(clock);
  if (!isa<UIntType>(reset.getType()))
    reset = builder.create<AsUIntPrimOp>(reset);

  DenseMap<uint64_t, Operation *> operations;
  SmallVector<Operation *> reads;
  for (auto &op : declaration.getBody().front()) {
    if (!intention::isStorageOperation(&op))
      continue;
    operations[op.getAttrOfType<IntegerAttr>("id").getInt()] = &op;
    if (intention::isStorageReadOp(&op))
      reads.push_back(&op);
  }
  auto epoch = composeCycle(storage, bridges.back(), clock, reset, owner,
                            values, builder);
  for (auto &bridge : bridges.drop_back()) {
    if (bridge.kind == "batch") {
      if (batchReads &&
          failed(composeReads(bridge, reads, epoch, owner, values, builder)))
        return failure();
      continue;
    }
    auto *op = operations.lookup(bridge.op);
    if (bridge.kind == "read" || bridge.kind == "read_field") {
      if (!batchReads &&
          failed(composeReads(bridge, {op}, epoch, owner, values, builder)))
        return failure();
      continue;
    }
    if (failed(composeQuery(storage, bridge, op, path, epoch, owner, values,
                            builder)))
      return failure();
  }
  return success();
}

LogicalResult circt::ExportCpp::composeIntention(
    ModuleOp design, ArrayRef<StorageModel> models,
    ArrayRef<std::vector<IntentionBridge>> interfaces, bool batchReads) {
  auto circuits = design.getOps<CircuitOp>();
  if (!llvm::hasSingleElement(circuits))
    return design.emitError("Storage composition requires one FIRRTL circuit");
  StorageComposition composition(*circuits.begin());
  for (auto [storage, bridges] : llvm::zip(models, interfaces))
    if (failed(composition.compose(storage, bridges, batchReads)))
      return failure();
  return verify(design);
}
