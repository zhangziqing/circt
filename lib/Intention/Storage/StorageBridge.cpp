// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Emitter.h"
#include "IntentionInternals.h"
#include "circt/Dialect/FIRRTL/AnnotationDetails.h"
#include "circt/Dialect/Intention/StorageOps.h"
#include "circt/Target/ExportCpp.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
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

namespace {

/// Compose captured Storage contracts into their FIRRTL owner modules using
/// shared CircuitComposer primitives.
class StorageComposition {
public:
  explicit StorageComposition(CircuitOp circuit);

  LogicalResult compose(const IntentionIR &storage,
                        ArrayRef<IntentionBridge> bridges, bool batchReads);

private:
  llvm::StringMap<Value> instantiateBridge(const IntentionBridge &bridge,
                                           const llvm::StringMap<Value> &inputs,
                                           FModuleOp owner,
                                           ImplicitLocOpBuilder &builder);
  Value composeCycle(const IntentionIR &storage, const IntentionBridge &bridge,
                     Value clock, Value reset, FModuleOp owner,
                     const DenseMap<Value, Value> &values,
                     ImplicitLocOpBuilder &builder);
  LogicalResult composeReads(const IntentionBridge &bridge,
                             ArrayRef<Operation *> reads, Value epoch,
                             FModuleOp owner,
                             const DenseMap<Value, Value> &values,
                             ImplicitLocOpBuilder &builder);
  LogicalResult composeQuery(const IntentionIR &storage,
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

Value StorageComposition::composeCycle(const IntentionIR &storage,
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
    const IntentionIR &storage, const IntentionBridge &bridge, Operation *op,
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

LogicalResult StorageComposition::compose(const IntentionIR &storage,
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
    ModuleOp design, ArrayRef<IntentionIR> models,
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
