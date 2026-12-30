// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Emitter.h"
#include "circt/Dialect/FIRRTL/AnnotationDetails.h"
#include "circt/Dialect/FIRRTL/FIRRTLAnnotationHelper.h"
#include "circt/Dialect/FIRRTL/FIRRTLUtils.h"
#include "circt/Support/Namespace.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/StringMap.h"

using namespace circt;
using namespace circt::ExportCpp;
using namespace circt::firrtl;
using namespace mlir;

static unsigned width(Value value) {
  return *getBitWidth(cast<FIRRTLBaseType>(value.getType()));
}

static Value packed(Value value, const DenseMap<Value, Value> &values,
                    ImplicitLocOpBuilder &builder) {
  auto input = values.lookup(value);
  auto type = UIntType::get(builder.getContext(), width(value));
  if (input.getType() != type)
    return builder.create<BitCastOp>(type, input);
  return input;
}

namespace {
/// Compose captured Storage contracts into their FIRRTL owner modules.
///
/// Composition specializes shared owner modules when necessary, instantiates
/// the generated bridge modules, and replaces captured result anchors with
/// their bridge outputs. It edits the input FIRRTL design in place; a failure
/// may leave partial modifications in the design.
class Composition {
public:
  Composition(CircuitOp circuit);

  LogicalResult compose(const IntentionIR &storage,
                        ArrayRef<IntentionBridge> bridges, bool batchReads);

private:
  FailureOr<FModuleOp> getOwner(StringRef path);
  Value bind(DictionaryAttr signal, StringRef path, FModuleOp owner,
             ImplicitLocOpBuilder &builder);
  llvm::StringMap<Value> instantiate(const IntentionBridge &bridge,
                                     const llvm::StringMap<Value> &inputs,
                                     FModuleOp owner,
                                     ImplicitLocOpBuilder &builder);
  LogicalResult drive(Value sink, Value source, ImplicitLocOpBuilder &builder);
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

  CircuitOp circuit;
  SymbolTable symbols;
  CircuitTargetCache targets;
  llvm::StringMap<FModuleOp> owners;
  std::map<std::pair<uint64_t, uint64_t>, StringAttr> overflowTargets;
};

} // namespace

Composition::Composition(CircuitOp circuit)
    : circuit(circuit), symbols(circuit) {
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

// Specialize shared ancestors along an absolute instance path. Each Storage
// contract then owns one hardware instance and one pair of C++ state banks.
FailureOr<FModuleOp> Composition::getOwner(StringRef path) {
  auto tokens = tokenizePath(path);
  if (!tokens || tokens->circuit != circuit.getName()) {
    circuit.emitError("invalid Storage instance path: ") << path;
    return failure();
  }
  auto root = tokens->instances.empty() ? tokens->module
                                        : tokens->instances.front().first;
  auto owner = symbols.lookup<FModuleOp>(root);
  if (!owner || root != circuit.getName()) {
    circuit.emitError("Storage instance path must start at the circuit top: ")
        << path;
    return failure();
  }
  std::string prefix = root.str();
  for (auto [module, name] : tokens->instances) {
    prefix += "/" + name.str();
    if (auto cached = owners.lookup(prefix)) {
      owner = cached;
      continue;
    }
    auto target = targets.lookup(owner, name);
    auto instance =
        target ? dyn_cast<InstanceOp>(target.getOp()) : InstanceOp();
    if (!instance) {
      owner.emitError("missing Storage owner instance: ") << name;
      return failure();
    }
    owner = symbols.lookup<FModuleOp>(instance.getModuleName());
    if (!owner)
      return instance.emitError("Storage owner must be a FIRRTL module");
    unsigned uses = 0;
    circuit.walk([&](InstanceOp use) {
      uses += use.getModuleName() == owner.getName();
    });
    if (uses > 1) {
      owner = cast<FModuleOp>(owner->clone());
      symbols.insert(owner);
      instance.setModuleNameAttr(
          FlatSymbolRefAttr::get(circuit.getContext(), owner.getName()));
    }
    owners[prefix] = owner;
  }
  return owner;
}

Value Composition::bind(DictionaryAttr signal, StringRef path, FModuleOp owner,
                        ImplicitLocOpBuilder &builder) {
  auto text = signal.getAs<StringAttr>("target").getValue();
  auto token = tokenizePath(text);
  if (!token || text.split('>').first != path) {
    owner.emitError("Storage signal must belong to its owner: ") << text;
    return {};
  }
  token->instances.clear();
  token->module = owner.getName();
  auto resolved = resolveEntities(*token, circuit, symbols, targets);
  if (!resolved)
    return {};
  Value value;
  if (auto port = resolved->ref.dyn_cast<PortAnnoTarget>())
    value = owner.getArgument(port.getPortNo());
  else if (resolved->ref.getOp()->getNumResults() == 1)
    value = resolved->ref.getOp()->getResult(0);
  if (!value || !resolved->instances.empty()) {
    owner.emitError("Storage binding requires a local signal: ") << text;
    return {};
  }
  value = getValueByFieldID(builder, value, resolved->fieldIdx);
  auto type = cast<FIRRTLBaseType>(value.getType());
  auto expected =
      cast<FIRRTLBaseType>(signal.getAs<TypeAttr>("type").getValue());
  if (getBitWidth(type) != getBitWidth(expected)) {
    owner.emitError("Storage signal width mismatch: ") << text;
    return {};
  }
  return value;
}

llvm::StringMap<Value>
Composition::instantiate(const IntentionBridge &bridge,
                         const llvm::StringMap<Value> &inputs, FModuleOp owner,
                         ImplicitLocOpBuilder &builder) {
  auto modulePorts = bridge.getModulePorts();
  SmallVector<PortInfo> ports;
  for (auto &port : modulePorts) {
    Type type = port.name == "clock"
                    ? Type(ClockType::get(builder.getContext()))
                    : Type(UIntType::get(builder.getContext(), port.width));
    ports.push_back({builder.getStringAttr(port.name),
                     type,
                     port.output ? Direction::Out : Direction::In,
                     {},
                     builder.getLoc()});
  }
  OpBuilder declarations(circuit.getBodyBlock(), circuit.getBodyBlock()->end());
  auto annotation = builder.getDictionaryAttr(
      {builder.getNamedAttr("class",
                            builder.getStringAttr(blackBoxInlineAnnoClass)),
       builder.getNamedAttr("name", builder.getStringAttr(bridge.name + ".sv")),
       builder.getNamedAttr("text", builder.getStringAttr(emitIntentionBridge(
                                        bridge, bridge.name)))});
  auto ext = declarations.create<FExtModuleOp>(
      builder.getLoc(), builder.getStringAttr(bridge.name),
      ConventionAttr::get(builder.getContext(), Convention::Scalarized), ports,
      bridge.name, builder.getArrayAttr({annotation}));
  symbols.insert(ext);
  Namespace names;
  for (auto port : owner.getPorts())
    names.newName(port.name.getValue());
  owner.walk([&](Operation *op) {
    if (auto name = op->getAttrOfType<StringAttr>("name"))
      names.newName(name.getValue());
  });
  auto instance = builder.create<InstanceOp>(ext, names.newName(bridge.name),
                                             NameKindEnum::InterestingName);
  llvm::StringMap<Value> outputs;
  for (auto [port, value] : llvm::zip(modulePorts, instance.getResults())) {
    if (port.output)
      outputs[port.name] = value;
    else
      emitConnect(builder, value, inputs.lookup(port.name));
  }
  return outputs;
}

LogicalResult Composition::drive(Value sink, Value source,
                                 ImplicitLocOpBuilder &builder) {
  if (!isValidDst(foldFlow(sink)))
    return emitError(builder.getLoc(),
                     "Storage result target must be writable");
  // Capture anchors carry an unconditional zero default before composition.
  for (auto &use : llvm::make_early_inc_range(sink.getUses())) {
    auto connect = dyn_cast<ConnectOp>(use.getOwner());
    if (!connect || connect.getDest() != sink)
      continue;
    auto zero = connect.getSrc().getDefiningOp<ConstantOp>();
    if (!zero || !zero.getValue().isZero())
      return connect.emitError("Storage result anchor already has a driver");
    connect.erase();
  }
  if (sink.getType() != source.getType())
    source = builder.create<BitCastOp>(sink.getType(), source);
  emitConnect(builder, sink, source);
  return success();
}

Value Composition::composeCycle(const IntentionIR &storage,
                                const IntentionBridge &bridge, Value clock,
                                Value reset, FModuleOp owner,
                                const DenseMap<Value, Value> &values,
                                ImplicitLocOpBuilder &builder) {
  llvm::StringMap<Value> inputs;
  inputs["clock"] = clock;
  inputs["reset"] = reset;
  unsigned write = 0;
  auto declaration = storage.operation;
  for (auto &op : declaration.getBody().front()) {
    if (isa<intention::WriteOp, intention::WriteFieldOp>(op)) {
      auto suffix = std::to_string(write++);
      inputs["guard_" + suffix] = packed(op.getOperand(0), values, builder);
      inputs["index_" + suffix] = packed(op.getOperand(1), values, builder);
      inputs["value_" + suffix] = packed(op.getOperand(2), values, builder);
    } else if (isa<intention::UpdateOp, intention::UpdateFieldOp,
                   intention::CamWriteOp>(op)) {
      auto id = std::to_string(op.getAttrOfType<IntegerAttr>("id").getInt());
      inputs["function_guard_" + id] =
          packed(op.getOperand(0), values, builder);
      bool camWrite = isa<intention::CamWriteOp>(op);
      for (auto [i, parameter] :
           llvm::enumerate(op.getOperands().drop_front(camWrite ? 2 : 1)))
        inputs["function_parameter_" + id + "_" + std::to_string(i)] =
            packed(parameter, values, builder);
      if (camWrite)
        inputs["function_value_" + id] =
            packed(op.getOperand(1), values, builder);
    }
  }
  return instantiate(bridge, inputs, owner, builder).lookup("epoch");
}

LogicalResult Composition::composeReads(const IntentionBridge &bridge,
                                        ArrayRef<Operation *> reads,
                                        Value epoch, FModuleOp owner,
                                        const DenseMap<Value, Value> &values,
                                        ImplicitLocOpBuilder &builder) {
  bool batch = bridge.kind == "batch";
  llvm::StringMap<Value> inputs;
  inputs["epoch"] = epoch;
  for (auto [i, read] : llvm::enumerate(reads)) {
    auto suffix = batch ? "_" + std::to_string(i) : "";
    inputs["index" + suffix] = packed(read->getOperand(0), values, builder);
  }
  auto outputs = instantiate(bridge, inputs, owner, builder);
  for (auto [i, read] : llvm::enumerate(reads)) {
    auto name = batch ? "value_" + std::to_string(i) : "value";
    if (failed(drive(values.lookup(read->getResult(0)), outputs.lookup(name),
                     builder)))
      return failure();
  }
  return success();
}

LogicalResult Composition::composeQuery(const IntentionIR &storage,
                                        const IntentionBridge &bridge,
                                        Operation *op, StringRef path,
                                        Value epoch, FModuleOp owner,
                                        const DenseMap<Value, Value> &values,
                                        ImplicitLocOpBuilder &builder) {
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
    overflowSink = bind(signal, path, owner, builder);
    if (!overflowSink)
      return failure();
  }
  llvm::StringMap<Value> inputs;
  inputs["epoch"] = epoch;
  auto query = dyn_cast<intention::CamQueryOp>(op);
  inputs["active"] =
      query && query.getHasEnable()
          ? packed(query.getInputs().front(), values, builder)
          : builder.create<ConstantOp>(UIntType::get(builder.getContext(), 1),
                                       APInt(1, 1));
  for (auto [port, parameter] : llvm::zip(
           bridge.ports, op->getOperands().take_back(bridge.ports.size())))
    inputs[port.name] = packed(parameter, values, builder);
  auto outputs = instantiate(bridge, inputs, owner, builder);
  Value packedResult =
      outputs.lookup("word_" + std::to_string(bridge.packing.words - 1));
  for (unsigned i = bridge.packing.words - 1; i-- > 0;)
    packedResult = builder.create<CatPrimOp>(
        packedResult, outputs.lookup("word_" + std::to_string(i)));
  for (auto [field, result] :
       llvm::zip(bridge.packing.fields, op->getResults())) {
    Value value = builder.create<BitsPrimOp>(
        packedResult, field.offset + field.width - 1, field.offset);
    if (failed(drive(values.lookup(result), value, builder)))
      return failure();
  }
  if (bridge.overflow)
    return drive(overflowSink, outputs.lookup("overflow"), builder);
  return success();
}

LogicalResult Composition::compose(const IntentionIR &storage,
                                   ArrayRef<IntentionBridge> bridges,
                                   bool batchReads) {
  auto declaration = storage.operation;
  auto clockSignal = declaration.getClock();
  auto path = declaration.getInstancePath().value_or(
      clockSignal.getAs<StringAttr>("target").getValue().split('>').first);
  auto resolvedOwner = getOwner(path);
  if (failed(resolvedOwner))
    return failure();
  auto owner = *resolvedOwner;
  ImplicitLocOpBuilder builder(declaration.getLoc(), owner.getBodyBlock(),
                               owner.getBodyBlock()->end());
  DenseMap<Value, Value> values;
  for (auto &op : declaration.getBody().front()) {
    if (auto signal = dyn_cast<intention::SignalOp>(op))
      values[signal.getValue()] =
          bind(signal.getSignal(), path, owner, builder);
    else if (auto constant = dyn_cast<intention::ConstantOp>(op))
      values[constant.getValue()] = builder.create<ConstantOp>(
          UIntType::get(builder.getContext(), width(constant.getValue())),
          constant.getBits());
    else if (auto signals = op.getAttrOfType<ArrayAttr>("result_signals"))
      for (auto [value, signal] : llvm::zip(op.getResults(), signals))
        values[value] =
            bind(cast<DictionaryAttr>(signal), path, owner, builder);
  }
  if (llvm::any_of(values, [](auto &binding) { return !binding.second; }))
    return failure();
  auto clock = bind(clockSignal, path, owner, builder);
  auto reset = bind(declaration.getReset(), path, owner, builder);
  if (!clock || !reset)
    return failure();
  if (!isa<ClockType>(clock.getType()))
    clock = builder.create<AsClockPrimOp>(clock);
  if (!isa<UIntType>(reset.getType()))
    reset = builder.create<AsUIntPrimOp>(reset);

  DenseMap<uint64_t, Operation *> operations;
  SmallVector<Operation *> reads;
  for (auto &op : declaration.getBody().front()) {
    if (isa<intention::FunctionOp, intention::SignalOp, intention::ConstantOp>(
            op))
      continue;
    operations[op.getAttrOfType<IntegerAttr>("id").getInt()] = &op;
    if (isa<intention::ReadOp, intention::ReadFieldOp>(op))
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
  Composition composition(*circuits.begin());
  for (auto [storage, bridges] : llvm::zip(models, interfaces))
    if (failed(composition.compose(storage, bridges, batchReads)))
      return failure();
  return verify(design);
}
