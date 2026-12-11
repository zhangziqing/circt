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

static unsigned portIndex(ArrayRef<PortInfo> ports, StringRef name) {
  return llvm::find_if(
             ports, [&](const PortInfo &port) { return port.name == name; }) -
         ports.begin();
}

static void connectInputs(InstanceOp instance, ArrayRef<PortInfo> ports,
                          ArrayRef<Value> inputs,
                          ImplicitLocOpBuilder &builder) {
  unsigned input = 0;
  for (auto [index, port] : llvm::enumerate(ports))
    if (port.direction == Direction::In)
      emitConnect(builder, instance.getResult(index), inputs[input++]);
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
  InstanceOp instantiate(const IntentionBridge &bridge,
                         ArrayRef<PortInfo> ports, FModuleOp owner,
                         ImplicitLocOpBuilder &builder);
  LogicalResult drive(Value sink, Value source, ImplicitLocOpBuilder &builder);
  LogicalResult connectOverflow(const IntentionIR &storage,
                                const IntentionBridge &bridge, StringRef path,
                                FModuleOp owner, InstanceOp instance,
                                ArrayRef<PortInfo> ports,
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

InstanceOp Composition::instantiate(const IntentionBridge &bridge,
                                    ArrayRef<PortInfo> ports, FModuleOp owner,
                                    ImplicitLocOpBuilder &builder) {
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
  return builder.create<InstanceOp>(ext, names.newName(bridge.name),
                                    NameKindEnum::InterestingName);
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

LogicalResult Composition::connectOverflow(const IntentionIR &storage,
                                           const IntentionBridge &bridge,
                                           StringRef path, FModuleOp owner,
                                           InstanceOp instance,
                                           ArrayRef<PortInfo> ports,
                                           ImplicitLocOpBuilder &builder) {
  if (!bridge.overflow)
    return success();
  auto overflow = overflowTargets.find({storage.id, uint64_t(bridge.op)});
  if (overflow == overflowTargets.end())
    return emitError(builder.getLoc(),
                     "missing IntentionOverflowAnnotation for Storage query ")
           << storage.id << " operation " << bridge.op;
  auto signal = builder.getDictionaryAttr(
      {builder.getNamedAttr("target", overflow->second),
       builder.getNamedAttr(
           "type", TypeAttr::get(UIntType::get(builder.getContext(), 1)))});
  auto sink = bind(signal, path, owner, builder);
  if (!sink)
    return failure();
  return drive(sink, instance.getResult(portIndex(ports, "overflow")), builder);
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

  auto uint = [&](unsigned width) {
    return UIntType::get(builder.getContext(), width);
  };
  auto port = [&](StringRef name, Type type, bool output = false) {
    return PortInfo{builder.getStringAttr(name),
                    type,
                    output ? Direction::Out : Direction::In,
                    {},
                    builder.getLoc()};
  };
  auto bit = [&](bool value) -> Value {
    return builder.create<ConstantOp>(uint(1), APInt(1, value));
  };
  auto packed = [&](Value value) -> Value {
    auto input = values.lookup(value);
    auto type = uint(width(value));
    if (input.getType() != type)
      return builder.create<BitCastOp>(type, input);
    return input;
  };
  auto &cycle = bridges.back();
  SmallVector<PortInfo> ports{port("clock", clock.getType()),
                              port("reset", uint(1)),
                              port("epoch", uint(1), true)};
  for (auto &p : ArrayRef<IntentionPort>(cycle.ports).drop_front())
    ports.push_back(port(p.name, uint(p.width)));
  auto instance = instantiate(cycle, ports, owner, builder);
  llvm::StringMap<Value> pins;
  pins["reset"] = reset;
  SmallVector<Operation *> operations, reads;
  unsigned write = 0;
  for (auto &op : declaration.getBody().front()) {
    if (isa<intention::FunctionOp, intention::SignalOp, intention::ConstantOp>(
            op))
      continue;
    operations.push_back(&op);
    auto id = std::to_string(op.getAttrOfType<IntegerAttr>("id").getInt());
    if (isa<intention::ReadOp, intention::ReadFieldOp>(op)) {
      reads.push_back(&op);
    } else if (isa<intention::WriteOp, intention::WriteFieldOp>(op)) {
      auto suffix = std::to_string(write++);
      pins["guard_" + suffix] = packed(op.getOperand(0));
      pins["index_" + suffix] = packed(op.getOperand(1));
      pins["value_" + suffix] = packed(op.getOperand(2));
    } else if (isa<intention::UpdateOp, intention::UpdateFieldOp,
                   intention::CamWriteOp>(op)) {
      pins["function_guard_" + id] = packed(op.getOperand(0));
      bool camWrite = isa<intention::CamWriteOp>(op);
      for (auto [i, parameter] :
           llvm::enumerate(op.getOperands().drop_front(camWrite ? 2 : 1)))
        pins["function_parameter_" + id + "_" + std::to_string(i)] =
            packed(parameter);
      if (camWrite)
        pins["function_value_" + id] = packed(op.getOperand(1));
    }
  }
  emitConnect(builder, instance.getResult(portIndex(ports, "clock")), clock);
  emitConnect(builder, instance.getResult(portIndex(ports, "reset")), reset);
  for (auto &cyclePort : ArrayRef<IntentionPort>(cycle.ports).drop_front())
    emitConnect(builder, instance.getResult(portIndex(ports, cyclePort.name)),
                pins.lookup(cyclePort.name));
  Value epoch = instance.getResult(portIndex(ports, "epoch"));
  for (auto &bridge : bridges.drop_back()) {
    bool batch = bridge.kind == "batch";
    bool read = bridge.kind == "read" || bridge.kind == "read_field";
    if ((batch && !batchReads) || (read && batchReads))
      continue;
    auto *op = batch ? nullptr : *llvm::find_if(operations, [&](auto *op) {
      return op->template getAttrOfType<IntegerAttr>("id").getInt() ==
             bridge.op;
    });
    ports = {port("epoch", uint(1))};
    SmallVector<Value> inputs{epoch};
    if (batch || read) {
      unsigned count = batch ? reads.size() : 1;
      for (unsigned i = 0; i < count; ++i) {
        auto *site = batch ? reads[i] : op;
        auto suffix = batch ? "_" + std::to_string(i) : "";
        ports.push_back(port("index" + suffix, uint(64)));
        ports.push_back(
            port("value" + suffix, uint(width(site->getResult(0))), true));
        inputs.push_back(packed(site->getOperand(0)));
      }
    } else {
      ports.push_back(port("active", uint(1)));
      auto query = dyn_cast<intention::CamQueryOp>(op);
      inputs.push_back(query && query.getHasEnable()
                           ? packed(query.getInputs().front())
                           : bit(true));
      for (auto [i, parameter] : llvm::enumerate(
               op->getOperands().take_back(bridge.parameters.size()))) {
        ports.push_back(
            port("parameter_" + std::to_string(i), uint(width(parameter))));
        inputs.push_back(packed(parameter));
      }
      for (unsigned i = 0; i < bridge.packing.words; ++i)
        ports.push_back(port("word_" + std::to_string(i), uint(64), true));
      if (bridge.overflow)
        ports.push_back(port("overflow", uint(1), true));
    }
    auto instance = instantiate(bridge, ports, owner, builder);
    connectInputs(instance, ports, inputs, builder);
    if (batch || read) {
      for (unsigned i = 0; i < (batch ? reads.size() : 1); ++i) {
        auto result = (batch ? reads[i] : op)->getResult(0);
        auto name = batch ? "value_" + std::to_string(i) : "value";
        if (failed(drive(values.lookup(result),
                         instance.getResult(portIndex(ports, name)), builder)))
          return failure();
      }
    } else {
      Value packedResult = instance.getResult(
          portIndex(ports, "word_" + std::to_string(bridge.packing.words - 1)));
      for (unsigned i = bridge.packing.words - 1; i-- > 0;)
        packedResult = builder.create<CatPrimOp>(
            packedResult,
            instance.getResult(portIndex(ports, "word_" + std::to_string(i))));
      for (auto [i, result] : llvm::enumerate(op->getResults())) {
        auto field = bridge.packing.fields[i];
        Value value = builder.create<BitsPrimOp>(
            packedResult, field.offset + field.width - 1, field.offset);
        if (failed(drive(values.lookup(result), value, builder)))
          return failure();
      }
      if (failed(connectOverflow(storage, bridge, path, owner, instance, ports,
                                 builder)))
        return failure();
    }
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
