//===- Composition.cpp - Shared FIRRTL circuit composition helpers --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "IntentionInternals.h"
#include "circt/Dialect/FIRRTL/AnnotationDetails.h"
#include "circt/Dialect/FIRRTL/FIRRTLUtils.h"
#include "circt/Dialect/Intention/IntentionOps.h"
#include "circt/Support/Namespace.h"

using namespace circt;
using namespace circt::firrtl;
using namespace circt::intention;
using namespace mlir;

CircuitComposer::CircuitComposer(CircuitOp circuit)
    : circuit(circuit), symbols(circuit) {}

FailureOr<FModuleOp>
CircuitComposer::getOrSpecializeOwner(StringRef instancePath) {
  auto tokens = tokenizePath(instancePath);
  if (!tokens || tokens->circuit != circuit.getName()) {
    circuit.emitError("invalid Intention instance path: ") << instancePath;
    return failure();
  }
  auto root = tokens->instances.empty() ? tokens->module
                                        : tokens->instances.front().first;
  auto owner = symbols.lookup<FModuleOp>(root);
  if (!owner || root != circuit.getName()) {
    circuit.emitError("Intention instance path must start at the circuit top: ")
        << instancePath;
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
      owner.emitError("missing Intention owner instance: ") << name;
      return failure();
    }
    owner = symbols.lookup<FModuleOp>(instance.getModuleName());
    if (!owner)
      return instance.emitError("Intention owner must be a FIRRTL module");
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

Value CircuitComposer::bindLocalSignal(DictionaryAttr signal,
                                       StringRef ownerPath, FModuleOp owner,
                                       ImplicitLocOpBuilder &builder) {
  auto text = getSignalTarget(signal);
  auto token = tokenizePath(text);
  if (!token || text.split('>').first != ownerPath) {
    owner.emitError("Intention signal must belong to its owner: ") << text;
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
    owner.emitError("Intention binding requires a local signal: ") << text;
    return {};
  }
  value = getValueByFieldID(builder, value, resolved->fieldIdx);
  auto type = cast<FIRRTLBaseType>(value.getType());
  auto expected = cast<FIRRTLBaseType>(getSignalType(signal));
  if (getBitWidth(type) != getBitWidth(expected)) {
    owner.emitError("Intention signal width mismatch: ") << text;
    return {};
  }
  return value;
}

Value CircuitComposer::packToUInt(Value value,
                                  ImplicitLocOpBuilder &builder) const {
  auto bitWidth = *getBitWidth(cast<FIRRTLBaseType>(value.getType()));
  auto type = UIntType::get(builder.getContext(), bitWidth);
  if (value.getType() != type)
    return builder.create<BitCastOp>(type, value);
  return value;
}

LogicalResult CircuitComposer::driveAnchor(Value sink, Value source,
                                           ImplicitLocOpBuilder &builder) {
  if (!isValidDst(foldFlow(sink)))
    return emitError(builder.getLoc(),
                     "Intention result target must be writable");
  // Capture anchors carry an unconditional zero default before composition.
  for (auto &use : llvm::make_early_inc_range(sink.getUses())) {
    auto connect = dyn_cast<ConnectOp>(use.getOwner());
    if (!connect || connect.getDest() != sink)
      continue;
    auto zero = connect.getSrc().getDefiningOp<firrtl::ConstantOp>();
    if (!zero || !zero.getValue().isZero())
      return connect.emitError("Intention result anchor already has a driver");
    connect.erase();
  }
  if (sink.getType() != source.getType())
    source = builder.create<BitCastOp>(sink.getType(), source);
  emitConnect(builder, sink, source);
  return success();
}

llvm::StringMap<Value> CircuitComposer::instantiateInlineModule(
    StringRef moduleName, StringRef svText,
    ArrayRef<IntentionPort> modulePorts, const llvm::StringMap<Value> &inputs,
    FModuleOp owner, ImplicitLocOpBuilder &builder) {
  SmallVector<PortInfo> ports;
  for (const auto &port : modulePorts) {
    assert((!port.isClock || port.width == 1) &&
           "clock port must have width 1");
    Type type = port.isClock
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
       builder.getNamedAttr("name",
                            builder.getStringAttr((moduleName + ".sv").str())),
       builder.getNamedAttr("text", builder.getStringAttr(svText))});
  auto ext = declarations.create<FExtModuleOp>(
      builder.getLoc(), builder.getStringAttr(moduleName),
      ConventionAttr::get(builder.getContext(), Convention::Scalarized), ports,
      moduleName, builder.getArrayAttr({annotation}));
  symbols.insert(ext);
  Namespace names;
  for (auto port : owner.getPorts())
    names.newName(port.name.getValue());
  owner.walk([&](Operation *op) {
    if (auto name = op->getAttrOfType<StringAttr>("name"))
      names.newName(name.getValue());
  });
  auto instance = builder.create<InstanceOp>(ext, names.newName(moduleName),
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
