//===- IntentionOps.cpp - Shared Intention dialect ops and queries --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Intention/IntentionOps.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include <limits>

using namespace circt;
using namespace circt::intention;
using namespace mlir;

bool circt::intention::isLogicalType(Type type) {
  if (!type)
    return false;
  if (auto integer = dyn_cast<firrtl::IntType>(type))
    return integer.getWidthOrSentinel() > 0;
  if (auto bundle = dyn_cast<firrtl::BundleType>(type)) {
    llvm::StringSet<> names;
    if (bundle.getElements().empty())
      return false;
    for (auto field : bundle.getElements())
      if (field.isFlip || field.name.getValue().empty() ||
          !names.insert(field.name.getValue()).second ||
          !isLogicalType(field.type))
        return false;
  } else if (auto vector = dyn_cast<firrtl::FVectorType>(type)) {
    if (!vector.getNumElements() || !isLogicalType(vector.getElementType()))
      return false;
  } else {
    return false;
  }
  auto width = getLogicalBitWidth(type);
  return width.has_value();
}

std::optional<int64_t> circt::intention::getLogicalBitWidth(Type type) {
  auto base = dyn_cast_or_null<firrtl::FIRRTLBaseType>(type);
  if (!base)
    return std::nullopt;
  auto width = firrtl::getBitWidth(base);
  if (!width || *width <= 0 || *width > std::numeric_limits<int>::max())
    return std::nullopt;
  return *width;
}

StringRef circt::intention::getSignalTarget(DictionaryAttr signal) {
  if (!signal)
    return {};
  auto target = signal.getAs<StringAttr>("target");
  return target ? target.getValue() : StringRef();
}

Type circt::intention::getSignalType(DictionaryAttr signal) {
  if (!signal)
    return {};
  auto source = signal.getAs<TypeAttr>("type");
  return source ? source.getValue() : Type();
}

StringRef circt::intention::getSignalOwnerPath(DictionaryAttr signal) {
  return getSignalTarget(signal).split('>').first;
}

bool circt::intention::isValidSignalBinding(Attribute attr, Type type) {
  auto signal = dyn_cast_or_null<DictionaryAttr>(attr);
  if (!signal)
    return false;
  auto target = getSignalTarget(signal);
  auto source = getSignalType(signal);
  auto width = getLogicalBitWidth(type);
  return !target.empty() && source && width && isLogicalType(source) &&
         (source == type ||
          source == firrtl::UIntType::get(type.getContext(), *width));
}

bool circt::intention::isValidCallbackIdentifier(StringRef name) {
  return !name.empty() && (llvm::isAlpha(name.front()) || name.front() == '_') &&
         llvm::all_of(name, [](char c) { return llvm::isAlnum(c) || c == '_'; });
}

Type circt::intention::getFieldType(Type type, ArrayAttr path) {
  if (!path)
    return type;
  for (auto step : path) {
    if (auto field = dyn_cast<StringAttr>(step)) {
      auto bundle = dyn_cast<firrtl::BundleType>(type);
      if (!bundle)
        return {};
      auto found = llvm::find_if(bundle.getElements(), [&](auto element) {
        return element.name == field;
      });
      if (found == bundle.getElements().end())
        return {};
      type = found->type;
    } else if (auto index = dyn_cast<IntegerAttr>(step)) {
      auto vector = dyn_cast<firrtl::FVectorType>(type);
      if (!vector ||
          (!index.getType().isUnsignedInteger() &&
           index.getValue().isNegative()) ||
          index.getValue().getActiveBits() > 32 ||
          index.getValue().getZExtValue() >= vector.getNumElements())
        return {};
      type = vector.getElementType();
    } else {
      return {};
    }
  }
  return type;
}

firrtl::CircuitOp circt::intention::getCallbackCircuit(FunctionOp function) {
  if (function.getBody().front().empty())
    return {};
  auto circuits = function.getBody().front().getOps<firrtl::CircuitOp>();
  if (!llvm::hasSingleElement(circuits))
    return {};
  return *circuits.begin();
}

firrtl::FModuleOp circt::intention::getCallbackModule(FunctionOp function) {
  auto circuit = getCallbackCircuit(function);
  if (!circuit)
    return {};
  auto modules = circuit.getOps<firrtl::FModuleOp>();
  if (!llvm::hasSingleElement(modules))
    return {};
  return *modules.begin();
}

std::optional<int64_t> circt::intention::getValueId(Value value) {
  auto *owner = value.getDefiningOp();
  if (!owner)
    return std::nullopt;
  if (isa<SignalOp, ConstantOp>(owner)) {
    if (auto id = owner->getAttrOfType<IntegerAttr>("id"))
      return id.getInt();
    return std::nullopt;
  }
  auto result = dyn_cast<OpResult>(value);
  auto ids = owner->getAttrOfType<DenseI64ArrayAttr>("result_ids");
  if (!result || !ids || result.getResultNumber() >= ids.size())
    return std::nullopt;
  return ids[result.getResultNumber()];
}

std::optional<StringRef> circt::intention::getInstancePath(Operation *op) {
  if (auto path = op->getAttrOfType<StringAttr>("instance_path"))
    return path.getValue();
  return std::nullopt;
}

LogicalResult FunctionOp::verifyRegions() {
  if (!isValidCallbackIdentifier(getModuleName()))
    return emitOpError("invalid Intention function module identifier");
  if (getIdAttr().getInt() < 0 || !isLogicalType(getOutput()))
    return emitOpError("requires a typed callback signature");
  for (auto input : getInputs()) {
    auto type = dyn_cast<TypeAttr>(input);
    if (!type || !isLogicalType(type.getValue()))
      return emitOpError("requires known passive callback input types");
  }
  if (getSourceFile() &&
      (getSourceFile()->empty() || !getBody().front().empty()))
    return emitOpError(
        "source_file requires a nonempty path and an external callback body");
  if (getBody().front().empty())
    return getSourceFile()
               ? success()
               : emitOpError("requires a FIRRTL body or source_file");
  auto circuit = getCallbackCircuit(*this);
  if (!circuit)
    return emitOpError("requires exactly one FIRRTL circuit");
  if (getBody().front().getOperations().size() != 1)
    return emitOpError("unexpected operation beside callback circuit");
  auto module = getCallbackModule(*this);
  if (!module)
    return emitOpError("requires exactly one FIRRTL callback module");
  if (module.getName() != getModuleName() ||
      module.getNumPorts() != getInputs().size() + 1)
    return emitOpError("invalid captured callback ports");
  for (auto input : llvm::enumerate(getInputs())) {
    auto type = cast<TypeAttr>(input.value()).getValue();
    auto actual = module.getPortType(input.index());
    if (module.getPortDirection(input.index()) != firrtl::Direction::In ||
        (actual != type &&
         actual !=
             firrtl::UIntType::get(getContext(), *getLogicalBitWidth(type))))
      return emitOpError("invalid captured callback input");
  }
  unsigned output = getInputs().size();
  if (module.getPortDirection(output) != firrtl::Direction::Out ||
      (module.getPortType(output) != getOutput() &&
       module.getPortType(output) !=
           firrtl::UIntType::get(getContext(),
                                 *getLogicalBitWidth(getOutput()))))
    return emitOpError("invalid captured callback output");
  return success();
}

LogicalResult SignalOp::verify() {
  if (getIdAttr().getInt() < 0 || !isLogicalType(getValue().getType()))
    return emitOpError(
        "requires a nonnegative value identity and logical type");
  if (!isValidSignalBinding(getSignal(), getValue().getType()))
    return emitOpError("requires the original typed signal binding");
  return success();
}

LogicalResult ConstantOp::verify() {
  auto type = getValue().getType();
  auto width = getLogicalBitWidth(type);
  if (getIdAttr().getInt() < 0 || !isLogicalType(type) || !width ||
      getBits().getActiveBits() > uint64_t(*width))
    return emitOpError("constant exceeds its logical type width");
  return success();
}

#define GET_OP_CLASSES
#include "circt/Dialect/Intention/Intention.cpp.inc"
