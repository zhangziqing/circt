//===- IntentionOps.cpp - Shared Intention dialect ops and queries --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Intention/IntentionOps.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/MathExtras.h"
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

static ArrayAttr canonicalizeFieldPath(ArrayAttr path) {
  SmallVector<Attribute> canonical;
  auto indexType = IntegerType::get(path.getContext(), 64);
  for (auto step : path) {
    if (auto index = dyn_cast<IntegerAttr>(step))
      canonical.push_back(
          IntegerAttr::get(indexType, index.getValue().getZExtValue()));
    else
      canonical.push_back(step);
  }
  return ArrayAttr::get(path.getContext(), canonical);
}

static LogicalResult verifyOperation(Operation &op, StorageOp storage) {
  auto entry = storage.getEntry();
  auto pathAttr = op.getAttr("field_path");
  auto path = op.getAttrOfType<ArrayAttr>("field_path");
  bool fieldOperation =
      isa<ReadFieldOp, WriteFieldOp, UpdateFieldOp, ForeachFieldOp>(op);
  bool supportsFieldPath = fieldOperation || isa<CamWriteOp>(op);
  if (pathAttr && !supportsFieldPath)
    return op.emitOpError(
        "field_path is only valid for field-specific Storage operations");
  auto selected = getFieldType(entry, path);
  if (!selected || (fieldOperation && (!path || path.empty())))
    return op.emitOpError("invalid Storage field selection");
  auto u1 = firrtl::UIntType::get(op.getContext(), 1);
  auto operands = op.getOperands();
  auto guard = [&]() -> LogicalResult {
    if (operands.empty() || operands.front().getType() != u1)
      return op.emitOpError("Storage guard must be one bit");
    operands = operands.drop_front();
    return success();
  };
  if (isa<WriteOp, WriteFieldOp, UpdateOp, UpdateFieldOp, CamWriteOp>(op))
    if (failed(guard()))
      return failure();
  if (isa<ReadOp, ReadFieldOp, WriteOp, WriteFieldOp>(op)) {
    auto index = dyn_cast<firrtl::UIntType>(operands.front().getType());
    if (!index || index.getWidthOrSentinel() < 1 ||
        index.getWidthOrSentinel() > 64)
      return op.emitOpError("Storage index must fit an unsigned word");
    if (isa<ReadOp, ReadFieldOp>(op)) {
      if (op.getResult(0).getType() != selected)
        return op.emitOpError("invalid Storage read result");
    } else if (operands[1].getType() != selected) {
      return op.emitOpError("invalid Storage write value");
    }
    return success();
  }
  auto callee = op.getAttrOfType<FlatSymbolRefAttr>("callee");
  auto function = callee ? dyn_cast_or_null<FunctionOp>(
                               SymbolTable::lookupSymbolIn(storage, callee))
                         : FunctionOp();
  if (!function)
    return op.emitOpError("unresolved Storage function");
  if (auto query = dyn_cast<CamQueryOp>(op))
    if (query.getHasEnable() && failed(guard()))
      return failure();
  bool fieldCallback = isa<UpdateFieldOp, ForeachFieldOp>(op);
  if (isa<CamWriteOp>(op)) {
    if (operands.front().getType() != selected || function.getOutput() != u1)
      return op.emitOpError("invalid Storage CAM write");
    operands = operands.drop_front();
  }
  auto inputs = function.getInputs();
  if (inputs.size() != operands.size() + 1 ||
      cast<TypeAttr>(inputs[0]).getValue() !=
          (fieldCallback ? selected : entry))
    return op.emitOpError("invalid Storage callback signature");
  for (auto [input, operand] :
       llvm::zip(inputs.getValue().drop_front(), operands))
    if (cast<TypeAttr>(input).getValue() != operand.getType())
      return op.emitOpError("invalid Storage callback parameter");
  if (isa<UpdateOp, UpdateFieldOp>(op)) {
    if (function.getOutput() != (fieldCallback ? selected : entry))
      return op.emitOpError("invalid Storage update result");
    return success();
  }
  if (isa<CamWriteOp>(op))
    return success();
  uint64_t count = storage.getEntries();
  auto query = dyn_cast<CamQueryOp>(op);
  if (query) {
    if (function.getOutput() != u1)
      return op.emitOpError("invalid Storage predicate result");
    auto kind = query.getQuery();
    if (query.getHasEnable() && kind != "AnyMatch" && kind != "HitVector")
      return op.emitOpError("explicit enable requires a mask or scalar query");
    if (kind == "AnyMatch")
      count = 1;
    else if (kind == "ReadMatches") {
      if (query.getMaxHitsAttr().getInt() <= 0 || query.getMaxHits() > count)
        return op.emitOpError("invalid Storage query max_hits");
      count = query.getMaxHits() * 2;
    } else if (kind != "HitVector" && kind != "HitIndices") {
      return op.emitOpError("invalid Storage query");
    }
  }
  if (op.getNumResults() != count)
    return op.emitOpError("invalid Storage query result count");
  for (auto result : llvm::enumerate(op.getResults())) {
    auto expected = function.getOutput();
    if (query) {
      if (query.getQuery() == "ReadMatches")
        expected = result.index() % 2 ? Type(u1) : entry;
      else
        expected = firrtl::UIntType::get(
            op.getContext(), query.getQuery() == "HitIndices"
                                 ? llvm::Log2_64(storage.getEntries()) + 1
                                 : 1);
    }
    if (result.value().getType() != expected)
      return op.emitOpError("invalid Storage query result type");
  }
  return success();
}

LogicalResult StorageOp::verifyRegions() {
  auto u1 = firrtl::UIntType::get(getContext(), 1);
  if (getIdAttr().getInt() < 0 || getEntriesAttr().getInt() <= 0 ||
      getEntries() > unsigned(std::numeric_limits<int>::max()) ||
      !isLogicalType(getEntry()))
    return emitOpError("requires a nonnegative identity, positive capacity and "
                       "known passive entry type");
  if (getPacking() != "chisel-asUInt-lsb-first-v1")
    return emitOpError("requires chisel-asUInt-lsb-first-v1 packing");
  if (!getSynchronous() || !getActiveHigh())
    return emitOpError("requires clock-sampled active-high reset");
  if (!isValidSignalBinding(getClock(), u1) ||
      !isValidSignalBinding(getReset(), u1))
    return emitOpError("requires typed clock and reset signal bindings");
  if (getInstancePath() && getInstancePath()->empty())
    return emitOpError("instance_path must not be empty");
  if (getInitial().size() != (getInitialized() ? getEntries() : 0))
    return emitOpError("invalid Storage reset capacity");
  for (auto item : getInitial()) {
    auto fields = dyn_cast<ArrayAttr>(item);
    if (!fields)
      return emitOpError("requires reset field arrays");
    llvm::DenseSet<Attribute> paths;
    for (auto entryItem : fields) {
      auto field = dyn_cast<DictionaryAttr>(entryItem);
      auto path = field ? field.getAs<ArrayAttr>("path") : ArrayAttr();
      auto bits = field ? field.getAs<IntegerAttr>("value") : IntegerAttr();
      auto type = path ? getFieldType(getEntry(), path) : Type();
      auto width = type ? getLogicalBitWidth(type) : std::nullopt;
      if (!type || !isa<firrtl::IntType>(type) || !width ||
          !paths.insert(canonicalizeFieldPath(path)).second || !bits ||
          bits.getValue().getActiveBits() > uint64_t(*width))
        return emitOpError("invalid Storage reset field or value");
    }
  }
  llvm::DenseSet<int64_t> values, operations, functions;
  unsigned ordinal = 0;
  for (auto &op : getBody().front()) {
    if (auto function = dyn_cast<FunctionOp>(op)) {
      if (!functions.insert(function.getId()).second)
        return function.emitOpError("duplicate Storage function identity");
      if (function.getInputs().empty())
        return function.emitOpError(
            "Storage callback requires an entry or field input");
      if (auto module = getCallbackModule(function)) {
        auto first = dyn_cast<TypeAttr>(function.getInputs()[0]);
        if (module.getNumPorts() > 0 && first &&
            module.getPortType(0) != first.getValue())
          return function.emitOpError(
              "invalid captured Storage callback entry input");
      }
      continue;
    }
    auto id = op.getAttrOfType<IntegerAttr>("id");
    if (!id || id.getInt() < 0)
      return op.emitOpError("requires a nonnegative identity");
    if (isa<SignalOp, ConstantOp>(op)) {
      if (!values.insert(id.getInt()).second)
        return op.emitOpError("duplicate Storage value identity");
      continue;
    }
    if (!isa<ReadOp, ReadFieldOp, WriteOp, WriteFieldOp, UpdateOp,
             UpdateFieldOp, ForeachOp, ForeachFieldOp, CamWriteOp, CamQueryOp>(
            op))
      return op.emitOpError(
          "unsupported operation in captured Storage contract");
    auto order = op.getAttrOfType<IntegerAttr>("ordinal");
    if (!order || order.getInt() != ordinal++ ||
        !operations.insert(id.getInt()).second)
      return op.emitOpError("invalid Storage operation order");
    auto ids = op.getAttrOfType<DenseI64ArrayAttr>("result_ids");
    auto signals = op.getAttrOfType<ArrayAttr>("result_signals");
    if (op.getNumResults()) {
      if (!ids || !signals || ids.size() != op.getNumResults() ||
          signals.size() != size_t(ids.size()))
        return op.emitOpError("invalid Storage result bindings");
      for (auto [result, resultId, signal] :
           llvm::zip(op.getResults(), ids.asArrayRef(), signals))
        if (!isLogicalType(result.getType()) || resultId < 0 ||
            !values.insert(resultId).second ||
            !isValidSignalBinding(signal, result.getType()))
          return op.emitOpError("invalid or multiply defined Storage result");
    }
    for (auto operand : op.getOperands())
      if (!operand.getDefiningOp() ||
          operand.getDefiningOp()->getBlock() != &getBody().front())
        return op.emitOpError("operand must belong to this Storage contract");
    if (failed(verifyOperation(op, *this)))
      return failure();
  }
  return success();
}

#define GET_OP_CLASSES
#include "circt/Dialect/Intention/Intention.cpp.inc"
