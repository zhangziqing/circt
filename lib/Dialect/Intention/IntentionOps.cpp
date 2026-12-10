// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "circt/Dialect/Intention/IntentionOps.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/MathExtras.h"
#include <limits>
using namespace circt;
using namespace circt::intention;
using namespace mlir;

static bool logicalType(Type type) {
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
          !logicalType(field.type))
        return false;
  } else if (auto vector = dyn_cast<firrtl::FVectorType>(type)) {
    if (!vector.getNumElements() || !logicalType(vector.getElementType()))
      return false;
  } else {
    return false;
  }
  auto width = firrtl::getBitWidth(cast<firrtl::FIRRTLBaseType>(type));
  return width && *width > 0 && *width <= std::numeric_limits<int>::max();
}
static int64_t width(Type type) {
  return *firrtl::getBitWidth(cast<firrtl::FIRRTLBaseType>(type));
}
static bool signalBinding(Attribute attr, Type type) {
  auto signal = dyn_cast_or_null<DictionaryAttr>(attr);
  if (!signal)
    return false;
  auto target = signal.getAs<StringAttr>("target");
  auto source = signal.getAs<TypeAttr>("type");
  return target && !target.getValue().empty() && source &&
         logicalType(source.getValue()) &&
         (source.getValue() == type ||
          source.getValue() ==
              firrtl::UIntType::get(type.getContext(), width(type)));
}
static bool positiveWidths(llvm::ArrayRef<int64_t> widths,
                           bool allowEmpty = false) {
  return (allowEmpty || !widths.empty()) &&
         llvm::all_of(widths, [](int64_t value) {
           return value > 0 && value <= std::numeric_limits<int>::max();
         });
}
static bool bridgeIdentifier(StringRef name) {
  return !name.empty() &&
         (llvm::isAlpha(name.front()) || name.front() == '_') &&
         llvm::all_of(name,
                      [](char c) { return llvm::isAlnum(c) || c == '_'; });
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
LogicalResult BridgeReadOp::verify() {
  if (getStorageAttr().getInt() < 0 || getOpAttr().getInt() < 0 ||
      getWidthAttr().getInt() <= 0 ||
      getWidth() > std::numeric_limits<int>::max())
    return emitOpError("requires nonnegative identities and a positive width");
  return success();
}
LogicalResult BridgeReadFieldOp::verify() {
  if (getStorageAttr().getInt() < 0 || getOpAttr().getInt() < 0 ||
      getWidthAttr().getInt() <= 0 ||
      getWidth() > std::numeric_limits<int>::max())
    return emitOpError("requires nonnegative identities and a positive width");
  return success();
}
LogicalResult BridgeBatchOp::verify() {
  if (getStorageAttr().getInt() < 0 || !positiveWidths(getWidths()))
    return emitOpError(
        "requires a nonnegative identity and positive read widths");
  return success();
}
LogicalResult BridgeQueryOp::verify() {
  if (getStorageAttr().getInt() < 0 || getOpAttr().getInt() < 0 ||
      getFunctionAttr().getInt() < 0 ||
      !positiveWidths(getParameters(), true) || !positiveWidths(getResults()))
    return emitOpError("requires nonnegative identities and positive widths");
  return success();
}
LogicalResult BridgeCycleOp::verify() {
  if (getStorageAttr().getInt() < 0 || getPorts().empty())
    return emitOpError("requires a nonnegative identity and cycle ports");
  SmallVector<std::pair<StringRef, int64_t>> ports;
  llvm::StringSet<> names;
  for (auto item : getPorts()) {
    auto port = dyn_cast<DictionaryAttr>(item);
    auto name = port ? port.getAs<StringAttr>("name") : StringAttr();
    auto width = port ? port.getAs<IntegerAttr>("width") : IntegerAttr();
    if (!name || !bridgeIdentifier(name.getValue()) || !width ||
        !width.getValue().isSignedIntN(64) || width.getInt() <= 0 ||
        width.getInt() > std::numeric_limits<int>::max() ||
        !names.insert(name.getValue()).second)
      return emitOpError("contains an invalid or duplicate cycle port");
    ports.emplace_back(name.getValue(), width.getInt());
  }
  if (ports.front().first != "reset" || ports.front().second != 1)
    return emitOpError("requires reset as its first one-bit port");
  llvm::StringSet<> guards;
  for (auto item : getGuards()) {
    auto guard = dyn_cast<StringAttr>(item);
    if (!guard || !bridgeIdentifier(guard.getValue()) ||
        !guards.insert(guard.getValue()).second ||
        !llvm::any_of(ports, [&](auto port) {
          return port.first == guard.getValue() && port.second == 1;
        }))
      return emitOpError("contains an invalid cycle guard");
  }
  return success();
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

LogicalResult StorageOp::verifyRegions() {
  auto u1 = firrtl::UIntType::get(getContext(), 1);
  if (getIdAttr().getInt() < 0 || getEntriesAttr().getInt() <= 0 ||
      getEntries() > unsigned(std::numeric_limits<int>::max()) ||
      !logicalType(getEntry()))
    return emitOpError("requires a nonnegative identity, positive capacity and "
                       "known passive entry type");
  if (getPacking() != "chisel-asUInt-lsb-first-v1")
    return emitOpError("requires chisel-asUInt-lsb-first-v1 packing");
  if (!getSynchronous() || !getActiveHigh())
    return emitOpError("requires clock-sampled active-high reset");
  if (!signalBinding(getClock(), u1) || !signalBinding(getReset(), u1))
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
    for (auto item : fields) {
      auto field = dyn_cast<DictionaryAttr>(item);
      auto path = field ? field.getAs<ArrayAttr>("path") : ArrayAttr();
      auto bits = field ? field.getAs<IntegerAttr>("value") : IntegerAttr();
      auto type = path ? getFieldType(getEntry(), path) : Type();
      if (!type || !isa<firrtl::IntType>(type) ||
          !paths.insert(canonicalizeFieldPath(path)).second || !bits ||
          bits.getValue().getActiveBits() > uint64_t(width(type)))
        return emitOpError("invalid Storage reset field or value");
    }
  }
  llvm::DenseSet<int64_t> values, operations, functions;
  unsigned ordinal = 0;
  for (auto &op : getBody().front()) {
    if (auto function = dyn_cast<FunctionOp>(op)) {
      if (!functions.insert(function.getId()).second)
        return function.emitOpError("duplicate Storage function identity");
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
        if (!logicalType(result.getType()) || resultId < 0 ||
            !values.insert(resultId).second ||
            !signalBinding(signal, result.getType()))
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
LogicalResult FunctionOp::verifyRegions() {
  auto name = getModuleName();
  if (name.empty() || (!llvm::isAlpha(name.front()) && name.front() != '_') ||
      !llvm::all_of(name, [](char c) { return llvm::isAlnum(c) || c == '_'; }))
    return emitOpError("invalid Storage function module identifier");
  if (getIdAttr().getInt() < 0 || getInputs().empty() ||
      !logicalType(getOutput()))
    return emitOpError("requires a typed callback signature");
  for (auto input : getInputs()) {
    auto type = dyn_cast<TypeAttr>(input);
    if (!type || !logicalType(type.getValue()))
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
  auto circuits = getBody().front().getOps<firrtl::CircuitOp>();
  if (!llvm::hasSingleElement(circuits))
    return emitOpError("requires exactly one FIRRTL circuit");
  if (getBody().front().getOperations().size() != 1)
    return emitOpError("unexpected operation beside callback circuit");
  auto modules = (*circuits.begin()).getOps<firrtl::FModuleOp>();
  if (!llvm::hasSingleElement(modules))
    return emitOpError("requires exactly one FIRRTL callback module");
  auto module = *modules.begin();
  if (module.getName() != getModuleName() ||
      module.getNumPorts() != getInputs().size() + 1)
    return emitOpError("invalid captured Storage ports");
  for (auto input : llvm::enumerate(getInputs())) {
    auto type = cast<TypeAttr>(input.value()).getValue();
    auto actual = module.getPortType(input.index());
    if (module.getPortDirection(input.index()) != firrtl::Direction::In ||
        (actual != type &&
         (input.index() == 0 ||
          actual != firrtl::UIntType::get(getContext(), width(type)))))
      return emitOpError("invalid captured Storage input");
  }
  unsigned output = getInputs().size();
  if (module.getPortDirection(output) != firrtl::Direction::Out ||
      (module.getPortType(output) != getOutput() &&
       module.getPortType(output) !=
           firrtl::UIntType::get(getContext(), width(getOutput()))))
    return emitOpError("invalid captured Storage output");
  return success();
}
LogicalResult SignalOp::verify() {
  if (getIdAttr().getInt() < 0 || !logicalType(getValue().getType()))
    return emitOpError(
        "requires a nonnegative value identity and logical type");
  if (!signalBinding(getSignal(), getValue().getType()))
    return emitOpError("requires the original typed signal binding");
  return success();
}
LogicalResult ConstantOp::verify() {
  auto type = dyn_cast<firrtl::FIRRTLBaseType>(getValue().getType());
  if (getIdAttr().getInt() < 0 || !logicalType(type) ||
      getBits().getActiveBits() > uint64_t(*firrtl::getBitWidth(type)))
    return emitOpError("constant exceeds its logical type width");
  return success();
}

#define GET_OP_CLASSES
#include "circt/Dialect/Intention/Intention.cpp.inc"
