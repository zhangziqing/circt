//===- StorageOps.cpp - Storage domain Intention verifiers & queries ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Intention/StorageOps.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include <limits>

using namespace circt;
using namespace circt::intention;
using namespace mlir;

bool circt::intention::isStorageOperation(Operation *op) {
  return isa<ReadOp, ReadFieldOp, WriteOp, WriteFieldOp, UpdateOp,
             UpdateFieldOp, ForeachOp, ForeachFieldOp, CamWriteOp, CamQueryOp>(
      op);
}

bool circt::intention::isStorageReadOp(Operation *op) {
  return isa<ReadOp, ReadFieldOp>(op);
}

bool circt::intention::isStorageWriteOp(Operation *op) {
  return isa<WriteOp, WriteFieldOp>(op);
}

bool circt::intention::isStorageFieldOp(Operation *op) {
  return isa<ReadFieldOp, WriteFieldOp, UpdateFieldOp, ForeachFieldOp>(op);
}

bool circt::intention::isStorageCallbackOp(Operation *op) {
  return isa<UpdateOp, UpdateFieldOp, ForeachOp, ForeachFieldOp, CamWriteOp,
             CamQueryOp>(op);
}

bool circt::intention::isStorageQueryOp(Operation *op) {
  return isa<ForeachOp, ForeachFieldOp, CamQueryOp>(op);
}

StringRef circt::intention::getStorageOwnerPath(StorageOp storage) {
  if (auto path = storage.getInstancePath())
    return *path;
  return getSignalOwnerPath(storage.getClock());
}

FunctionOp circt::intention::lookupStorageFunction(StorageOp storage,
                                                   FlatSymbolRefAttr callee) {
  if (!callee)
    return {};
  return dyn_cast_or_null<FunctionOp>(
      SymbolTable::lookupSymbolIn(storage, callee));
}

ArrayAttr circt::intention::getStorageFieldPath(Operation *op) {
  return op->getAttrOfType<ArrayAttr>("field_path");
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

static LogicalResult verifyStorageOperation(Operation &op, StorageOp storage) {
  auto entry = storage.getEntry();
  auto pathAttr = op.getAttr("field_path");
  auto path = getStorageFieldPath(&op);
  bool fieldOperation = isStorageFieldOp(&op);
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
  if (isStorageReadOp(&op) || isStorageWriteOp(&op)) {
    auto index = dyn_cast<firrtl::UIntType>(operands.front().getType());
    if (!index || index.getWidthOrSentinel() < 1 ||
        index.getWidthOrSentinel() > 64)
      return op.emitOpError("Storage index must fit an unsigned word");
    if (isStorageReadOp(&op)) {
      if (op.getResult(0).getType() != selected)
        return op.emitOpError("invalid Storage read result");
    } else if (operands[1].getType() != selected) {
      return op.emitOpError("invalid Storage write value");
    }
    return success();
  }
  auto callee = op.getAttrOfType<FlatSymbolRefAttr>("callee");
  auto function = lookupStorageFunction(storage, callee);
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
    if (!isStorageOperation(&op))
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
    if (failed(verifyStorageOperation(op, *this)))
      return failure();
  }
  return success();
}
