// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "circt/Dialect/Intention/IntentionOps.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "mlir/IR/Builders.h"
using namespace circt;
using namespace circt::intention;
using namespace mlir;

static bool logicalType(Type type) {
  auto data = dyn_cast<firrtl::FIRRTLBaseType>(type);
  return data && data.isPassive() && firrtl::getBitWidth(data).value_or(0) > 0;
}
LogicalResult StorageOp::verifyRegions() {
  if (getId() < 0 || getEntries() <= 0 || !logicalType(getEntry()))
    return emitOpError("requires a nonnegative identity, positive capacity and known passive entry type");
  if (getPacking() != "chisel-asUInt-lsb-first-v1")
    return emitOpError("requires chisel-asUInt-lsb-first-v1 packing");
  if (!getSynchronous() || !getActiveHigh())
    return emitOpError("requires clock-sampled active-high reset");
  return success();
}
LogicalResult FunctionOp::verifyRegions() {
  if (getId() < 0 || getInputs().empty() || !logicalType(getOutput()))
    return emitOpError("requires a typed callback signature");
  for (auto input : getInputs()) {
    auto type = dyn_cast<TypeAttr>(input);
    if (!type || !logicalType(type.getValue()))
      return emitOpError("requires known passive callback input types");
  }
  if (getBody().front().empty())
    return getSourceFile() ? success() : emitOpError("requires a FIRRTL body or source_file");
  auto circuits = getBody().front().getOps<firrtl::CircuitOp>();
  if (!llvm::hasSingleElement(circuits))
    return emitOpError("requires exactly one FIRRTL circuit");
  return success();
}
LogicalResult SignalOp::verify() {
  if (getId() < 0 || !logicalType(getValue().getType()))
    return emitOpError("requires a nonnegative value identity and logical type");
  auto target = getSignal().getAs<StringAttr>("target");
  auto type = getSignal().getAs<TypeAttr>("type");
  if (!target || target.getValue().empty() || !type || !logicalType(type.getValue()))
    return emitOpError("requires the original typed signal binding");
  return success();
}
LogicalResult ConstantOp::verify() {
  auto type = dyn_cast<firrtl::FIRRTLBaseType>(getValue().getType());
  if (getId() < 0 || !logicalType(type) ||
      getBits().getActiveBits() > uint64_t(*firrtl::getBitWidth(type)))
    return emitOpError("constant exceeds its logical type width");
  return success();
}

#define GET_OP_CLASSES
#include "circt/Dialect/Intention/Intention.cpp.inc"
