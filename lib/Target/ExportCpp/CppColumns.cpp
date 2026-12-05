//===- CppColumns.cpp - Field layout for column C++ access
//-----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Target/ExportCpp.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/JSON.h"
#include <set>

using namespace circt;
using namespace mlir;

LogicalResult
ExportCpp::parseCppEntryLayout(ModuleOp module, llvm::StringRef text,
                               llvm::SmallVectorImpl<unsigned> &fieldWidths) {
  auto value = llvm::json::parse(text);
  if (!value) {
    module.emitError("invalid C++ Entry layout JSON: ")
        << llvm::toString(value.takeError());
    return failure();
  }
  auto invalid = [&]() {
    return module.emitError("invalid C++ Entry layout: expected version 1, "
                            "complete ordered fields and unique typed paths");
  };
  auto *layout = value->getAsObject();
  if (!layout || layout->getInteger("version") != 1 ||
      layout->getString("packing") != "lsb-first")
    return invalid();
  auto modules = module.getOps<hw::HWModuleOp>();
  if (!llvm::hasSingleElement(modules))
    return invalid();
  auto hwModule = *modules.begin();
  auto &body = hwModule.getBody().front();
  if (!body.getNumArguments())
    return invalid();
  auto input = dyn_cast<IntegerType>(body.getArgument(0).getType());
  if (!input || input.getWidth() > 64 ||
      layout->getInteger("input_width") != input.getWidth())
    return invalid();
  auto *fields = layout->getArray("fields");
  if (!fields || fields->empty())
    return invalid();
  unsigned offset = 0;
  std::set<std::string> paths;
  for (auto indexed : llvm::enumerate(*fields)) {
    auto *field = indexed.value().getAsObject();
    if (!field || field->getInteger("id") != indexed.index() ||
        field->getInteger("offset") != offset || !field->getBoolean("signed"))
      return invalid();
    auto width = field->getInteger("width");
    auto *path = field->getArray("path");
    if (!width || *width < 1 || *width > 64 || !path ||
        (path->empty() && fields->size() != 1))
      return invalid();
    for (const auto &step : *path) {
      auto *object = step.getAsObject();
      if (!object || object->size() != 1)
        return invalid();
      if (auto name = object->getString("field")) {
        if (name->empty())
          return invalid();
      } else if (auto index = object->getInteger("index")) {
        if (*index < 0)
          return invalid();
      } else {
        return invalid();
      }
    }
    if (!paths.insert(llvm::formatv("{0}", *field->get("path")).str()).second)
      return invalid();
    offset += *width;
    if (offset > input.getWidth())
      return invalid();
    fieldWidths.push_back(*width);
  }
  if (offset != input.getWidth())
    return invalid();
  return success();
}

namespace {
LogicalResult collectEntryWidths(Type type, SmallVectorImpl<unsigned> &widths) {
  if (auto bundle = dyn_cast<firrtl::BundleType>(type)) {
    for (auto field : llvm::reverse(bundle.getElements()))
      if (field.isFlip || failed(collectEntryWidths(field.type, widths)))
        return failure();
    return success(!bundle.getElements().empty());
  }
  if (auto vector = dyn_cast<firrtl::FVectorType>(type)) {
    for (unsigned i = 0; i < vector.getNumElements(); ++i)
      if (failed(collectEntryWidths(vector.getElementType(), widths)))
        return failure();
    return success(vector.getNumElements() != 0);
  }
  if (!isa<firrtl::UIntType, firrtl::SIntType>(type))
    return failure();
  auto width = cast<firrtl::FIRRTLBaseType>(type).getBitWidthOrSentinel();
  if (width < 1 || width > 64)
    return failure();
  widths.push_back(width);
  return success();
}
} // namespace

namespace {
Value unpackEntry(OpBuilder &builder, Location loc, Type type, Value packed,
                  unsigned &offset) {
  if (auto bundle = dyn_cast<firrtl::BundleType>(type)) {
    SmallVector<Value> fields(bundle.getNumElements());
    for (unsigned i = bundle.getNumElements(); i-- > 0;)
      fields[i] =
          unpackEntry(builder, loc, bundle.getElement(i).type, packed, offset);
    return builder.create<firrtl::BundleCreateOp>(loc, bundle, fields);
  }
  if (auto vector = dyn_cast<firrtl::FVectorType>(type)) {
    SmallVector<Value> elements;
    for (unsigned i = 0; i < vector.getNumElements(); ++i)
      elements.push_back(
          unpackEntry(builder, loc, vector.getElementType(), packed, offset));
    return builder.create<firrtl::VectorCreateOp>(loc, vector, elements);
  }
  auto width = cast<firrtl::FIRRTLBaseType>(type).getBitWidthOrSentinel();
  Value bits = builder.create<firrtl::BitsPrimOp>(loc, packed,
                                                  offset + width - 1, offset);
  offset += width;
  if (isa<firrtl::SIntType>(type))
    bits = builder.create<firrtl::AsSIntPrimOp>(loc, bits);
  return bits;
}
} // namespace

LogicalResult ExportCpp::prepareCppEntry(ModuleOp module) {
  auto circuits = module.getOps<firrtl::CircuitOp>();
  if (circuits.empty())
    return success();
  if (!llvm::hasSingleElement(circuits))
    return module.emitError("C++ Entry capture requires one FIRRTL circuit");
  auto functions = (*circuits.begin()).getOps<firrtl::FModuleOp>();
  if (!llvm::hasSingleElement(functions))
    return module.emitError("C++ Entry capture requires one FIRRTL module");
  auto function = *functions.begin();
  if (function.getNumPorts() == 0 ||
      function.getPortDirection(0) != firrtl::Direction::In)
    return success();
  auto entry = function.getBodyBlock()->getArgument(0);
  if (!isa<firrtl::UIntType, firrtl::SIntType, firrtl::BundleType,
           firrtl::FVectorType>(entry.getType()))
    return success(); // Let the ordinary exporter diagnose unsupported ports.
  if (auto integer = dyn_cast<firrtl::IntType>(entry.getType()))
    if (integer.getWidthOrSentinel() < 1 || integer.getWidthOrSentinel() > 64)
      return success();
  SmallVector<unsigned> widths;
  if (failed(collectEntryWidths(entry.getType(), widths)))
    return function.emitError(
        "C++ Entry requires nonempty passive integer fields with known widths");
  auto original = cast<firrtl::FIRRTLBaseType>(entry.getType());
  auto width = firrtl::getBitWidth(original);
  if (!width || *width < 1 || *width > 64)
    return function.emitError("C++ Entry must fit in 64 bits");
  module->setAttr("cpp.entry_type", TypeAttr::get(original));
  auto packed = firrtl::UIntType::get(module.getContext(), *width);
  if (original == packed)
    return success();
  SmallVector<Attribute> types(function.getPortTypes());
  types[0] = TypeAttr::get(packed);
  function->setAttr("portTypes", ArrayAttr::get(module.getContext(), types));
  entry.setType(packed);
  OpBuilder builder(function.getBodyBlock(), function.getBodyBlock()->begin());
  SmallVector<OpOperand *> uses;
  for (auto &use : entry.getUses())
    uses.push_back(&use);
  unsigned offset = 0;
  auto unpack =
      unpackEntry(builder, function.getLoc(), original, entry, offset);
  for (auto *use : uses)
    use->set(unpack);
  return success();
}

LogicalResult ExportCpp::getCppEntryWidths(ModuleOp module,
                                           SmallVectorImpl<unsigned> &widths) {
  auto type = module->getAttrOfType<TypeAttr>("cpp.entry_type");
  if (!type)
    return success();
  if (failed(collectEntryWidths(type.getValue(), widths)))
    return module.emitError("invalid preserved C++ Entry type");
  return success();
}
