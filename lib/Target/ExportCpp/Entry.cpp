//===- Entry.cpp - Logical Entry schema and packed input lowering
//----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Entry.h"
#include "IntentionIR.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Target/ExportCpp.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/STLExtras.h"
#include <algorithm>

using namespace circt;
using namespace mlir;
using namespace circt::ExportCpp;

namespace {
LogicalResult collectFields(firrtl::FIRRTLBaseType type, std::string path,
                            llvm::SmallVector<unsigned> indices,
                            EntryLayout &schema) {
  if (auto bundle = dyn_cast<firrtl::BundleType>(type)) {
    for (unsigned i = bundle.getNumElements(); i-- > 0;) {
      auto field = bundle.getElement(i);
      auto child = indices;
      child.push_back(i);
      if (field.isFlip ||
          failed(collectFields(field.type,
                               path + "." + field.name.getValue().str(),
                               std::move(child), schema)))
        return failure();
    }
    return success(!bundle.getElements().empty());
  }
  if (auto vector = dyn_cast<firrtl::FVectorType>(type)) {
    for (unsigned i = 0; i < vector.getNumElements(); ++i) {
      auto child = indices;
      child.push_back(i);
      if (failed(collectFields(vector.getElementType(),
                               path + "[" + std::to_string(i) + "]",
                               std::move(child), schema)))
        return failure();
    }
    return success(vector.getNumElements() != 0);
  }
  if (!isa<firrtl::UIntType, firrtl::SIntType>(type))
    return failure();
  auto width = type.getBitWidthOrSentinel();
  if (width < 1)
    return failure();
  schema.fields.push_back({std::move(path), type, schema.width, unsigned(width),
                           std::move(indices)});
  schema.width += width;
  return success();
}
} // namespace

namespace {
Value unpackEntry(OpBuilder &builder, Location loc, Type type, Value packed,
                  const EntryLayout &schema, unsigned &nextField) {
  if (auto bundle = dyn_cast<firrtl::BundleType>(type)) {
    SmallVector<Value> fields(bundle.getNumElements());
    for (unsigned i = bundle.getNumElements(); i-- > 0;)
      fields[i] = unpackEntry(builder, loc, bundle.getElement(i).type, packed,
                              schema, nextField);
    return builder.create<firrtl::BundleCreateOp>(loc, bundle, fields);
  }
  if (auto vector = dyn_cast<firrtl::FVectorType>(type)) {
    SmallVector<Value> elements;
    for (unsigned i = 0; i < vector.getNumElements(); ++i)
      elements.push_back(unpackEntry(builder, loc, vector.getElementType(),
                                     packed, schema, nextField));
    return builder.create<firrtl::VectorCreateOp>(loc, vector, elements);
  }
  const auto &field = schema.fields[nextField++];
  Value bits = builder.create<firrtl::BitsPrimOp>(
      loc, packed, field.offset + field.width - 1, field.offset);
  if (isa<firrtl::SIntType>(type))
    bits = builder.create<firrtl::AsSIntPrimOp>(loc, bits);
  return bits;
}
} // namespace

FailureOr<EntryLayout> EntryLayout::get(Type type) {
  EntryLayout schema;
  schema.type = dyn_cast<firrtl::FIRRTLBaseType>(type);
  if (!schema.type || failed(collectFields(schema.type, "", {}, schema)))
    return failure();
  return schema;
}

llvm::SmallVector<EntrySlice> EntryLayout::slices(unsigned offset,
                                                  unsigned width) const {
  llvm::SmallVector<EntrySlice> result;
  for (auto field : llvm::enumerate(fields)) {
    unsigned low = std::max(offset, field.value().offset);
    unsigned high =
        std::min(offset + width, field.value().offset + field.value().width);
    if (low < high)
      result.push_back({unsigned(field.index()), low - field.value().offset,
                        high - low, low - offset});
  }
  return result;
}

FailureOr<EntryLayout> ExportCpp::getCppEntry(ModuleOp module) {
  auto type = module->getAttrOfType<TypeAttr>("cpp.entry_type");
  if (!type)
    return EntryLayout{};
  auto schema = EntryLayout::get(type.getValue());
  if (failed(schema))
    return module.emitError("invalid preserved C++ Entry type");
  return schema;
}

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
    if (integer.getWidthOrSentinel() < 1)
      return success();
  auto schema = EntryLayout::get(entry.getType());
  if (failed(schema))
    return function.emitError(
        "C++ Entry requires nonempty passive integer fields with known widths");
  auto original = schema->type;
  if (schema->width < 1)
    return function.emitError("C++ Entry must have a positive known width");
  module->setAttr("cpp.entry_type", TypeAttr::get(original));
  auto packed = firrtl::UIntType::get(module.getContext(), schema->width);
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
  unsigned nextField = 0;
  auto unpack = unpackEntry(builder, function.getLoc(), original, entry,
                            *schema, nextField);
  for (auto *use : uses)
    use->set(unpack);
  return success();
}

std::optional<EntryField> EntryLayout::member(llvm::StringRef path) const {
  EntryField result{"", type, 0, width, {}};
  while (!path.empty()) {
    if (auto bundle = dyn_cast<firrtl::BundleType>(result.type)) {
      unsigned offset = 0;
      bool found = false;
      for (unsigned i = bundle.getNumElements(); i-- > 0;) {
        auto field = bundle.getElement(i);
        auto prefix = ("." + field.name.getValue()).str();
        if (path.starts_with(prefix) &&
            (path.size() == prefix.size() || path[prefix.size()] == '.' ||
             path[prefix.size()] == '[')) {
          path = path.drop_front(prefix.size());
          result.path += prefix;
          result.offset += offset;
          result.type = field.type;
          result.indices.push_back(i);
          found = true;
          break;
        }
        offset += *firrtl::getBitWidth(field.type);
      }
      if (!found)
        return std::nullopt;
    } else if (auto vector = dyn_cast<firrtl::FVectorType>(result.type)) {
      if (!path.consume_front("["))
        return std::nullopt;
      auto close = path.find(']');
      unsigned index = 0;
      if (close == llvm::StringRef::npos ||
          path.take_front(close).getAsInteger(10, index) ||
          index >= vector.getNumElements())
        return std::nullopt;
      path = path.drop_front(close + 1);
      result.path += "[" + std::to_string(index) + "]";
      result.type = vector.getElementType();
      result.offset += index * *firrtl::getBitWidth(result.type);
      result.indices.push_back(index);
    } else
      return std::nullopt;
  }
  result.width = *firrtl::getBitWidth(result.type);
  return result;
}

EntryField circt::ExportCpp::intentionMember(const EntryLayout &shape,
                                             mlir::ArrayAttr path) {
  EntryField result{"", shape.type, 0, shape.width, {}};
  if (!path)
    return result;
  for (auto step : path) {
    if (auto name = mlir::dyn_cast<mlir::StringAttr>(step)) {
      auto bundle = mlir::cast<firrtl::BundleType>(result.type);
      for (unsigned i = bundle.getNumElements(); i-- > 0;) {
        auto field = bundle.getElement(i);
        if (field.name == name) {
          result.type = field.type;
          result.indices.push_back(i);
          result.path += ("." + name.getValue()).str();
          break;
        }
        result.offset += *firrtl::getBitWidth(field.type);
      }
    } else {
      auto index =
          mlir::cast<mlir::IntegerAttr>(step).getValue().getZExtValue();
      auto vector = mlir::cast<firrtl::FVectorType>(result.type);
      result.type = vector.getElementType();
      result.offset += index * *firrtl::getBitWidth(result.type);
      result.indices.push_back(index);
      result.path += "[" + std::to_string(index) + "]";
    }
  }
  result.width = *firrtl::getBitWidth(result.type);
  return result;
}
