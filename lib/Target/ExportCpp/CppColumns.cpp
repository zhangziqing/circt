//===- CppColumns.cpp - Field layout for column C++ access
//-----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/HW/HWOps.h"
#include "circt/Target/ExportCpp.h"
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
    if (!paths.insert(llvm::formatv("{0}", *field->get("path")).str())
             .second)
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
