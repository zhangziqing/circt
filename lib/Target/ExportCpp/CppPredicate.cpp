//===- CppPredicate.cpp - Bitmap predicate decomposition ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Target/ExportCpp.h"
#include "circt/Dialect/HW/HWOps.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Support/JSON.h"

using namespace circt;
using namespace mlir;

LogicalResult ExportCpp::exportCppPredicate(ModuleOp module,
                                           llvm::raw_ostream &os,
                                           llvm::raw_ostream &planOS,
                                           unsigned entryInput,
                                           llvm::ArrayRef<unsigned> fieldBits) {
  // Validate the complete original function before attempting an optimization.
  std::string original;
  llvm::raw_string_ostream originalOS(original);
  if (failed(exportCpp(module, originalOS)))
    return failure();
  auto hwModule = *module.getOps<hw::HWModuleOp>().begin();
  auto &body = hwModule.getBody().front();
  if (entryInput >= body.getNumArguments())
    return hwModule.emitError("predicate Entry input is out of range");
  auto entryWidth = cast<IntegerType>(body.getArgument(entryInput).getType()).getWidth();
  if (!body.getTerminator()->getOperand(0).getType().isInteger(1))
    return hwModule.emitError("predicate result must be one bit");
  llvm::SmallSet<unsigned, 8> unique;
  for (unsigned bit : fieldBits)
    if (bit >= entryWidth || !unique.insert(bit).second)
      return hwModule.emitError("predicate field bit is out of range or duplicated");

  llvm::json::Array widths;
  for (auto arg : body.getArguments())
    widths.push_back(cast<IntegerType>(arg.getType()).getWidth());
  llvm::json::Object plan{{"version", 1},
                          {"module", hwModule.getName().str()},
                          {"entry_input", entryInput},
                          {"input_widths", std::move(widths)},
                          {"fields", llvm::json::Array{}},
                          {"mode", "scan"}};
  os << originalOS.str();
  planOS << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(plan)));
  return success();
}
