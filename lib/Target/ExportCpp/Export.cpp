//===- Export.cpp - Public pure HW/Comb to C++17 export entry point -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CallbackEmitter.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Target/ExportCpp.h"

using namespace circt;
using namespace mlir;

LogicalResult ExportCpp::exportCpp(ModuleOp module, raw_ostream &os,
                                   const CallbackArg0Hook *arg0Hook) {
  return emitCallbackFunction(module, os, arg0Hook);
}

LogicalResult ExportCpp::exportCpp(hw::HWModuleOp module, raw_ostream &os,
                                   const CallbackArg0Hook *arg0Hook) {
  return emitCallbackFunction(module, os, arg0Hook);
}
