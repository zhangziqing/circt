//===- CapturedFunction.cpp - Captured FIRRTL callback loading ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "IntentionInternals.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"

using namespace circt;
using namespace circt::intention;
using namespace llvm;
using namespace mlir;

LogicalResult circt::intention::resolveIntentionBodies(
    ModuleOp module, StringRef directory, IntentionImporter import) {
  auto result = module.walk([&](FunctionOp function) {
    auto source = function.getSourceFile();
    if (!source)
      return WalkResult::advance();
    if (!function.getBody().front().empty()) {
      function.emitOpError("cannot specify source_file beside a FIRRTL body");
      return WalkResult::interrupt();
    }
    SmallString<256> path(*source);
    if (!sys::path::is_absolute(path)) {
      path = directory;
      sys::path::append(path, *source);
    }
    auto file = MemoryBuffer::getFile(path);
    if (!file) {
      function.emitOpError("cannot read callback source ")
          << path << ": " << file.getError().message();
      return WalkResult::interrupt();
    }
    auto imported = import((*file)->getBuffer());
    if (!imported)
      return WalkResult::interrupt();
    auto circuits = imported->getOps<firrtl::CircuitOp>();
    if (!llvm::hasSingleElement(circuits) ||
        imported->getBody()->getOperations().size() != 1) {
      function.emitOpError(
          "callback source must contain exactly one FIRRTL circuit");
      return WalkResult::interrupt();
    }
    (*circuits.begin())
        ->moveBefore(&function.getBody().front(),
                     function.getBody().front().end());
    function->removeAttr("source_file");
    return WalkResult::advance();
  });
  return result.wasInterrupted() ? failure() : verify(module);
}

Expected<CapturedFunction>
circt::intention::readCapturedFunction(FunctionOp function) {
  if (function.getBody().front().empty()) {
    function.emitOpError("unresolved callback source_file");
    return createStringError(inconvertibleErrorCode(),
                             "unresolved Intention callback");
  }
  CapturedFunction callback;
  callback.id = function.getId();
  callback.module = function.getModuleName().str();
  callback.ir = ModuleOp::create(function.getLoc());
  callback.ir->getBody()->push_back(
      function.getBody().front().front().clone());
  for (auto input : function.getInputs())
    callback.inputTypes.push_back(cast<TypeAttr>(input).getValue());
  callback.outputType = function.getOutput();
  return std::move(callback);
}

bool circt::intention::isEquivalentCapturedFunction(
    const CapturedFunction &lhs, const CapturedFunction &rhs) {
  if (lhs.module != rhs.module || lhs.outputType != rhs.outputType ||
      lhs.inputTypes.size() != rhs.inputTypes.size())
    return false;
  for (auto [prev, curr] : llvm::zip(lhs.inputTypes, rhs.inputTypes))
    if (prev != curr)
      return false;
  return OperationEquivalence::isEquivalentTo(
      *lhs.ir, *rhs.ir, OperationEquivalence::IgnoreLocations);
}
