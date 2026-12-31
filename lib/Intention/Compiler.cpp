//===- Compiler.cpp - Public Intention compiler entrypoints ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Intention/Compiler.h"
#include "Storage/StorageInternals.h"

using namespace circt;
using namespace circt::intention;
using namespace mlir;

FailureOr<IntentionArtifacts>
circt::intention::compileIntention(ModuleOp module, StringRef sourceDirectory,
                                   IntentionCompiler compile,
                                   IntentionImporter import, ModuleOp design,
                                   bool batchReads) {
  return compileStorageContracts(module, sourceDirectory, compile, import,
                                 design, batchReads);
}
