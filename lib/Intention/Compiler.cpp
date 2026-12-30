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
using namespace llvm;
using namespace mlir;

Expected<IntentionArtifacts>
circt::intention::compileIntention(ModuleOp module, StringRef sourceDirectory,
                                   IntentionCompiler compile,
                                   IntentionImporter import, ModuleOp design,
                                   bool batchReads) {
  return ExportCpp::compileCppStorage(module, sourceDirectory, compile, import,
                                      design, batchReads);
}

LogicalResult circt::intention::exportIntention(ModuleOp module,
                                                StringRef directory,
                                                StringRef sourceDirectory,
                                                IntentionCompiler compile,
                                                IntentionImporter import) {
  return ExportCpp::exportCppStorage(module, directory, sourceDirectory,
                                     compile, import);
}

LogicalResult circt::intention::exportStorageLayout(ModuleOp module,
                                                    raw_ostream &os) {
  return ExportCpp::exportCppLayout(module, os);
}

LogicalResult circt::intention::prepareStorageEntry(ModuleOp module) {
  return ExportCpp::prepareCppEntry(module);
}

LogicalResult circt::intention::exportStorageCallback(ModuleOp module,
                                                      raw_ostream &os) {
  return ExportCpp::exportStorageCallbackImpl(module, os);
}

LogicalResult circt::intention::exportStoragePredicate(ModuleOp module,
                                                       raw_ostream &os,
                                                       bool disableFilter) {
  return ExportCpp::exportCppPredicate(module, os, disableFilter);
}
