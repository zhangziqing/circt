//===- Artifacts.cpp - Intention compiler artifact publication ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Intention/Artifacts.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/ToolOutputFile.h"

using namespace circt;
using namespace circt::intention;
using namespace llvm;
using namespace mlir;

LogicalResult
circt::intention::writeIntentionArtifacts(ModuleOp module, StringRef directory,
                                          const IntentionArtifacts &files) {
  // Finish all compilation before publishing any of the requested artifacts.
  for (const auto &[name, source] : files) {
    SmallString<256> path(directory);
    sys::path::append(path, name);
    if (auto error = sys::fs::create_directories(sys::path::parent_path(path)))
      return module.emitError("cannot create artifact directory: ")
             << error.message();
    std::error_code error;
    ToolOutputFile output(path, error, sys::fs::OF_Text);
    if (error)
      return module.emitError("cannot write artifact: ")
             << path << ": " << error.message();
    output.os() << source;
    output.os().flush();
    if (output.os().has_error())
      return module.emitError("failed writing artifact: ") << path;
    output.keep();
  }
  return success();
}
