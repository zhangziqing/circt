//===- Artifacts.h - Intention compiler artifact publication ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_INTENTION_ARTIFACTS_H
#define CIRCT_INTENTION_ARTIFACTS_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"
#include <map>
#include <string>

namespace circt::intention {

/// Map from relative artifact path to generated file contents.
using IntentionArtifacts = std::map<std::string, std::string>;

/// Write previously compiled Intention artifacts below \p directory. All files
/// are compiled before this function is called; a write failure can leave a
/// subset of the artifacts on disk.
mlir::LogicalResult writeIntentionArtifacts(mlir::ModuleOp module,
                                            llvm::StringRef directory,
                                            const IntentionArtifacts &files);

} // namespace circt::intention

#endif // CIRCT_INTENTION_ARTIFACTS_H
