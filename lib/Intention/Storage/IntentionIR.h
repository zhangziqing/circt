// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_INTENTION_IR_H
#define CIRCT_EXPORTCPP_INTENTION_IR_H

#include "Entry.h"
#include "IntentionInternals.h"
#include "circt/Dialect/Intention/IntentionOps.h"
#include "circt/Intention/Compiler.h"
#include "circt/Target/ExportCpp.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include <map>
#include <string>
#include <vector>

namespace circt::ExportCpp {
using intention::CapturedFunction;
using intention::IntentionArtifacts;
using intention::IntentionCompileKind;
using intention::IntentionCompiler;
using intention::IntentionImporter;
using intention::isEquivalentCapturedFunction;
using intention::readCapturedFunction;
using intention::resolveIntentionBodies;
enum class StorageOpKind {
  Read,
  ReadField,
  Write,
  WriteField,
  Update,
  UpdateField,
  Foreach,
  ForeachField,
  CamWrite,
  CamQuery
};
struct StorageOperation {
  uint64_t id = 0, function = 0, guard = 0, index = 0, value = 0;
  StorageOpKind kind = StorageOpKind::Read;
  std::string query, path;
  unsigned maxHits = 0;
  std::vector<uint64_t> parameters, results;
};
struct StorageReset {
  unsigned index = 0;
  EntryField field;
  std::string value;
};
/// Derived Storage backend analysis/emitter view parsed from `StorageOp`.
/// The MLIR dialect `intention.storage` remains the authoritative IR.
struct StorageModel {
  StorageModel() = default;
  StorageModel(StorageModel &&) = default;
  StorageModel &operator=(StorageModel &&) = default;
  StorageModel(const StorageModel &) = delete;
  StorageModel &operator=(const StorageModel &) = delete;
  intention::StorageOp operation;
  uint64_t id = 0;
  unsigned entries = 0;
  bool initialized = false;
  EntryLayout entry;
  std::map<uint64_t, unsigned> valueWidths;
  std::vector<CapturedFunction> functions;
  std::vector<StorageOperation> operations;
  std::vector<StorageReset> resets;
};

llvm::Expected<std::vector<StorageModel>>
readStorageModels(mlir::ModuleOp module);
EntryField storageMember(const EntryLayout &shape, llvm::StringRef path);
} // namespace circt::ExportCpp
#endif
