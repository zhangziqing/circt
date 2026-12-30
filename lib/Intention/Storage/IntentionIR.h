// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_INTENTION_IR_H
#define CIRCT_EXPORTCPP_INTENTION_IR_H

#include "Entry.h"
#include "circt/Dialect/Intention/IntentionOps.h"
#include "circt/Intention/Compiler.h"
#include "circt/Target/ExportCpp.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include <map>
#include <string>
#include <vector>

namespace circt::ExportCpp {
using intention::IntentionArtifacts;
using intention::IntentionCompileKind;
using intention::IntentionCompiler;
using intention::IntentionImporter;
struct IntentionFunction {
  uint64_t id = 0;
  std::string module;
  mlir::OwningOpRef<mlir::ModuleOp> ir;
  std::vector<EntryLayout> inputs;
  EntryLayout output;
};
struct IntentionOperation {
  uint64_t id = 0, function = 0, guard = 0, index = 0, value = 0;
  std::string kind, query, path;
  unsigned maxHits = 0;
  std::vector<uint64_t> parameters, results;
};
struct IntentionReset {
  unsigned index = 0;
  EntryField field;
  std::string value;
};
struct IntentionIR {
  IntentionIR() = default;
  IntentionIR(IntentionIR &&) = default;
  IntentionIR &operator=(IntentionIR &&) = default;
  IntentionIR(const IntentionIR &) = delete;
  IntentionIR &operator=(const IntentionIR &) = delete;
  intention::StorageOp operation;
  uint64_t id = 0;
  unsigned entries = 0;
  bool initialized = false;
  EntryLayout entry;
  std::map<uint64_t, EntryLayout> values;
  std::vector<IntentionFunction> functions;
  std::vector<IntentionOperation> operations;
  std::vector<IntentionReset> resets;
};

/// Derived emitter view; the dialect remains the authoritative contract.
llvm::Expected<std::vector<IntentionIR>> readIntentionIR(mlir::ModuleOp module);
mlir::LogicalResult resolveIntentionBodies(mlir::ModuleOp module,
                                           llvm::StringRef directory,
                                           IntentionImporter import);
EntryField intentionMember(const EntryLayout &shape, llvm::StringRef path);
} // namespace circt::ExportCpp
#endif
