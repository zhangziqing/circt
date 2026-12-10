// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_INTENTION_IR_H
#define CIRCT_EXPORTCPP_INTENTION_IR_H

#include "Entry.h"
#include "circt/Dialect/Intention/IntentionOps.h"
#include "circt/Target/ExportCpp.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include <map>
#include <string>
#include <vector>

namespace circt::ExportCpp {
struct IntentionFunction {
  uint64_t id = 0;
  std::string module;
  mlir::OwningOpRef<mlir::ModuleOp> ir;
  std::vector<EntryLayout> inputs;
  EntryLayout output;
};
/// Emitter facts retain their source operation and SSA operands.
struct IntentionOperation {
  mlir::Operation *operation = nullptr;
  mlir::ArrayAttr path;
  mlir::Value index, value;
  llvm::SmallVector<mlir::Value> parameters;

  uint64_t getId() const;
  intention::FunctionOp getFunction() const;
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
  std::vector<IntentionFunction> functions;
  std::vector<IntentionOperation> operations;
  std::vector<IntentionReset> resets;
};

/// Derived emitter view; the dialect remains the authoritative contract.
llvm::Expected<std::vector<IntentionIR>> readIntentionIR(mlir::ModuleOp module);
mlir::LogicalResult resolveIntentionBodies(mlir::ModuleOp module,
                                           llvm::StringRef directory,
                                           IntentionImporter import);
unsigned intentionWidth(mlir::Value value);
EntryField intentionMember(const EntryLayout &shape, mlir::ArrayAttr path);
} // namespace circt::ExportCpp
#endif
