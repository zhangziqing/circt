// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_STORAGE_DESCRIPTOR_H
#define CIRCT_EXPORTCPP_STORAGE_DESCRIPTOR_H

#include "circt/Target/ExportCpp.h"
#include "Entry.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include <map>
#include <string>
#include <vector>

namespace circt::ExportCpp {
struct StorageFunction {
  uint64_t id = 0;
  std::string module, body;
  mlir::OwningOpRef<mlir::ModuleOp> ir;
  std::vector<EntrySchema> inputs;
  EntrySchema output;
};
struct StorageOperation {
  uint64_t id = 0, function = 0, guard = 0, index = 0, value = 0;
  std::string kind, query, path;
  unsigned maxHits = 0;
  std::vector<uint64_t> parameters, results;
};
struct StorageReset {
  unsigned index = 0;
  EntryField field;
  std::string value;
};
struct StorageDescriptor {
  StorageDescriptor() = default;
  StorageDescriptor(StorageDescriptor &&) = default;
  StorageDescriptor &operator=(StorageDescriptor &&) = default;
  StorageDescriptor(const StorageDescriptor &) = delete;
  StorageDescriptor &operator=(const StorageDescriptor &) = delete;
  uint64_t id = 0;
  unsigned entries = 0;
  bool initialized = false;
  EntrySchema entry;
  std::map<uint64_t, EntrySchema> values;
  std::vector<StorageFunction> functions;
  std::vector<StorageOperation> operations;
  std::vector<StorageReset> resets;
};

llvm::Expected<std::vector<StorageDescriptor>>
parseStorageDescriptors(const llvm::json::Value &input, mlir::MLIRContext &context, StorageImporter import);
EntryField storageMember(const EntrySchema &shape,
                                   llvm::StringRef path);
} // namespace circt::ExportCpp
#endif
