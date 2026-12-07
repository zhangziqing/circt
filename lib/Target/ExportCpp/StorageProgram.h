// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_STORAGE_PROGRAM_H
#define CIRCT_EXPORTCPP_STORAGE_PROGRAM_H

#include "circt/Target/ExportCpp.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include <map>
#include <string>
#include <vector>

namespace circt::ExportCpp {
struct StorageMember {
  std::string path, type;
  unsigned offset = 0, width = 0;
  bool leaf = false;
};
struct StorageShape {
  std::string type;
  unsigned width = 0;
  std::vector<StorageMember> members;
};
struct StorageFunction {
  uint64_t id = 0;
  std::string module, body;
  std::vector<StorageShape> inputs;
  StorageShape output;
};
struct StorageOperation {
  uint64_t id = 0, function = 0, guard = 0, index = 0, value = 0;
  std::string kind, query, path, readPath;
  unsigned maxHits = 0;
  std::vector<uint64_t> parameters, results;
};
struct StorageReset {
  unsigned index = 0;
  StorageMember field;
  std::string value;
};
struct StorageDescriptor {
  uint64_t id = 0;
  unsigned entries = 0;
  StorageShape entry;
  std::map<uint64_t, StorageShape> values;
  std::vector<StorageFunction> functions;
  std::vector<StorageOperation> operations;
  std::vector<StorageReset> resets;
};

llvm::Expected<std::vector<StorageDescriptor>>
parseStorageDescriptors(const llvm::json::Value &input);
std::string storageQueryCpp(const StorageDescriptor &storage,
                            const StorageOperation &operation);
std::string storageExecutionCpp(llvm::ArrayRef<StorageDescriptor> models);
std::string storageLayoutContext(const StorageDescriptor &storage);
llvm::Expected<llvm::json::Object>
compileStoragePrograms(llvm::ArrayRef<StorageDescriptor> models,
                       StorageCompiler compile);
const StorageMember &storageMember(const StorageShape &shape,
                                   llvm::StringRef path);
} // namespace circt::ExportCpp
#endif
