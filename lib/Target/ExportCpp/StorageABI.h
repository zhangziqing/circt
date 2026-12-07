// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_STORAGE_ABI_H
#define CIRCT_EXPORTCPP_STORAGE_ABI_H
#include "StorageDescriptor.h"
#include "llvm/ADT/ArrayRef.h"

namespace circt::ExportCpp {
struct StoragePort {
  std::string name;
  unsigned width;
};
struct StorageResultField {
  unsigned width, offset;
};
struct StorageResultPacking {
  std::vector<StorageResultField> fields;
  unsigned words = 0;
  explicit StorageResultPacking(llvm::ArrayRef<unsigned> widths);
};
std::string storageSymbol(llvm::StringRef kind, uint64_t storage);
std::vector<StoragePort> storageCyclePorts(const StorageDescriptor &storage);
std::string storageCppArguments(llvm::ArrayRef<StoragePort> ports);
std::string storageCppAliases(llvm::ArrayRef<StoragePort> ports);
llvm::Expected<llvm::json::Object>
storageBridge(const llvm::json::Value &request);
} // namespace circt::ExportCpp
#endif
