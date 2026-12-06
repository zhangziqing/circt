// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_STORAGE_LAYOUT_H
#define CIRCT_EXPORTCPP_STORAGE_LAYOUT_H

#include "llvm/ADT/SmallVector.h"
#include <cstdint>

namespace circt::ExportCpp {
struct StorageAnalysis;

struct LayoutGroup {
  llvm::SmallVector<unsigned> fields;
  unsigned width;
  int64_t cost;
};

/// Physical decisions computed once, before C++ emission.
struct LayoutPlan {
  llvm::SmallVector<LayoutGroup> groups;
  llvm::SmallVector<unsigned> groupOf, shifts;
};

LayoutPlan planStorageLayout(const StorageAnalysis &analysis);
} // namespace circt::ExportCpp
#endif
