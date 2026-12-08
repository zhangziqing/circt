// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef CIRCT_EXPORTCPP_ENTRY_H
#define CIRCT_EXPORTCPP_ENTRY_H

#include "circt/Dialect/FIRRTL/FIRRTLTypes.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>
#include <string>

namespace circt::ExportCpp {
struct EntryField {
  std::string path;
  firrtl::FIRRTLBaseType type;
  unsigned offset, width;
  llvm::SmallVector<unsigned> indices;
};

struct EntrySlice {
  unsigned field, offset, width, resultOffset;
};

/// Logical fields in packed hardware order, independent of physical groups.
struct EntryLayout {
  firrtl::FIRRTLBaseType type;
  llvm::SmallVector<EntryField> fields;
  unsigned width = 0;

  std::optional<EntryField> member(llvm::StringRef path) const;
  static mlir::FailureOr<EntryLayout> get(mlir::Type type);
  llvm::SmallVector<EntrySlice> slices(unsigned offset, unsigned width) const;
};

/// Recover the logical schema preserved across aggregate lowering.
mlir::FailureOr<EntryLayout> getCppEntry(mlir::ModuleOp module);
} // namespace circt::ExportCpp
#endif
