//===- CppSupport.h - Shared C++17 formatting helpers -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_TARGET_EXPORTCPP_CPPSUPPORT_H
#define CIRCT_TARGET_EXPORTCPP_CPPSUPPORT_H

#include "circt/Target/ExportCpp.h"
#include "mlir/IR/Operation.h"
#include <string>

namespace circt::ExportCpp {

/// Format the C++ sign-bit mask expression for \p width bits (1..64).
std::string signBitForWidth(unsigned width);

/// Return true if \p name is safe to emit as a standalone C++ identifier.
bool isCppIdentifier(llvm::StringRef name);

/// Return true for documentation-only metadata ops ignored during C++ export.
bool isMetadataOperation(mlir::Operation &op);

} // namespace circt::ExportCpp

#endif // CIRCT_TARGET_EXPORTCPP_CPPSUPPORT_H
