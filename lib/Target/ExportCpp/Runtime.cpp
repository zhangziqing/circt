// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Emitter.h"

using namespace circt;

void ExportCpp::emitRuntime(llvm::raw_ostream &os) {
  static constexpr const char runtime[] =
#include "Runtime.inc"
      ;
  os << runtime << "\n";
}
