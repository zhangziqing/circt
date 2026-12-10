// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "circt/Dialect/FIRRTL/FIRRTLDialect.h"
#include "circt/Dialect/Intention/IntentionOps.h"
using namespace circt::intention;
void IntentionDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "circt/Dialect/Intention/Intention.cpp.inc"
      >();
}
#include "circt/Dialect/Intention/IntentionDialect.cpp.inc"
