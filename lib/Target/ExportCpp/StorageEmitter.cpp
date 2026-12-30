//===- StorageEmitter.cpp - Storage C++ layout, predicate, and runtime ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CallbackEmitter.h"
#include "Emitter.h"
#include "Entry.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Target/ExportCpp.h"
#include "llvm/Support/raw_ostream.h"
#include <string>

using namespace circt;
using namespace circt::ExportCpp;
using namespace llvm;
using namespace mlir;

namespace {
class StorageColumnsHook final : public CallbackArg0Hook {
public:
  explicit StorageColumnsHook(const EntryLayout &entry) : entry(entry) {}

  bool needsCstddef() const override { return true; }

  void emitPrefix(raw_ostream &out, StringRef name,
                  StringRef returnType) const override {
    out << "struct columns_" << name << " {\n  template<class Columns>\n  "
        << returnType
        << " operator()([[maybe_unused]] const Columns &columns, "
           "[[maybe_unused]] std::size_t index";
  }

  void emitSuffix(raw_ostream &out) const override { out << "};\n"; }

  std::string emitArg0Value(unsigned width, bool useBits) const override {
    return useBits ? bitsType(width) + "{columns.read(index)}"
                   : "columns.read(index)";
  }

  void emitArg0Extract(unsigned lowBit, unsigned resultWidth, bool useBits,
                       raw_ostream &expr) const override {
    bool comma = false;
    for (auto slice : entry.slices(lowBit, resultWidth)) {
      if (comma)
        expr << " | ";
      comma = true;
      if (useBits)
        expr << bitsType(resultWidth) << "{"
             << bitsType(entry.fields[slice.field].width)
             << "{columns.template field<" << slice.field
             << ">(index)}.template slice<" << slice.offset + slice.width - 1
             << ", " << slice.offset << ">()}.shift_left(intention::Bits<64>{"
             << slice.resultOffset << "})";
      else
        expr << "(((columns.template field<" << slice.field << ">(index) >> "
             << slice.offset << ") & " << maskForWidth(slice.width) << ") << "
             << slice.resultOffset << ")";
    }
  }

private:
  const EntryLayout &entry;
};
} // namespace

LogicalResult ExportCpp::emitStorageColumnsFunction(ModuleOp module,
                                                    const EntryLayout &entry,
                                                    raw_ostream &os) {
  auto function = findSingleCppModule(module);
  if (failed(function))
    return failure();
  auto &body = function->getBody().front();
  auto argType = body.getNumArguments()
                     ? dyn_cast<IntegerType>(body.getArgument(0).getType())
                     : IntegerType();
  if (entry.fields.empty() || !argType || entry.width != argType.getWidth())
    return module.emitError("column emission requires a complete Entry layout");
  StorageColumnsHook hook(entry);
  return emitCallbackFunction(*function, os, &hook);
}
