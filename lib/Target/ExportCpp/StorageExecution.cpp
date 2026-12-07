// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "StorageABI.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include <utility>

using namespace llvm;
using namespace circt::ExportCpp;
namespace {
unsigned words(unsigned width) { return (width + 63) / 64; }
std::string constant(unsigned width, StringRef decimal) {
  APInt bits;
  const bool invalid = decimal.getAsInteger(10, bits);
  assert(!invalid && "validated reset constant");
  (void)invalid;
  bits = bits.zextOrTrunc(width);
  auto word = [&](unsigned i) {
    return "UINT64_C(" +
           std::to_string(bits.extractBitsAsZExtValue(
               std::min(64u, width - i * 64), i * 64)) +
           ")";
  };
  if (width <= 64)
    return word(0);
  std::string result = "intention::Bits<" + std::to_string(width) +
                       ">::from_words(std::array<std::uint64_t, " +
                       std::to_string(words(width)) + ">{{";
  for (unsigned i = 0; i < words(width); ++i)
    result += (i ? ", " : "") + word(i);
  return result + "}})";
}
void readFunctions(raw_ostream &os, const StorageDescriptor &s) {
  std::vector<const StorageOperation *> reads;
  for (auto &op : s.operations)
    if (op.kind == "ReadOp" || op.kind == "ReadFieldOp")
      reads.push_back(&op);
  if (reads.empty())
    return;
  auto current = "storage_" + std::to_string(s.id) + "[epoch != 0]";
  auto access = [&](const StorageOperation &op, StringRef index) {
    std::string method = "read";
    if (op.kind == "ReadFieldOp") {
      auto &field = storageMember(s.entry, op.path);
      method = "readField<" + std::to_string(field.offset) + ", " +
               std::to_string(field.width) + ">";
    }
    return current + "." + method + "(" + index.str() + ")";
  };
  bool emittedRead = false;
  for (auto *op : reads) {
    const bool field = op->kind == "ReadFieldOp";
    if (!field && std::exchange(emittedRead, true))
      continue;
    auto width = storageMember(s.entry, op->path).width;
    auto symbol = storageSymbol(field ? "read_field" : "read", s.id);
    if (field)
      symbol += "_" + std::to_string(op->id);
    if (width <= 64)
      os << "extern \"C\" unsigned long long " << symbol
         << "(unsigned long long index, svBit epoch) { return "
         << access(*op, "index") << "; }\n";
    else {
      os << "extern \"C\" void " << symbol
         << "(unsigned long long index, svBit epoch";
      for (unsigned i = 0; i < words(width); ++i)
        os << ", unsigned long long *word_" << i;
      os << ") {\n  const auto value = " << access(*op, "index") << ";\n";
      for (unsigned i = 0; i < words(width); ++i)
        os << "  *word_" << i << " = value.word(" << i << ");\n";
      os << "}\n";
    }
  }
  os << "extern \"C\" void " << storageSymbol("read_batch", s.id)
     << "(svBit epoch";
  for (auto item : llvm::enumerate(reads)) {
    os << ", unsigned long long index_" << item.index();
    for (unsigned j = 0;
         j < words(storageMember(s.entry, item.value()->path).width); ++j)
      os << ", unsigned long long *value_" << item.index() << "_word_" << j;
  }
  os << ") {\n";
  for (auto item : llvm::enumerate(reads)) {
    auto i = item.index();
    auto width = storageMember(s.entry, item.value()->path).width;
    os << "  const auto value_" << i << " = "
       << access(*item.value(), "index_" + std::to_string(i)) << ";\n";
    for (unsigned j = 0; j < words(width); ++j) {
      os << "  *value_" << i << "_word_" << j << " = value_" << i;
      if (width > 64)
        os << ".word(" << j << ")";
      os << ";\n";
    }
  }
  os << "}\n";
}
void cycleFunction(raw_ostream &os, const StorageDescriptor &s) {
  auto ports = storageCyclePorts(s);
  os << "extern \"C\" void " << storageSymbol("cycle", s.id) << "(svBit epoch"
     << storageCppArguments(ports) << ") {\n"
     << storageCppAliases(ports) << "  auto &next = storage_" << s.id
     << "[epoch == 0];\n"
     << "  const auto &current = storage_" << s.id
     << "[epoch != 0];\n  next = current;\n";
  unsigned index = 0;
  for (auto &op : s.operations) {
    auto &field = storageMember(s.entry, op.path);
    if (op.kind == "WriteOp" || op.kind == "WriteFieldOp") {
      os << "  next.write<" << field.offset << ", " << field.width << ">(guard_"
         << index << " != 0, index_" << index << ", value_" << index << ");\n";
      ++index;
    } else if (op.kind == "UpdateOp" || op.kind == "UpdateFieldOp" ||
               op.kind == "CamWriteOp") {
      auto suffix = std::to_string(op.id);
      os << "  next.";
      if (op.kind == "UpdateOp")
        os << "update(current, ";
      else if (op.kind == "UpdateFieldOp") {
        auto &read = storageMember(s.entry, op.readPath);
        os << "updateField<" << read.offset << ", " << read.width << ", "
           << field.offset << ", " << field.width << ">(current, ";
      } else
        os << "camWrite<" << field.offset << ", " << field.width
           << ">(current, ";
      os << "function_guard_" << suffix << " != 0, ";
      if (op.kind == "CamWriteOp")
        os << "function_value_" << suffix << ", ";
      os << "intention_function_" << op.function << "_columns{}";
      for (unsigned i = 0; i < op.parameters.size(); ++i)
        os << ", function_parameter_" << suffix << "_" << i;
      os << ");\n";
    }
  }
  if (s.resets.empty())
    os << "  (void)reset;\n";
  else {
    os << "  if (reset != 0) {\n";
    for (auto &r : s.resets)
      os << "    next.write<" << r.field.offset << ", " << r.field.width
         << ">(true, " << r.index << ", " << constant(r.field.width, r.value)
         << ");\n";
    os << "  }\n";
  }
  os << "}\n";
}
} // namespace
std::string
circt::ExportCpp::storageExecutionCpp(ArrayRef<StorageDescriptor> models) {
  std::string result;
  raw_string_ostream os(result);
  os << "// Generated by CIRCT from captured Storage semantics. Do not edit.\n"
     << "// Callbacks read committed state; ordered writes precede "
        "clock-sampled reset.\n"
     << "#include \"storage.hpp\"\n#include \"svdpi.h\"\n";
  bool functions = false;
  for (auto &s : models) {
    os << "#include \"storage_layout_" << s.id << ".hpp\"\n";
    functions |= !s.functions.empty();
  }
  if (functions)
    os << "#include \"storage_functions.hpp\"\n";
  for (auto &s : models) {
    os << "using Model_" << s.id << " = intention::StorageModelWithLayout<"
       << s.entries << ", layout_Storage_" << s.id << ">;\n"
       << "static std::array<Model_" << s.id << ", 2> storage_" << s.id
       << ";\n";
    readFunctions(os, s);
    for (auto &op : s.operations)
      if (op.kind == "ForeachOp" || op.kind == "CamQueryOp")
        os << storageQueryCpp(s, op);
    cycleFunction(os, s);
  }
  return result;
}
