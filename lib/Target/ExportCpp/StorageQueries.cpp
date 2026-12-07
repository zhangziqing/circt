// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "StorageABI.h"
#include "llvm/ADT/STLExtras.h"

using namespace llvm;
using namespace circt::ExportCpp;

std::string circt::ExportCpp::storageQueryCpp(const StorageDescriptor &s,
                                              const StorageOperation &op) {
  std::vector<unsigned> widths;
  for (auto id : op.results)
    widths.push_back(s.values.at(id).width);
  StorageResultPacking packing(widths);
  std::vector<StoragePort> parameters;
  std::string values;
  for (unsigned i = 0; i < op.parameters.size(); ++i) {
    auto name = "parameter_" + std::to_string(i);
    parameters.push_back({name, s.values.at(op.parameters[i]).width});
    values += ", " + name;
  }
  std::string result;
  raw_string_ostream os(result);
  os << "extern \"C\" void " << storageSymbol("query", s.id) << "_" << op.id
     << "(svBit epoch" << storageCppArguments(parameters);
  for (unsigned i = 0; i < packing.words; ++i)
    os << ", unsigned long long *word_" << i;
  os << ", svBit *overflow) {\n"
     << storageCppAliases(parameters)
     << "  *overflow = 0;\n  unsigned long long *outputs[]{";
  for (unsigned i = 0; i < packing.words; ++i)
    os << (i ? ", " : "") << "word_" << i;
  os << "};\n  for (auto *word : outputs) *word = 0;\n"
     << "  [[maybe_unused]] const unsigned offsets[]{";
  for (auto item : llvm::enumerate(packing.fields))
    os << (item.index() ? ", " : "") << item.value().offset;
  os << "};\n  [[maybe_unused]] const unsigned widths[]{";
  for (auto item : llvm::enumerate(widths))
    os << (item.index() ? ", " : "") << item.value();
  os << R"cpp(};
  [[maybe_unused]] std::size_t rank = 0;
  [[maybe_unused]] const auto append = [&](const auto &value) {
    const auto offset = offsets[rank];
    const auto width = widths[rank++];
    if constexpr (std::is_integral_v<std::decay_t<decltype(value)>>)
      *outputs[offset / 64] |= (std::uint64_t(value) & intention::mask(width)) << (offset % 64);
    else
      for (unsigned i = 0; i < (width + 63) / 64; ++i)
        *outputs[offset / 64 + i] |= value.word(i);
  };
)cpp";
  auto current = "storage_" + std::to_string(s.id) + "[epoch != 0]";
  auto callback =
      "intention_function_" + std::to_string(op.function) + "_columns{}";
  if (op.kind == "ForeachOp")
    os << "  " << current << ".foreachInto(" << callback
       << ", [&](std::size_t, const auto &value) { append(value); }" << values
       << ");\n";
  else if (op.query == "AnyMatch")
    os << "  append(" << current << ".camAny(" << callback << values << "));\n";
  else if (op.query == "HitVector") {
    os << "  const auto mask = " << current << ".camHitMask(" << callback
       << values << ");\n";
    for (unsigned i = 0; i < packing.words; ++i)
      os << "  *word_" << i << " = Model_" << s.id << "::maskWord<" << i
         << ">(mask);\n";
  } else if (op.query == "HitIndices")
    os << "  " << current << ".camHitIdxInto(" << callback
       << ", [&](std::size_t, std::uint64_t value) { append(value); }" << values
       << ");\n";
  else
    os << "  *overflow = " << current << ".camReadInto<" << op.maxHits << ">("
       << callback
       << ", [&](std::size_t, const auto &value, bool hit) { append(value); "
          "append(hit); }"
       << values << ");\n";
  os << "}\n";
  return result;
}
