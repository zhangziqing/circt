// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Emitter.h"
#include "StorageAnalysis.h"
#include "StorageLayout.h"
#include "circt/Target/ExportCpp.h"
#include "llvm/ADT/StringExtras.h"

using namespace circt;
using namespace llvm;
using namespace mlir;

namespace {
bool isMetadataOperation(Operation &op) {
  // FIRRTL lowering retains this documentation-only object-model declaration.
  return op.getName().getStringRef() == "om.class";
}

bool isCXXKeyword(StringRef name) {
  static const char *keywords[] = {
      "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand",
      "bitor", "bool", "break", "case", "catch", "char", "char16_t",
      "char32_t", "class", "compl", "concept", "const", "consteval",
      "constexpr", "constinit", "const_cast", "continue", "co_await",
      "co_return", "co_yield", "decltype", "default", "delete", "do",
      "double", "dynamic_cast", "else", "enum", "explicit", "export",
      "extern", "false", "float", "for", "friend", "goto", "if",
      "import", "inline", "int", "long", "module", "mutable",
      "namespace", "new", "noexcept", "not", "not_eq", "nullptr",
      "operator", "or", "or_eq", "private", "protected", "public",
      "register", "reinterpret_cast", "requires", "return", "short",
      "signed", "sizeof", "static", "static_assert", "static_cast",
      "struct", "switch", "synchronized", "template", "this",
      "thread_local", "throw", "true", "try", "typedef", "typeid",
      "typename", "union", "unsigned", "using", "virtual", "void",
      "volatile", "wchar_t", "while", "xor", "xor_eq"};
  for (const char *keyword : keywords)
    if (name == keyword)
      return true;
  return false;
}

} // namespace

bool ExportCpp::isCppIdentifier(StringRef name) {
  if (name.empty() || name.front() == '_' || name.contains("__"))
    return false;
  auto isStart = [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  };
  auto isContinue = [&](char c) { return isStart(c) || isDigit(c) || c == '_'; };
  return isStart(name.front()) && llvm::all_of(name.drop_front(), isContinue) &&
         !isCXXKeyword(name) && name != "std" && name != "main";
}


LogicalResult ExportCpp::exportCpp(ModuleOp module, raw_ostream &os) {
  SmallVector<hw::HWModuleOp> modules;
  for (Operation &op : module.getBody()->getOperations()) {
    if (auto hwModule = dyn_cast<hw::HWModuleOp>(op)) {
      modules.push_back(hwModule);
      continue;
    }
    if (isMetadataOperation(op))
      continue;
    op.emitOpError("unsupported top-level operation for --emit-cpp");
    return failure();
  }
  if (modules.size() != 1) {
    module.emitError("--emit-cpp requires exactly one hw.module; found ")
        << modules.size();
    return failure();
  }

  std::string generatedCode;
  raw_string_ostream generatedOS(generatedCode);
  if (!isCppIdentifier(modules.front().getName()))
    return modules.front().emitError("top module name is not a supported C++ identifier: '") << modules.front().getName() << "'";
  if (failed(emitFunction(modules.front(), generatedOS)))
    return failure();
  os << generatedOS.str();
  return success();
}

LogicalResult ExportCpp::exportCppColumns(ModuleOp module, raw_ostream &os,
                                          ArrayRef<unsigned> fieldWidths) {
  if (failed(exportCpp(module, llvm::nulls())))
    return failure();
  unsigned total = 0;
  for (unsigned width : fieldWidths) {
    if (width == 0)
      return module.emitError("invalid C++ column width");
    total += width;
  }
  auto hwModule = *module.getOps<hw::HWModuleOp>().begin();
  auto &body = hwModule.getBody().front();
  if (fieldWidths.empty() || !body.getNumArguments() ||
      total != cast<IntegerType>(body.getArgument(0).getType()).getWidth())
    return module.emitError("column emission requires a complete Entry layout");
  auto entry = getCppEntry(module);
  if (failed(entry)) return failure();
  if (entry->width != total)
    return module.emitError("column emission requires a complete Entry layout");
  return emitFunction(hwModule, os, &*entry);
}

LogicalResult ExportCpp::exportCppLayout(ModuleOp module, llvm::raw_ostream &os) {
  auto analysis = analyzeStorage(module);
  if (failed(analysis)) return failure();
  return emitStorage(analysis->entry, analysis->name,
                     planStorageLayout(*analysis), os);
}
