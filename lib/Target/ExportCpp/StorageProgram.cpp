// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "StorageProgram.h"
#include "Emitter.h"
#include "StorageABI.h"
#include "circt/Target/ExportCpp.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include <set>

using namespace llvm;
using namespace circt::ExportCpp;

std::string circt::ExportCpp::storageLayoutContext(const StorageDescriptor &s) {
  std::string result;
  raw_string_ostream os(result);
  os << "FIRRTL version 3.3.0\ncircuit Storage_" << s.id << " :\n"
     << "  module Storage_" << s.id
     << " :\n    input argument_0 : " << s.entry.type << "\n";
  auto write = [&](StringRef label, const StorageMember &field, StringRef value,
                   bool port) {
    os << "\n  module StorageWrite_" << s.id << "_" << label
       << " :\n    input argument_0 : " << s.entry.type
       << "\n    input guard : UInt<1>\n";
    if (port)
      os << "    input value : " << field.type << "\n";
    os << "    output result : " << s.entry.type
       << "\n    connect result, argument_0\n    when guard :\n"
       << "      connect result" << field.path << ", " << value << "\n";
  };
  std::set<uint64_t> predicates;
  for (auto &op : s.operations) {
    if (op.kind == "ReadOp" || op.kind == "ReadFieldOp")
      os << "\n  module StorageRead_" << s.id << "_" << op.id
         << " :\n    input argument_0 : " << s.entry.type
         << "\n    output result : " << storageMember(s.entry, op.path).type
         << "\n    connect result, argument_0" << op.path << "\n";
    if (op.kind == "WriteOp" || op.kind == "WriteFieldOp" ||
        op.kind == "CamWriteOp" || op.kind == "UpdateFieldOp")
      write(std::to_string(op.id), storageMember(s.entry, op.path), "value",
            true);
    if (op.kind == "UpdateFieldOp" && !op.readPath.empty()) {
      auto &read = storageMember(s.entry, op.readPath);
      os << "\n  module StorageRead_" << s.id << "_update_" << op.id
         << " :\n    input argument_0 : " << s.entry.type
         << "\n    output result : " << read.type
         << "\n    connect result, argument_0" << read.path << "\n";
    }
    if (op.kind == "CamWriteOp" || op.kind == "CamQueryOp")
      predicates.insert(op.function);
  }
  unsigned reset = 0;
  for (auto &r : s.resets) {
    auto bits = "UInt<" + std::to_string(r.field.width) + ">(" + r.value + ")";
    if (StringRef(r.field.type).starts_with("SInt"))
      bits = "asSInt(" + bits + ")";
    write("reset_" + std::to_string(reset++), r.field, bits, false);
  }
  for (auto &f : s.functions) {
    // A field-domain callback is compiled independently. Its declared read and
    // write ranges above provide conservative sites for the shared layout.
    if (f.inputs.empty() || f.inputs.front().type != s.entry.type)
      continue;
    SmallVector<StringRef> lines;
    StringRef(f.body).split(lines, '\n');
    bool module = false;
    for (auto line : lines) {
      module |= line.trim().starts_with("module ");
      if (!module)
        continue;
      if (predicates.count(f.id)) {
        auto old = "module " + f.module + " :";
        auto position = line.find(old);
        if (position != StringRef::npos) {
          os << line.take_front(position) << "module StoragePredicate_" << f.id
             << " :" << line.drop_front(position + old.size()) << "\n";
          continue;
        }
      }
      os << line << "\n";
    }
  }
  return result;
}

Expected<json::Object>
circt::ExportCpp::compileStoragePrograms(ArrayRef<StorageDescriptor> models,
                                         StorageCompiler compile) {
  json::Object files;
  std::map<uint64_t, const StorageFunction *> functions;
  std::set<uint64_t> predicates;
  for (auto &s : models) {
    for (auto &op : s.operations)
      if (op.kind == "CamWriteOp" || op.kind == "CamQueryOp")
        predicates.insert(op.function);
    for (auto &f : s.functions) {
      auto inserted = functions.emplace(f.id, &f);
      if (!inserted.second && (inserted.first->second->module != f.module ||
                               inserted.first->second->body != f.body))
        return createStringError(inconvertibleErrorCode(),
                                 "conflicting global Storage function");
    }
    auto context = storageLayoutContext(s);
    auto layout = compile(context, StorageCompileKind::Layout);
    if (!layout)
      return layout.takeError();
    files["storage-layout-" + std::to_string(s.id) + ".fir"] =
        std::move(context);
    files["storage_layout_" + std::to_string(s.id) + ".hpp"] =
        std::move(*layout);
  }
  std::string header =
      "// Generated Storage callables. Do not edit.\n#pragma once\n";
  for (auto &item : functions) {
    auto &f = *item.second;
    auto predicate = predicates.count(f.id);
    auto source = compile(f.body, predicate ? StorageCompileKind::Predicate
                                            : StorageCompileKind::Function);
    if (!source)
      return source.takeError();
    auto path = "storage_functions/function_" + std::to_string(f.id) + ".hpp";
    files[path] = std::move(*source);
    files["function-" + std::to_string(f.id) + ".chirrtl.fir"] = f.body;
    header += "#include \"" + path + "\"\n";
    header += "using intention_function_" + std::to_string(f.id) +
              "_columns = " + (predicate ? "predicate_" : "columns_") +
              f.module + ";\n";
  }
  if (!functions.empty())
    files["storage_functions.hpp"] = std::move(header);
  files["storage_dpi.cpp"] = storageExecutionCpp(models);
  std::string runtime;
  raw_string_ostream runtimeStream(runtime);
  emitBitsRuntime(runtimeStream);
  static constexpr const char storageRuntime[] =
#include "StorageRuntime.inc"
      ;
  runtimeStream << storageRuntime;
  files["storage.hpp"] = std::move(runtime);
  return std::move(files);
}

mlir::LogicalResult
circt::ExportCpp::exportCppStorage(StringRef input, raw_ostream &os,
                                   StorageCompiler compile) {
  auto value = json::parse(input);
  if (!value) {
    errs() << toString(value.takeError()) << "\n";
    return mlir::failure();
  }
  auto models = parseStorageDescriptors(*value);
  if (!models) {
    errs() << toString(models.takeError()) << "\n";
    return mlir::failure();
  }
  auto files = compileStoragePrograms(*models, compile);
  if (!files) {
    errs() << toString(files.takeError()) << "\n";
    return mlir::failure();
  }
  auto addDescriptor = [&](const json::Value &descriptor) {
    const auto id =
        descriptor.getAsObject()->getObject("id")->getInteger("value");
    (*files)["storage-" + std::to_string(*id) + ".json"] =
        formatv("{0:2}", descriptor).str();
  };
  if (auto *array = value->getAsArray())
    for (auto &descriptor : *array)
      addDescriptor(descriptor);
  else
    addDescriptor(*value);
  os << formatv("{0:2}",
                json::Value(json::Object{{"files", std::move(*files)}}));
  return mlir::success();
}
