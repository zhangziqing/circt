// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "StorageDescriptor.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include <set>
#include <tuple>
#include <limits>
#include "Emitter.h"
#include "StorageAnalysis.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Target/ExportCpp.h"
#include "llvm/ADT/StringExtras.h"

using namespace circt;
using namespace llvm;
using namespace mlir;

void ExportCpp::emitBitsRuntime(llvm::raw_ostream &os) {
  static constexpr const char runtime[] =
#include "Runtime.inc"
      ;
  os << runtime << "\n";
}

namespace {
bool isMetadataOperation(Operation &op) {
  // FIRRTL lowering retains this documentation-only object-model declaration.
  return op.getName().getStringRef() == "om.class";
}

bool isCXXKeyword(StringRef name) {
  static const char *keywords[] = {"alignas",
                                   "alignof",
                                   "and",
                                   "and_eq",
                                   "asm",
                                   "auto",
                                   "bitand",
                                   "bitor",
                                   "bool",
                                   "break",
                                   "case",
                                   "catch",
                                   "char",
                                   "char16_t",
                                   "char32_t",
                                   "class",
                                   "compl",
                                   "concept",
                                   "const",
                                   "consteval",
                                   "constexpr",
                                   "constinit",
                                   "const_cast",
                                   "continue",
                                   "co_await",
                                   "co_return",
                                   "co_yield",
                                   "decltype",
                                   "default",
                                   "delete",
                                   "do",
                                   "double",
                                   "dynamic_cast",
                                   "else",
                                   "enum",
                                   "explicit",
                                   "export",
                                   "extern",
                                   "false",
                                   "float",
                                   "for",
                                   "friend",
                                   "goto",
                                   "if",
                                   "import",
                                   "inline",
                                   "int",
                                   "long",
                                   "module",
                                   "mutable",
                                   "namespace",
                                   "new",
                                   "noexcept",
                                   "not",
                                   "not_eq",
                                   "nullptr",
                                   "operator",
                                   "or",
                                   "or_eq",
                                   "private",
                                   "protected",
                                   "public",
                                   "register",
                                   "reinterpret_cast",
                                   "requires",
                                   "return",
                                   "short",
                                   "signed",
                                   "sizeof",
                                   "static",
                                   "static_assert",
                                   "static_cast",
                                   "struct",
                                   "switch",
                                   "synchronized",
                                   "template",
                                   "this",
                                   "thread_local",
                                   "throw",
                                   "true",
                                   "try",
                                   "typedef",
                                   "typeid",
                                   "typename",
                                   "union",
                                   "unsigned",
                                   "using",
                                   "virtual",
                                   "void",
                                   "volatile",
                                   "wchar_t",
                                   "while",
                                   "xor",
                                   "xor_eq"};
  for (const char *keyword : keywords)
    if (name == keyword)
      return true;
  return false;
}

bool isCppIdentifier(StringRef name) {
  if (name.empty() || name.front() == '_' || name.contains("__"))
    return false;
  auto isStart = [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  };
  auto isContinue = [&](char c) {
    return isStart(c) || isDigit(c) || c == '_';
  };
  return isStart(name.front()) && llvm::all_of(name.drop_front(), isContinue) &&
         !isCXXKeyword(name) && name != "std" && name != "main";
}

} // namespace

LogicalResult ExportCpp::emitFunction(ModuleOp module, raw_ostream &os,
                                      const EntrySchema *entry) {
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

  auto function = modules.front();
  if (!isCppIdentifier(function.getName()))
    return function.emitError(
               "top module name is not a supported C++ identifier: '")
           << function.getName() << "'";
  if (entry) {
    auto &body = function.getBody().front();
    if (entry->fields.empty() || !body.getNumArguments() ||
        entry->width !=
            cast<IntegerType>(body.getArgument(0).getType()).getWidth())
      return module.emitError(
          "column emission requires a complete Entry layout");
  }
  return emitFunction(function, os, entry);
}

LogicalResult ExportCpp::exportCpp(ModuleOp module, raw_ostream &os) {
  auto entry = getCppEntry(module);
  if (failed(entry))
    return failure();
  std::string generatedCode;
  raw_string_ostream generatedOS(generatedCode);
  if (failed(emitFunction(module, generatedOS)))
    return failure();
  if (!entry->fields.empty() &&
      failed(emitFunction(module, generatedOS, &*entry)))
    return failure();
  os << generatedOS.str();
  return success();
}

LogicalResult ExportCpp::exportCppLayout(ModuleOp module,
                                         llvm::raw_ostream &os) {
  auto analysis = analyzeStorage(module);
  if (failed(analysis))
    return failure();
  return emitStorage(analysis->entry, analysis->name,
                     planStorageLayout(*analysis), os);
}

using namespace llvm;
using namespace circt::ExportCpp;

namespace {
std::string storageType(firrtl::FIRRTLBaseType type) {
  if (auto bundle = dyn_cast<firrtl::BundleType>(type)) {
    std::string text = "{ ";
    for (auto field : llvm::enumerate(bundle.getElements()))
      text += (field.index() ? ", " : "") + field.value().name.getValue().str() + " : " + storageType(field.value().type);
    return text + " }";
  }
  if (auto vector = dyn_cast<firrtl::FVectorType>(type))
    return storageType(vector.getElementType()) + "[" + std::to_string(vector.getNumElements()) + "]";
  return std::string(isa<firrtl::SIntType>(type) ? "SInt<" : "UInt<") + std::to_string(type.getBitWidthOrSentinel()) + ">";
}
}
std::string circt::ExportCpp::storageLayoutContext(const StorageDescriptor &s) {
  std::string result;
  raw_string_ostream os(result);
  os << "FIRRTL version 3.3.0\ncircuit Storage_" << s.id << " :\n"
     << "  module Storage_" << s.id
     << " :\n    input argument_0 : " << storageType(s.entry.type) << "\n";
  auto write = [&](StringRef label, const EntryField &field, StringRef value,
                   bool port) {
    os << "\n  module StorageWrite_" << s.id << "_" << label
       << " :\n    input argument_0 : " << storageType(s.entry.type)
       << "\n    input guard : UInt<1>\n";
    if (port)
      os << "    input value : " << storageType(field.type) << "\n";
    os << "    output result : " << storageType(s.entry.type)
       << "\n    connect result, argument_0\n    when guard :\n"
       << "      connect result" << field.path << ", " << value << "\n";
  };
  std::set<uint64_t> predicates;
  for (auto &op : s.operations) {
    if (op.kind == "ReadOp")
      os << "\n  module StorageRead_" << s.id << "_" << op.id
         << " :\n    input argument_0 : " << storageType(s.entry.type)
         << "\n    output result : " << storageType(s.entry.type)
         << "\n    connect result, argument_0\n";
    if (op.kind == "WriteOp" || op.kind == "WriteFieldOp" ||
        op.kind == "CamWriteOp")
      write(std::to_string(op.id), storageMember(s.entry, op.path), "value",
            true);
    if (op.kind == "CamWriteOp" || op.kind == "CamQueryOp")
      predicates.insert(op.function);
  }
  unsigned reset = 0;
  for (auto &r : s.resets) {
    auto bits = "UInt<" + std::to_string(r.field.width) + ">(" + r.value + ")";
    if (isa<firrtl::SIntType>(r.field.type))
      bits = "asSInt(" + bits + ")";
    write("reset_" + std::to_string(reset++), r.field, bits, false);
  }
  for (auto &f : s.functions) {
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
                                         StorageCompiler compile, StorageImporter import) {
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
    auto layoutIR = import(context);
    if (!layoutIR) return createStringError(inconvertibleErrorCode(), "invalid Storage layout context");
    auto layout = compile(*layoutIR, StorageCompileKind::Layout);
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
    auto source = compile(*f.ir, predicate ? StorageCompileKind::Predicate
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
                                   StorageCompiler compile, MLIRContext &context, StorageImporter import) {
  auto value = json::parse(input);
  if (!value) {
    errs() << toString(value.takeError()) << "\n";
    return mlir::failure();
  }
  auto models = parseStorageDescriptors(*value, context, import);
  if (!models) {
    errs() << toString(models.takeError()) << "\n";
    return mlir::failure();
  }
  auto files = compileStoragePrograms(*models, compile, import);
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

StorageResultPacking::StorageResultPacking(ArrayRef<unsigned> widths) {
  unsigned next = 0;
  for (unsigned width : widths) {
    if (next % 64 && next % 64 + width > 64)
      next += 64 - next % 64;
    fields.push_back({width, next});
    next += width;
  }
  words = (next + 63) / 64;
}
std::string circt::ExportCpp::storageSymbol(StringRef kind, uint64_t storage) {
  return ("intention_storage_" + kind + "_" + Twine(storage)).str();
}

std::vector<StoragePort> circt::ExportCpp::storageExpandedPorts(ArrayRef<StoragePort> ports) {
  std::vector<StoragePort> result;
  for (auto &port : ports) {
    if (port.width <= 64) {
      result.push_back(port);
      continue;
    }
    for (unsigned i = 0; i < (port.width + 63) / 64; ++i)
      result.push_back({port.name + "_word_" + std::to_string(i),
                        std::min(64u, port.width - i * 64)});
  }
  return result;
}

namespace circt::ExportCpp {
bool fromJSON(const json::Value &value, StoragePort &port, json::Path path) {
  json::ObjectMapper map(value, path);
  int64_t width = 0;
  if (!map || !map.map("name", port.name) || !map.map("width", width))
    return false;
  if (width <= 0 || width > std::numeric_limits<int>::max() ||
      port.name.empty() ||
      (!isAlpha(port.name.front()) && port.name.front() != '_') ||
      !llvm::all_of(port.name, [](char c) { return isAlnum(c) || c == '_'; })) {
    path.report("invalid Storage port name or width");
    return false;
  }
  port.width = width;
  return true;
}
} // namespace circt::ExportCpp
// Pin binding order is frontend metadata; positional DPI order is
// backend-owned.
std::vector<StoragePort> circt::ExportCpp::orderCyclePorts(std::vector<StoragePort> ports) {
  const auto number = [](StringRef text) {
    uint64_t value = 0;
    return text.getAsInteger(10, value) ? std::numeric_limits<uint64_t>::max()
                                        : value;
  };
  const auto key = [&](const StoragePort &port) {
    using Key = std::tuple<unsigned, uint64_t, unsigned, uint64_t, std::string>;
    StringRef name(port.name);
    if (name == "reset")
      return Key{0, 0, 0, 0, {}};
    bool function = name.consume_front("function_");
    unsigned kind = 0;
    if (name.consume_front("guard_"))
      kind = 0;
    else if (name.consume_front(function ? "parameter_" : "index_"))
      kind = 1;
    else if (name.consume_front("value_"))
      kind = 2;
    else
      return Key{3, 0, 0, 0, port.name};
    auto pieces = name.split('_');
    return Key{function ? 2 : 1, number(pieces.first), kind,
               pieces.second.empty() ? 0 : number(pieces.second), port.name};
  };
  llvm::sort(ports, [&](auto &a, auto &b) { return key(a) < key(b); });
  return ports;
}

std::vector<StoragePort>
circt::ExportCpp::storageCyclePorts(const StorageDescriptor &storage) {
  std::vector<StoragePort> ports{{"reset", 1}};
  unsigned index = 0;
  for (auto &op : storage.operations)
    if (op.kind == "WriteOp" || op.kind == "WriteFieldOp") {
      auto suffix = std::to_string(index++);
      ports.push_back({"guard_" + suffix, 1});
      ports.push_back({"index_" + suffix, storage.values.at(op.index).width});
      ports.push_back({"value_" + suffix, storage.values.at(op.value).width});
    }
  for (auto &op : storage.operations) {
    auto suffix = std::to_string(op.id);
    if (op.kind == "UpdateOp" || op.kind == "CamWriteOp")
      ports.push_back({"function_guard_" + suffix, 1});
    if (op.kind == "CamWriteOp" || op.kind == "UpdateOp") {
      for (unsigned i = 0; i < op.parameters.size(); ++i)
        ports.push_back(
            {"function_parameter_" + suffix + "_" + std::to_string(i),
             storage.values.at(op.parameters[i]).width});
      if (op.kind == "CamWriteOp")
        ports.push_back(
            {"function_value_" + suffix, storage.values.at(op.value).width});
    }
  }
  return orderCyclePorts(std::move(ports));
}

namespace {
bool parseStorageBridge(const json::Value &value, StorageBridge &bridge, json::Path path) {
  json::ObjectMapper map(value, path);
  const auto id = [&](StringRef key, int64_t &out, bool optional = false) {
    auto *object = value.getAsObject();
    auto *field = object ? object->get(key) : nullptr;
    if (!field && optional)
      return true;
    if (field) {
      if (auto text = field->getAsString()) {
        if (!text->getAsInteger(10, out))
          return true;
      } else if (auto number = field->getAsInteger()) {
        out = *number;
        return true;
      }
    }
    path.field(key).report("expected Storage integer identity");
    return false;
  };
  return map && map.map("kind", bridge.kind) && id("storage", bridge.storage) &&
         id("op", bridge.op, true) && id("function", bridge.function, true) &&
         map.mapOptional("width", bridge.width) &&
         map.mapOptional("count", bridge.count) &&
         map.mapOptional("overflow", bridge.overflow) &&
         map.mapOptional("parameters", bridge.parameters) &&
         map.mapOptional("results", bridge.results) &&
         map.mapOptional("ports", bridge.ports) &&
         map.mapOptional("guards", bridge.guards);
}
}
Expected<json::Object>
circt::ExportCpp::storageBridge(const json::Value &request) {
  StorageBridge bridge;
  json::Path::Root path;
  if (!parseStorageBridge(request, bridge, path))
    return path.getError();
  auto positive = [](int64_t width) {
    return width > 0 && width <= std::numeric_limits<int>::max();
  };
  if (bridge.storage < 0 || bridge.op < 0 || bridge.function < 0)
    return createStringError(inconvertibleErrorCode(),
                             "invalid Storage bridge identity");
  if (!llvm::all_of(bridge.parameters, positive) ||
      !llvm::all_of(bridge.results, positive))
    return createStringError(inconvertibleErrorCode(),
                             "invalid Storage bridge width");
  uint64_t total = 0;
  for (auto width : bridge.results)
    total += uint64_t(width) + 63;
  if (total > unsigned(std::numeric_limits<int>::max()))
    return createStringError(inconvertibleErrorCode(),
                             "Storage result packing overflow");
  std::set<std::string> portNames;
  for (auto &port : bridge.ports)
    if (!portNames.insert(port.name).second)
      return createStringError(inconvertibleErrorCode(),
                               "duplicate Storage bridge port");
  for (auto &guard : bridge.guards)
    if (!llvm::any_of(bridge.ports,
                      [&](auto &p) { return p.name == guard && p.width == 1; }))
      return createStringError(inconvertibleErrorCode(),
                               "invalid Storage cycle guard");
  if (bridge.kind == "cycle")
    bridge.ports = orderCyclePorts(std::move(bridge.ports));
  std::string name, source;
  if (bridge.kind == "read" || bridge.kind == "batch") {
    if (!positive(bridge.width) ||
        (bridge.kind == "batch" && !positive(bridge.count)))
      return createStringError(inconvertibleErrorCode(),
                               "invalid Storage read bridge");
    name = bridge.kind == "read"
               ? "StorageReadBridge_" + std::to_string(bridge.storage) + "_" +
                     std::to_string(bridge.op)
               : "StorageReadBatchBridge_" + std::to_string(bridge.storage);
    source = emitStorageBridge(bridge, name);
  } else if (bridge.kind == "query" && !bridge.results.empty()) {
    name = "StorageFunctionQuery_" + std::to_string(bridge.storage) + "_" +
           std::to_string(bridge.op) + "_fn_" + std::to_string(bridge.function);
    source = emitStorageBridge(bridge, name);
  } else if (bridge.kind == "cycle" && !bridge.ports.empty() &&
             bridge.ports.front().name == "reset" &&
             bridge.ports.front().width == 1) {
    name = "StorageCycleBridge_" + std::to_string(bridge.storage);
    source = emitStorageBridge(bridge, name);
  } else
    return createStringError(inconvertibleErrorCode(),
                             "invalid Storage bridge kind or ports");
  StorageResultPacking packing(
      std::vector<unsigned>(bridge.results.begin(), bridge.results.end()));
  json::Array fields;
  for (auto &field : packing.fields)
    fields.push_back(
        json::Object{{"width", field.width}, {"offset", field.offset}});
  return json::Object{{"name", name},
                      {"source", source},
                      {"words", packing.words},
                      {"fields", std::move(fields)}};
}
mlir::LogicalResult circt::ExportCpp::exportCppStorageABI(StringRef input,
                                                          raw_ostream &os) {
  auto json = json::parse(input);
  if (!json) {
    errs() << toString(json.takeError()) << "\n";
    return mlir::failure();
  }
  auto bridge = storageBridge(*json);
  if (!bridge) {
    errs() << toString(bridge.takeError()) << "\n";
    return mlir::failure();
  }
  os << formatv("{0:2}", json::Value(std::move(*bridge)));
  return mlir::success();
}
