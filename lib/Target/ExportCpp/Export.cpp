// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Emitter.h"
#include "StorageAnalysis.h"
#include "StorageProgram.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Target/ExportCpp.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/FormatVariadic.h"
#include <limits>
#include <set>
#include <tuple>

using namespace circt;
using namespace circt::ExportCpp;
using namespace llvm;
using namespace mlir;

static Expected<json::Object> storageBridge(const json::Value &request);
static Expected<std::vector<StorageBridge>>
prepareStorageInterfaces(const StorageDescriptor &storage);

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

static Expected<json::Object>
compileStoragePrograms(ArrayRef<StorageDescriptor> models,
                       StorageCompiler compile) {
  json::Object files;
  std::map<uint64_t, const StorageFunction *> functions;
  std::set<uint64_t> predicates;
  std::vector<std::vector<StorageBridge>> interfaces;
  for (auto &s : models) {
    auto prepared = prepareStorageInterfaces(s);
    if (!prepared)
      return prepared.takeError();
    for (auto &bridge : *prepared)
      files[bridge.name + ".sv"] = emitStorageBridge(bridge, bridge.name);
    interfaces.push_back(std::move(*prepared));
    for (auto &op : s.operations)
      if (op.kind == "CamWriteOp" || op.kind == "CamQueryOp")
        predicates.insert(op.function);
    for (auto &f : s.functions)
      functions.emplace(f.id, &f);
    auto analysis = analyzeStorage(s);
    if (failed(analysis))
      return createStringError(inconvertibleErrorCode(),
                               "Storage analysis failed");
    std::string layout;
    raw_string_ostream layoutOS(layout);
    if (failed(emitStorage(analysis->entry, analysis->name,
                           planStorageLayout(*analysis), layoutOS)))
      return createStringError(inconvertibleErrorCode(),
                               "Storage layout emission failed");
    files["storage_layout_" + std::to_string(s.id) + ".hpp"] =
        std::move(layout);
  }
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
  }
  if (!functions.empty())
    files["storage_functions.hpp"] =
        storageFunctionBindings(functions, predicates);
  files["storage_dpi.cpp"] = storageExecutionCpp(models, interfaces);
  std::string runtime;
  raw_string_ostream runtimeStream(runtime);
  emitStorageRuntime(runtimeStream);
  files["storage.hpp"] = std::move(runtime);
  return std::move(files);
}

mlir::LogicalResult circt::ExportCpp::exportCppStorage(StringRef input,
                                                       raw_ostream &os,
                                                       StorageCompiler compile,
                                                       MLIRContext &context,
                                                       StorageImporter import) {
  auto value = json::parse(input);
  if (!value)
    return emitError(UnknownLoc::get(&context), toString(value.takeError()));
  if (auto *object = value->getAsObject())
    if (auto *request = object->get("bridge")) {
      auto bridge = storageBridge(*request);
      if (!bridge)
        return emitError(UnknownLoc::get(&context),
                         toString(bridge.takeError()));
      os << formatv("{0:2}", json::Value(std::move(*bridge)));
      return mlir::success();
    }
  auto models = parseStorageDescriptors(*value, context, import);
  if (!models)
    return emitError(UnknownLoc::get(&context), toString(models.takeError()));
  auto files = compileStoragePrograms(*models, compile);
  if (!files)
    return emitError(UnknownLoc::get(&context), toString(files.takeError()));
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
static std::string storageSymbol(StringRef kind, uint64_t storage) {
  return ("intention_storage_" + kind + "_" + Twine(storage)).str();
}

static std::vector<StoragePort>
storageExpandedPorts(ArrayRef<StoragePort> ports) {
  std::vector<StoragePort> result;
  for (auto &port : ports) {
    if (port.width <= 64) {
      result.push_back(port);
      result.back().source = port.name;
      result.back().bits = port.width;
      continue;
    }
    for (unsigned i = 0; i < (port.width + 63) / 64; ++i)
      result.push_back({port.name + "_word_" + std::to_string(i),
                        std::min(64u, port.width - i * 64), false, port.name,
                        i * 64, std::min(64u, port.width - i * 64)});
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
static std::vector<StoragePort>
orderCyclePorts(std::vector<StoragePort> ports) {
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

static std::vector<StoragePort>
storageCyclePorts(const StorageDescriptor &storage) {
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

static bool parseStorageBridge(const json::Value &value, StorageBridge &bridge,
                               json::Path path) {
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
static Error validateStorageBridgeRequest(StorageBridge &bridge) {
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
  llvm::StringSet<> portNames;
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
  if (bridge.kind == "read" || bridge.kind == "batch") {
    if (!positive(bridge.width) ||
        (bridge.kind == "batch" && !positive(bridge.count)))
      return createStringError(inconvertibleErrorCode(),
                               "invalid Storage read bridge");
  } else if (bridge.kind == "query" && !bridge.results.empty()) {
    return Error::success();
  } else if (bridge.kind != "cycle" || bridge.ports.empty() ||
             bridge.ports.front().name != "reset" ||
             bridge.ports.front().width != 1)
    return createStringError(inconvertibleErrorCode(),
                             "invalid Storage bridge kind or ports");
  return Error::success();
}

static Expected<StorageBridge> prepareStorageBridge(StorageBridge bridge) {
  uint64_t total = 0;
  for (auto width : bridge.results)
    total += uint64_t(width) + 63;
  if (total > unsigned(std::numeric_limits<int>::max()))
    return createStringError(inconvertibleErrorCode(),
                             "Storage result packing overflow");
  std::string name;
  if (bridge.kind == "read" || bridge.kind == "batch") {
    name = bridge.kind == "read"
               ? "StorageReadBridge_" + std::to_string(bridge.storage) + "_" +
                     std::to_string(bridge.op)
               : "StorageReadBatchBridge_" + std::to_string(bridge.storage);
  } else if (bridge.kind == "query") {
    name = "StorageFunctionQuery_" + std::to_string(bridge.storage) + "_" +
           std::to_string(bridge.op) + "_fn_" + std::to_string(bridge.function);
  } else {
    name = "StorageCycleBridge_" + std::to_string(bridge.storage);
  }
  bridge.name = name;
  bridge.packing = StorageResultPacking(
      std::vector<unsigned>(bridge.results.begin(), bridge.results.end()));
  auto add = [&](std::string name, unsigned width, bool output = false) {
    bridge.arguments.push_back(
        {std::move(name), width == 1 ? 1u : 64u, output});
  };
  auto inputs = [&](ArrayRef<StoragePort> ports) {
    for (auto &port : storageExpandedPorts(ports)) {
      add(port.name, port.width);
      bridge.arguments.back().source = port.source;
      bridge.arguments.back().offset = port.offset;
      bridge.arguments.back().bits = port.bits;
    }
  };
  if (bridge.kind == "read") {
    bridge.symbol = storageSymbol("read", bridge.storage);
    add("index", 64);
    add("epoch", 1);
    if (bridge.width > 64)
      for (unsigned i = 0; i < (bridge.width + 63) / 64; ++i)
        add("word_" + std::to_string(i), 64, true);
  } else {
    add("epoch", 1);
    if (bridge.kind == "batch") {
      bridge.symbol = storageSymbol("read_batch", bridge.storage);
      for (unsigned i = 0; i < bridge.count; ++i) {
        add("index_" + std::to_string(i), 64);
        for (unsigned j = 0; j < (bridge.width + 63) / 64; ++j)
          add("value_" + std::to_string(i) + "_word_" + std::to_string(j), 64,
              true);
      }
    } else if (bridge.kind == "query") {
      bridge.symbol = storageSymbol("query", bridge.storage) + "_" +
                      std::to_string(bridge.op);
      bridge.ports.clear();
      for (unsigned i = 0; i < bridge.parameters.size(); ++i)
        bridge.ports.push_back(
            {"parameter_" + std::to_string(i), unsigned(bridge.parameters[i])});
      inputs(bridge.ports);
      for (unsigned i = 0; i < bridge.packing.words; ++i)
        add("word_" + std::to_string(i), 64, true);
      add("overflow", 1, true);
    } else {
      bridge.symbol = storageSymbol("cycle", bridge.storage);
      inputs(bridge.ports);
    }
  }
  return bridge;
}
static Expected<json::Object> storageBridge(const json::Value &request) {
  StorageBridge bridge;
  json::Path::Root path;
  if (!parseStorageBridge(request, bridge, path))
    return path.getError();
  if (auto error = validateStorageBridgeRequest(bridge))
    return std::move(error);
  auto prepared = prepareStorageBridge(std::move(bridge));
  if (!prepared)
    return prepared.takeError();
  auto &packing = prepared->packing;
  json::Array fields;
  for (auto &field : packing.fields)
    fields.push_back(
        json::Object{{"width", field.width}, {"offset", field.offset}});
  return json::Object{{"name", prepared->name},
                      {"source", emitStorageBridge(*prepared, prepared->name)},
                      {"words", packing.words},
                      {"fields", std::move(fields)}};
}
mlir::LogicalResult
circt::ExportCpp::exportCppStorageABI(StringRef input, raw_ostream &os,
                                      MLIRContext &context) {
  auto json = json::parse(input);
  if (!json)
    return emitError(UnknownLoc::get(&context), toString(json.takeError()));
  auto bridge = storageBridge(*json);
  if (!bridge)
    return emitError(UnknownLoc::get(&context), toString(bridge.takeError()));
  os << formatv("{0:2}", json::Value(std::move(*bridge)));
  return mlir::success();
}

static Expected<std::vector<StorageBridge>>
prepareStorageInterfaces(const StorageDescriptor &storage) {
  std::vector<StorageBridge> requests;
  unsigned reads = 0;
  for (auto &op : storage.operations) {
    StorageBridge bridge;
    bridge.storage = storage.id;
    bridge.op = op.id;
    if (op.kind == "ReadOp") {
      if (reads == unsigned(std::numeric_limits<int>::max()))
        return createStringError(inconvertibleErrorCode(),
                                 "Storage read batch count overflow");
      ++reads;
      bridge.kind = "read";
      bridge.width = storage.entry.width;
    } else if (op.kind == "ForeachOp" || op.kind == "CamQueryOp") {
      bridge.kind = "query";
      bridge.function = op.function;
      bridge.overflow = op.query == "ReadMatches";
      for (auto id : op.parameters)
        bridge.parameters.push_back(storage.values.at(id).width);
      for (auto id : op.results)
        bridge.results.push_back(storage.values.at(id).width);
    } else
      continue;
    requests.push_back(std::move(bridge));
  }
  if (reads) {
    StorageBridge bridge;
    bridge.storage = storage.id;
    bridge.kind = "batch";
    bridge.count = reads;
    bridge.width = storage.entry.width;
    requests.push_back(std::move(bridge));
  }
  StorageBridge cycle;
  cycle.storage = storage.id;
  cycle.kind = "cycle";
  cycle.ports = storageCyclePorts(storage);
  if (storage.initialized)
    cycle.guards.push_back("reset");
  unsigned write = 0;
  for (auto &op : storage.operations)
    if (op.kind == "WriteOp" || op.kind == "WriteFieldOp")
      cycle.guards.push_back("guard_" + std::to_string(write++));
  for (auto &op : storage.operations)
    if (op.kind == "UpdateOp" || op.kind == "CamWriteOp")
      cycle.guards.push_back("function_guard_" + std::to_string(op.id));
  requests.push_back(std::move(cycle));
  for (auto &bridge : requests) {
    auto prepared = prepareStorageBridge(std::move(bridge));
    if (!prepared)
      return prepared.takeError();
    bridge = std::move(*prepared);
  }
  return requests;
}
