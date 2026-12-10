// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Emitter.h"
#include "IntentionAnalysis.h"
#include "IntentionIR.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Target/ExportCpp.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/ToolOutputFile.h"
#include <limits>
#include <set>
#include <tuple>

using namespace circt;
using namespace circt::ExportCpp;
using namespace llvm;
using namespace mlir;

static Expected<IntentionBridge> readIntentionBridge(Operation &request);
static Expected<std::vector<IntentionBridge>>
prepareIntentionInterfaces(const IntentionIR &storage);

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
                                      const EntryLayout *entry) {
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
  auto analysis = analyzeIntention(module);
  if (failed(analysis))
    return failure();
  return emitIntention(analysis->entry, analysis->name,
                       planPhysicalLayout(*analysis), os);
}

static Expected<std::map<std::string, std::string>>
compileIntentionIR(ArrayRef<IntentionIR> models, IntentionCompiler compile) {
  std::map<std::string, std::string> files;
  std::map<uint64_t, const IntentionFunction *> functions;
  std::set<uint64_t> predicates;
  std::vector<std::vector<IntentionBridge>> interfaces;
  for (auto &s : models) {
    auto prepared = prepareIntentionInterfaces(s);
    if (!prepared)
      return prepared.takeError();
    for (auto &bridge : *prepared)
      files[bridge.name + ".sv"] = emitIntentionBridge(bridge, bridge.name);
    interfaces.push_back(std::move(*prepared));
    for (auto &op : s.operations)
      if (isa<intention::CamWriteOp, intention::CamQueryOp>(op.operation))
        predicates.insert(op.getFunction().getId());
    for (auto &f : s.functions)
      functions.emplace(f.id, &f);
    auto analysis = analyzeIntention(s);
    if (failed(analysis))
      return createStringError(inconvertibleErrorCode(),
                               "Storage analysis failed");
    std::string layout;
    raw_string_ostream layoutOS(layout);
    if (failed(emitIntention(analysis->entry, analysis->name,
                             planPhysicalLayout(*analysis), layoutOS)))
      return createStringError(inconvertibleErrorCode(),
                               "Storage layout emission failed");
    files["storage_layout_" + std::to_string(s.id) + ".hpp"] =
        std::move(layout);
  }
  for (auto &item : functions) {
    auto &f = *item.second;
    auto predicate = predicates.count(f.id);
    auto source = compile(*f.ir, predicate ? IntentionCompileKind::Predicate
                                           : IntentionCompileKind::Function);
    if (!source)
      return source.takeError();
    auto path = "storage_functions/function_" + std::to_string(f.id) + ".hpp";
    files[path] = std::move(*source);
  }
  if (!functions.empty())
    files["storage_functions.hpp"] =
        intentionFunctionBindings(functions, predicates);
  files["storage_dpi.cpp"] = intentionExecutionCpp(models, interfaces);
  std::string runtime;
  raw_string_ostream runtimeStream(runtime);
  emitIntentionRuntime(runtimeStream);
  files["storage.hpp"] = std::move(runtime);
  return std::move(files);
}

mlir::LogicalResult circt::ExportCpp::exportCppStorage(
    ModuleOp module, StringRef directory, StringRef sourceDirectory,
    IntentionCompiler compile, IntentionImporter import) {
  if (directory.empty())
    return module.emitError("Storage compilation requires --cpp-storage-dir");
  if (failed(verify(module)))
    return failure();
  std::map<std::string, std::string> files;
  auto *request =
      module.getBody()->empty() ? nullptr : &module.getBody()->front();
  if (request && isa<intention::BridgeReadOp, intention::BridgeReadFieldOp,
                     intention::BridgeBatchOp, intention::BridgeQueryOp,
                     intention::BridgeCycleOp>(request)) {
    if (module.getBody()->getOperations().size() != 1)
      return module.emitError("a bridge request must be the only operation");
    auto bridge = readIntentionBridge(*request);
    if (!bridge)
      return request->emitError(toString(bridge.takeError()));
    files[bridge->name + ".sv"] = emitIntentionBridge(*bridge, bridge->name);
    raw_string_ostream stream(files["bridge.json"]);
    llvm::json::OStream json(stream, 2);
    json.object([&] {
      json.attribute("name", bridge->name);
      json.attribute("words", static_cast<int64_t>(bridge->packing.words));
      json.attributeArray("fields", [&] {
        for (auto field : bridge->packing.fields)
          json.object([&] {
            json.attribute("width", static_cast<int64_t>(field.width));
            json.attribute("offset", static_cast<int64_t>(field.offset));
          });
      });
    });
    stream << "\n";
  } else {
    for (auto &op : *module.getBody())
      if (!isa<intention::StorageOp>(op))
        return op.emitError("expected captured Intention Storage contract");
    if (failed(resolveIntentionBodies(module, sourceDirectory, import)))
      return failure();
    auto models = readIntentionIR(module);
    if (!models)
      return module.emitError(toString(models.takeError()));
    auto compiled = compileIntentionIR(*models, compile);
    if (!compiled)
      return module.emitError(toString(compiled.takeError()));
    files = std::move(*compiled);
    raw_string_ostream stream(files["intention.mlir"]);
    module.print(stream, OpPrintingFlags().enableDebugInfo());
  }
  // Finish all compilation before publishing any of the requested artifacts.
  for (auto &[name, source] : files) {
    SmallString<256> path(directory);
    sys::path::append(path, name);
    if (auto error = sys::fs::create_directories(sys::path::parent_path(path)))
      return module.emitError("cannot create artifact directory: ")
             << error.message();
    std::error_code error;
    ToolOutputFile output(path, error, sys::fs::OF_Text);
    if (error)
      return module.emitError("cannot write artifact: ")
             << path << ": " << error.message();
    output.os() << source;
    output.os().flush();
    if (output.os().has_error())
      return module.emitError("failed writing artifact: ") << path;
    output.keep();
  }
  return success();
}

IntentionResultPacking::IntentionResultPacking(ArrayRef<unsigned> widths) {
  unsigned next = 0;
  for (unsigned width : widths) {
    if (next % 64 && next % 64 + width > 64)
      next += 64 - next % 64;
    fields.push_back({width, next});
    next += width;
  }
  words = (next + 63) / 64;
}
static std::string intentionSymbol(StringRef kind, uint64_t storage) {
  return ("intention_storage_" + kind + "_" + Twine(storage)).str();
}

static std::vector<IntentionPort>
storageExpandedPorts(ArrayRef<IntentionPort> ports) {
  std::vector<IntentionPort> result;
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

// Pin binding order is frontend metadata; positional DPI order is
// backend-owned.
static std::vector<IntentionPort>
orderCyclePorts(std::vector<IntentionPort> ports) {
  const auto number = [](StringRef text) {
    uint64_t value = 0;
    return text.getAsInteger(10, value) ? std::numeric_limits<uint64_t>::max()
                                        : value;
  };
  const auto key = [&](const IntentionPort &port) {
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

static std::vector<IntentionPort>
intentionCyclePorts(const IntentionIR &storage) {
  std::vector<IntentionPort> ports{{"reset", 1}};
  unsigned index = 0;
  for (auto &op : storage.operations)
    if (isa<intention::WriteOp, intention::WriteFieldOp>(op.operation)) {
      auto suffix = std::to_string(index++);
      ports.push_back({"guard_" + suffix, 1});
      ports.push_back({"index_" + suffix, intentionWidth(op.index)});
      ports.push_back({"value_" + suffix, intentionWidth(op.value)});
    }
  for (auto &op : storage.operations) {
    auto suffix = std::to_string(op.getId());
    if (isa<intention::UpdateOp, intention::UpdateFieldOp,
            intention::CamWriteOp>(op.operation))
      ports.push_back({"function_guard_" + suffix, 1});
    if (isa<intention::CamWriteOp, intention::UpdateOp,
            intention::UpdateFieldOp>(op.operation)) {
      for (unsigned i = 0; i < op.parameters.size(); ++i)
        ports.push_back(
            {"function_parameter_" + suffix + "_" + std::to_string(i),
             intentionWidth(op.parameters[i])});
      if (isa<intention::CamWriteOp>(op.operation))
        ports.push_back({"function_value_" + suffix, intentionWidth(op.value)});
    }
  }
  return orderCyclePorts(std::move(ports));
}

static Expected<IntentionBridge>
prepareIntentionBridge(IntentionBridge bridge) {
  uint64_t total = 0;
  for (auto width : bridge.results)
    total += uint64_t(width) + 63;
  if (total > unsigned(std::numeric_limits<int>::max()))
    return createStringError(inconvertibleErrorCode(),
                             "Storage result packing overflow");
  std::string name;
  if (bridge.kind == IntentionBridgeKind::Read ||
      bridge.kind == IntentionBridgeKind::ReadField ||
      bridge.kind == IntentionBridgeKind::Batch) {
    name = bridge.kind != IntentionBridgeKind::Batch
               ? "StorageReadBridge_" + std::to_string(bridge.storage) + "_" +
                     std::to_string(bridge.op)
               : "StorageReadBatchBridge_" + std::to_string(bridge.storage);
  } else if (bridge.kind == IntentionBridgeKind::Query) {
    name = "StorageFunctionQuery_" + std::to_string(bridge.storage) + "_" +
           std::to_string(bridge.op) + "_fn_" + std::to_string(bridge.function);
  } else {
    name = "StorageCycleBridge_" + std::to_string(bridge.storage);
  }
  bridge.name = name;
  if (bridge.kind == IntentionBridgeKind::Cycle)
    bridge.ports = orderCyclePorts(std::move(bridge.ports));
  bridge.packing = IntentionResultPacking(
      std::vector<unsigned>(bridge.results.begin(), bridge.results.end()));
  auto add = [&](std::string name, unsigned width, bool output = false) {
    bridge.arguments.push_back(
        {std::move(name), width == 1 ? 1u : 64u, output});
  };
  auto inputs = [&](ArrayRef<IntentionPort> ports) {
    for (auto &port : storageExpandedPorts(ports)) {
      add(port.name, port.width);
      bridge.arguments.back().source = port.source;
      bridge.arguments.back().offset = port.offset;
      bridge.arguments.back().bits = port.bits;
    }
  };
  if (bridge.kind == IntentionBridgeKind::Read ||
      bridge.kind == IntentionBridgeKind::ReadField) {
    bridge.symbol = intentionSymbol(
        bridge.kind == IntentionBridgeKind::Read ? "read" : "read_field",
        bridge.storage);
    if (bridge.kind == IntentionBridgeKind::ReadField)
      bridge.symbol += "_" + std::to_string(bridge.op);
    add("index", 64);
    add("epoch", 1);
    if (bridge.width > 64)
      for (unsigned i = 0; i < (bridge.width + 63) / 64; ++i)
        add("word_" + std::to_string(i), 64, true);
  } else {
    add("epoch", 1);
    if (bridge.kind == IntentionBridgeKind::Batch) {
      bridge.symbol = intentionSymbol("read_batch", bridge.storage);
      for (unsigned i = 0; i < bridge.results.size(); ++i) {
        add("index_" + std::to_string(i), 64);
        auto width = bridge.results[i];
        for (unsigned j = 0; j < (width + 63) / 64; ++j)
          add("value_" + std::to_string(i) + "_word_" + std::to_string(j), 64,
              true);
      }
    } else if (bridge.kind == IntentionBridgeKind::Query) {
      bridge.symbol = intentionSymbol("query", bridge.storage) + "_" +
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
      bridge.symbol = intentionSymbol("cycle", bridge.storage);
      inputs(bridge.ports);
    }
  }
  return bridge;
}
static Expected<IntentionBridge> readIntentionBridge(Operation &request) {
  IntentionBridge bridge;
  if (auto read = dyn_cast<intention::BridgeReadOp>(request)) {
    bridge.kind = IntentionBridgeKind::Read;
    bridge.storage = read.getStorage();
    bridge.op = read.getOp();
    bridge.width = read.getWidth();
  } else if (auto read = dyn_cast<intention::BridgeReadFieldOp>(request)) {
    bridge.kind = IntentionBridgeKind::ReadField;
    bridge.storage = read.getStorage();
    bridge.op = read.getOp();
    bridge.width = read.getWidth();
  } else if (auto batch = dyn_cast<intention::BridgeBatchOp>(request)) {
    bridge.kind = IntentionBridgeKind::Batch;
    bridge.storage = batch.getStorage();
    bridge.results.assign(batch.getWidths().begin(), batch.getWidths().end());
  } else if (auto query = dyn_cast<intention::BridgeQueryOp>(request)) {
    bridge.kind = IntentionBridgeKind::Query;
    bridge.storage = query.getStorage();
    bridge.op = query.getOp();
    bridge.function = query.getFunction();
    bridge.parameters.assign(query.getParameters().begin(),
                             query.getParameters().end());
    bridge.results.assign(query.getResults().begin(), query.getResults().end());
    bridge.overflow = query.getOverflow();
  } else {
    auto cycle = cast<intention::BridgeCycleOp>(request);
    bridge.kind = IntentionBridgeKind::Cycle;
    bridge.storage = cycle.getStorage();
    for (auto item : cycle.getPorts()) {
      auto port = cast<DictionaryAttr>(item);
      bridge.ports.push_back(
          {port.getAs<StringAttr>("name").getValue().str(),
           unsigned(port.getAs<IntegerAttr>("width").getInt())});
    }
    for (auto guard : cycle.getGuards())
      bridge.guards.push_back(cast<StringAttr>(guard).getValue().str());
  }
  return prepareIntentionBridge(std::move(bridge));
}

static Expected<std::vector<IntentionBridge>>
prepareIntentionInterfaces(const IntentionIR &storage) {
  std::vector<IntentionBridge> requests;
  std::vector<int64_t> reads;
  for (auto &op : storage.operations) {
    IntentionBridge bridge;
    bridge.storage = storage.id;
    bridge.op = op.getId();
    if (isa<intention::ReadOp, intention::ReadFieldOp>(op.operation)) {
      if (reads.size() == unsigned(std::numeric_limits<int>::max()))
        return createStringError(inconvertibleErrorCode(),
                                 "Storage read batch count overflow");
      bridge.kind = isa<intention::ReadOp>(op.operation)
                        ? IntentionBridgeKind::Read
                        : IntentionBridgeKind::ReadField;
      bridge.width = intentionMember(storage.entry, op.path).width;
      reads.push_back(bridge.width);
    } else if (isa<intention::ForeachOp, intention::ForeachFieldOp,
                   intention::CamQueryOp>(op.operation)) {
      bridge.kind = IntentionBridgeKind::Query;
      bridge.function = op.getFunction().getId();
      auto query = dyn_cast<intention::CamQueryOp>(op.operation);
      bridge.overflow = query && query.getQuery() == "ReadMatches";
      for (auto value : op.parameters)
        bridge.parameters.push_back(intentionWidth(value));
      for (auto value : op.operation->getResults())
        bridge.results.push_back(intentionWidth(value));
    } else
      continue;
    requests.push_back(std::move(bridge));
  }
  if (!reads.empty()) {
    IntentionBridge bridge;
    bridge.storage = storage.id;
    bridge.kind = IntentionBridgeKind::Batch;
    bridge.results = std::move(reads);
    requests.push_back(std::move(bridge));
  }
  IntentionBridge cycle;
  cycle.storage = storage.id;
  cycle.kind = IntentionBridgeKind::Cycle;
  cycle.ports = intentionCyclePorts(storage);
  if (storage.initialized)
    cycle.guards.push_back("reset");
  unsigned write = 0;
  for (auto &op : storage.operations)
    if (isa<intention::WriteOp, intention::WriteFieldOp>(op.operation))
      cycle.guards.push_back("guard_" + std::to_string(write++));
  for (auto &op : storage.operations)
    if (isa<intention::UpdateOp, intention::UpdateFieldOp,
            intention::CamWriteOp>(op.operation))
      cycle.guards.push_back("function_guard_" + std::to_string(op.getId()));
  requests.push_back(std::move(cycle));
  for (auto &bridge : requests) {
    auto prepared = prepareIntentionBridge(std::move(bridge));
    if (!prepared)
      return prepared.takeError();
    bridge = std::move(*prepared);
  }
  return requests;
}
