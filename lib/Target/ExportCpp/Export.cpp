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
#include "llvm/Support/Path.h"
#include "llvm/Support/ToolOutputFile.h"
#include <limits>
#include <set>
#include <tuple>

using namespace circt;
using namespace circt::ExportCpp;
using namespace llvm;
using namespace mlir;

static Expected<IntentionBridge>
readIntentionBridge(intention::BridgeOp request);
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
compileIntentionIR(ArrayRef<IntentionIR> models, IntentionCompiler compile,
                   ModuleOp design, bool batchReads) {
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
      if (op.kind == "CamWriteOp" || op.kind == "CamQueryOp")
        predicates.insert(op.function);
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
  if (design &&
      failed(composeIntention(design, models, interfaces, batchReads)))
    return createStringError(inconvertibleErrorCode(),
                             "Storage circuit composition failed");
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

Expected<IntentionArtifacts> circt::ExportCpp::compileCppStorage(
    ModuleOp module, StringRef sourceDirectory, IntentionCompiler compile,
    IntentionImporter import, ModuleOp design, bool batchReads) {

  if (failed(verify(module)))
    return createStringError(inconvertibleErrorCode(), "invalid Intention IR");
  std::map<std::string, std::string> files;
  auto bridges = module.getOps<intention::BridgeOp>();
  if (!bridges.empty()) {
    if (design)
      return createStringError(inconvertibleErrorCode(),
                               "Storage composition requires Storage contracts");
    if (!llvm::hasSingleElement(bridges) ||
        module.getBody()->getOperations().size() != 1)
      return createStringError(inconvertibleErrorCode(),
                               "a bridge request must be the only operation");
    auto request = *bridges.begin();
    auto bridge = readIntentionBridge(request);
    if (!bridge)
      return bridge.takeError();
    files[bridge->name + ".sv"] = emitIntentionBridge(*bridge, bridge->name);
    OpBuilder builder(module.getContext());
    request->setAttr("name", builder.getStringAttr(bridge->name));
    request->setAttr("words", builder.getI64IntegerAttr(bridge->packing.words));
    SmallVector<int64_t> widths, offsets;
    for (auto field : bridge->packing.fields) {
      widths.push_back(field.width);
      offsets.push_back(field.offset);
    }
    request->setAttr("field_widths", builder.getDenseI64ArrayAttr(widths));
    request->setAttr("field_offsets", builder.getDenseI64ArrayAttr(offsets));
    request->setAttrs(builder.getDictionaryAttr(
        {builder.getNamedAttr("kind", request.getKindAttr()),
         builder.getNamedAttr("storage", request.getStorageAttr()),
         builder.getNamedAttr("name", request->getAttr("name")),
         builder.getNamedAttr("words", request->getAttr("words")),
         builder.getNamedAttr("field_widths", request->getAttr("field_widths")),
         builder.getNamedAttr("field_offsets",
                              request->getAttr("field_offsets"))}));
    raw_string_ostream stream(files["bridge.mlir"]);
    module.print(stream, OpPrintingFlags().enableDebugInfo());
  } else {
    for (auto &op : *module.getBody())
      if (!isa<intention::StorageOp>(op)) {
        op.emitError("expected captured Intention Storage contract");
        return createStringError(inconvertibleErrorCode(),
                                 "invalid Storage compilation input");
      }
    if (failed(resolveIntentionBodies(module, sourceDirectory, import)))
      return createStringError(inconvertibleErrorCode(),
                               "Storage callback import failed");
    auto models = readIntentionIR(module);
    if (!models)
      return models.takeError();
    auto compiled = compileIntentionIR(*models, compile, design, batchReads);
    if (!compiled)
      return compiled.takeError();
    files = std::move(*compiled);
    raw_string_ostream stream(files["intention.mlir"]);
    module.print(stream, OpPrintingFlags().enableDebugInfo());
  }
  return files;
}

LogicalResult
circt::ExportCpp::writeCppStorage(ModuleOp module, StringRef directory,
                                  const IntentionArtifacts &files) {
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

LogicalResult circt::ExportCpp::exportCppStorage(ModuleOp module,
                                                 StringRef directory,
                                                 StringRef sourceDirectory,
                                                 IntentionCompiler compile,
                                                 IntentionImporter import) {
  if (directory.empty())
    return module.emitError("Storage compilation requires --cpp-storage-dir");
  auto files = compileCppStorage(module, sourceDirectory, compile, import);
  if (!files)
    return module.emitError(toString(files.takeError()));
  return writeCppStorage(module, directory, *files);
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
    if (op.kind == "WriteOp" || op.kind == "WriteFieldOp") {
      auto suffix = std::to_string(index++);
      ports.push_back({"guard_" + suffix, 1});
      ports.push_back({"index_" + suffix, storage.values.at(op.index).width});
      ports.push_back({"value_" + suffix, storage.values.at(op.value).width});
    }
  for (auto &op : storage.operations) {
    auto suffix = std::to_string(op.id);
    if (op.kind == "UpdateOp" || op.kind == "UpdateFieldOp" ||
        op.kind == "CamWriteOp")
      ports.push_back({"function_guard_" + suffix, 1});
    if (op.kind == "CamWriteOp" || op.kind == "UpdateOp" ||
        op.kind == "UpdateFieldOp") {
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

static Error validateIntentionBridgeRequest(IntentionBridge &bridge) {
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
  if (bridge.kind == "read" || bridge.kind == "read_field" ||
      bridge.kind == "batch") {
    if ((bridge.results.empty() && !positive(bridge.width)) ||
        (bridge.kind != "batch" && !positive(bridge.width)) ||
        (bridge.kind == "batch" &&
         (!positive(bridge.count) ||
          (!bridge.results.empty() &&
           bridge.results.size() != unsigned(bridge.count)))))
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

static Expected<IntentionBridge>
prepareIntentionBridge(IntentionBridge bridge) {
  uint64_t total = 0;
  for (auto width : bridge.results)
    total += uint64_t(width) + 63;
  if (total > unsigned(std::numeric_limits<int>::max()))
    return createStringError(inconvertibleErrorCode(),
                             "Storage result packing overflow");
  std::string name;
  if (bridge.kind == "read" || bridge.kind == "read_field" ||
      bridge.kind == "batch") {
    name = bridge.kind != "batch"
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
  if (bridge.kind == "read" || bridge.kind == "read_field") {
    bridge.symbol = intentionSymbol(bridge.kind, bridge.storage);
    if (bridge.kind == "read_field")
      bridge.symbol += "_" + std::to_string(bridge.op);
    add("index", 64);
    add("epoch", 1);
    if (bridge.width > 64)
      for (unsigned i = 0; i < (bridge.width + 63) / 64; ++i)
        add("word_" + std::to_string(i), 64, true);
  } else {
    add("epoch", 1);
    if (bridge.kind == "batch") {
      bridge.symbol = intentionSymbol("read_batch", bridge.storage);
      for (unsigned i = 0; i < bridge.count; ++i) {
        add("index_" + std::to_string(i), 64);
        auto width = bridge.results.empty() ? bridge.width : bridge.results[i];
        for (unsigned j = 0; j < (width + 63) / 64; ++j)
          add("value_" + std::to_string(i) + "_word_" + std::to_string(j), 64,
              true);
      }
    } else if (bridge.kind == "query") {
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
static Expected<IntentionBridge>
readIntentionBridge(intention::BridgeOp request) {
  IntentionBridge bridge;
  bridge.kind = request.getKind().str();
  bridge.storage = request.getStorageAttr().getInt();
  auto integer = [&](StringRef key, int64_t &value) {
    if (auto attr = request->getAttr(key)) {
      auto number = dyn_cast<IntegerAttr>(attr);
      if (!number || !number.getValue().isSignedIntN(64))
        return false;
      value = number.getInt();
    }
    return true;
  };
  auto array = [&](StringRef key, std::vector<int64_t> &values) {
    if (auto attr = request->getAttr(key)) {
      auto numbers = dyn_cast<DenseI64ArrayAttr>(attr);
      if (!numbers)
        return false;
      values.assign(numbers.asArrayRef().begin(), numbers.asArrayRef().end());
    }
    return true;
  };
  if (!integer("op", bridge.op) || !integer("function", bridge.function) ||
      !integer("width", bridge.width) || !integer("count", bridge.count) ||
      !array("parameters", bridge.parameters) ||
      !array("results", bridge.results))
    return createStringError(inconvertibleErrorCode(),
                             "invalid Storage bridge integer attributes");
  if (auto attr = request->getAttr("overflow")) {
    auto flag = dyn_cast<BoolAttr>(attr);
    if (!flag)
      return createStringError(inconvertibleErrorCode(),
                               "invalid Storage overflow flag");
    bridge.overflow = flag.getValue();
  }
  if (auto attr = request->getAttr("ports")) {
    auto ports = dyn_cast<ArrayAttr>(attr);
    if (!ports)
      return createStringError(inconvertibleErrorCode(),
                               "expected Storage bridge port array");
    for (auto item : ports) {
      auto port = dyn_cast<DictionaryAttr>(item);
      auto name = port ? port.getAs<StringAttr>("name") : StringAttr();
      auto width = port ? port.getAs<IntegerAttr>("width") : IntegerAttr();
      if (!name || name.getValue().empty() || !width ||
          !width.getValue().isSignedIntN(64) || width.getInt() <= 0 ||
          width.getInt() > std::numeric_limits<int>::max() ||
          (!isAlpha(name.getValue().front()) &&
           name.getValue().front() != '_') ||
          !llvm::all_of(name.getValue(),
                        [](char c) { return isAlnum(c) || c == '_'; }))
        return createStringError(inconvertibleErrorCode(),
                                 "invalid Storage port name or width");
      bridge.ports.push_back({name.getValue().str(), unsigned(width.getInt())});
    }
  }
  if (auto attr = request->getAttr("guards")) {
    auto guards = dyn_cast<ArrayAttr>(attr);
    if (!guards)
      return createStringError(inconvertibleErrorCode(),
                               "expected Storage guard array");
    for (auto item : guards) {
      auto name = dyn_cast<StringAttr>(item);
      if (!name)
        return createStringError(inconvertibleErrorCode(),
                                 "invalid Storage guard name");
      bridge.guards.push_back(name.getValue().str());
    }
  }
  if (auto error = validateIntentionBridgeRequest(bridge))
    return std::move(error);
  return prepareIntentionBridge(std::move(bridge));
}

static Expected<std::vector<IntentionBridge>>
prepareIntentionInterfaces(const IntentionIR &storage) {
  std::vector<IntentionBridge> requests;
  std::vector<int64_t> reads;
  for (auto &op : storage.operations) {
    IntentionBridge bridge;
    bridge.storage = storage.id;
    bridge.op = op.id;
    if (op.kind == "ReadOp" || op.kind == "ReadFieldOp") {
      if (reads.size() == unsigned(std::numeric_limits<int>::max()))
        return createStringError(inconvertibleErrorCode(),
                                 "Storage read batch count overflow");
      bridge.kind = op.kind == "ReadOp" ? "read" : "read_field";
      bridge.width = intentionMember(storage.entry, op.path).width;
      reads.push_back(bridge.width);
    } else if (op.kind == "ForeachOp" || op.kind == "ForeachFieldOp" ||
               op.kind == "CamQueryOp") {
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
  if (!reads.empty()) {
    IntentionBridge bridge;
    bridge.storage = storage.id;
    bridge.kind = "batch";
    bridge.count = reads.size();
    bridge.width = storage.entry.width;
    bridge.results = std::move(reads);
    requests.push_back(std::move(bridge));
  }
  IntentionBridge cycle;
  cycle.storage = storage.id;
  cycle.kind = "cycle";
  cycle.ports = intentionCyclePorts(storage);
  if (storage.initialized)
    cycle.guards.push_back("reset");
  unsigned write = 0;
  for (auto &op : storage.operations)
    if (op.kind == "WriteOp" || op.kind == "WriteFieldOp")
      cycle.guards.push_back("guard_" + std::to_string(write++));
  for (auto &op : storage.operations)
    if (op.kind == "UpdateOp" || op.kind == "UpdateFieldOp" ||
        op.kind == "CamWriteOp")
      cycle.guards.push_back("function_guard_" + std::to_string(op.id));
  requests.push_back(std::move(cycle));
  for (auto &bridge : requests) {
    auto prepared = prepareIntentionBridge(std::move(bridge));
    if (!prepared)
      return prepared.takeError();
    bridge = std::move(*prepared);
  }
  return requests;
}
