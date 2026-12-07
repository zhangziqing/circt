// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "StorageProgram.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "mlir/IR/OperationSupport.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/MathExtras.h"
#include <limits>

using namespace llvm;
using namespace circt;
using namespace mlir;
using namespace circt::ExportCpp;

static bool invalid(json::Path path, StringLiteral message) {
  path.report(message);
  return false;
}

static const json::Value *getField(const json::Value &value, StringLiteral name,
                                   json::Path path) {
  auto *object = value.getAsObject();
  if (!object) {
    path.report("expected Storage descriptor object");
    return nullptr;
  }
  auto *field = object->get(name);
  if (!field)
    path.field(name).report("missing Storage descriptor member");
  return field;
}

static const json::Array *getArrayField(const json::Value &value,
                                        StringLiteral name, json::Path path) {
  auto *field = getField(value, name, path);
  if (!field)
    return nullptr;
  auto *array = field->getAsArray();
  if (!array)
    path.field(name).report("expected Storage descriptor array");
  return array;
}

static bool parseTag(const json::Value &value, std::string &result,
                     json::Path path) {
  if (auto text = value.getAsString())
    result = text->str();
  else {
    json::ObjectMapper map(value, path);
    if (!map || !map.map("$type", result))
      return false;
  }
  StringRef name(result);
  if (!name.consume_front("IntentionModel."))
    return invalid(path, "invalid Storage type tag");
  result = name.str();
  return true;
}

static bool parseFieldPath(const json::Value &value, std::string &result,
                           json::Path path) {
  auto *steps = value.getAsArray();
  if (!steps)
    return invalid(path, "expected Storage field path array");
  for (auto step : llvm::enumerate(*steps)) {
    auto stepPath = path.index(step.index());
    std::string kind;
    if (!parseTag(step.value(), kind, stepPath))
      return false;
    json::ObjectMapper map(step.value(), stepPath);
    if (!map)
      return false;
    if (kind == "BundleField") {
      std::string name;
      if (!map.map("name", name))
        return false;
      result += "." + name;
    } else if (kind == "VecElement") {
      int64_t index = 0;
      if (!map.map("index", index))
        return false;
      if (index < 0)
        return invalid(stepPath.field("index"),
                       "expected nonnegative Storage integer");
      result += "[" + std::to_string(index) + "]";
    } else
      return invalid(stepPath, "unknown Storage field step");
  }
  return true;
}

static bool parseValueId(const json::Value &value, uint64_t &result,
                         json::Path path) {
  json::ObjectMapper map(value, path);
  int64_t number = 0;
  if (!map || !map.map("value", number))
    return false;
  if (number < 0)
    return invalid(path.field("value"), "expected nonnegative Storage integer");
  result = number;
  return true;
}

static bool parseIdField(const json::Value &value, StringLiteral name,
                         uint64_t &result, json::Path path) {
  auto *field = getField(value, name, path);
  return field && parseValueId(*field, result, path.field(name));
}

static bool parseOperands(const json::Value &value,
                          std::vector<uint64_t> &result, bool wrapped,
                          json::Path path) {
  auto *operands = value.getAsArray();
  if (!operands)
    return invalid(path, "expected Storage operand array");
  for (auto operand : llvm::enumerate(*operands)) {
    uint64_t id = 0;
    auto operandPath = path.index(operand.index());
    bool parsed = wrapped
                      ? parseIdField(operand.value(), "value", id, operandPath)
                      : parseValueId(operand.value(), id, operandPath);
    if (!parsed)
      return false;
    result.push_back(id);
  }
  return true;
}

namespace {
// Decode the existing versioned capture format. Missing or invalid input never
// reaches emission; callbacks remain original FIRRTL rather than expressions in
// a second language. Decimal reset strings are retained without host rounding.
class Reader {
public:
  Reader(MLIRContext &context, StorageImporter import)
      : import(import), context(context) {}
  StorageImporter import;
  MLIRContext &context;
  std::string error;
  bool require(bool valid, StringRef message) {
    if (!valid && error.empty())
      error = message.str();
    return valid;
  }
  const json::Value &get(const json::Value &value, StringRef name) {
    if (auto *object = value.getAsObject())
      if (auto *field = object->get(name))
        return *field;
    require(false, ("missing Storage descriptor member: " + name).str());
    static const json::Value empty(nullptr);
    return empty;
  }
  const json::Array &array(const json::Value &value) {
    if (auto *result = value.getAsArray())
      return *result;
    require(false, "expected Storage descriptor array");
    static const json::Array empty;
    return empty;
  }
  std::string text(const json::Value &value) {
    if (auto result = value.getAsString())
      return result->str();
    require(false, "expected Storage descriptor string");
    return {};
  }
  uint64_t number(const json::Value &value) {
    auto result = value.getAsInteger();
    require(result && *result >= 0, "expected nonnegative Storage integer");
    return result && *result >= 0 ? *result : 0;
  }
  uint64_t id(const json::Value &value) { return number(get(value, "value")); }
  std::string tag(const json::Value &value) {
    auto name = value.getAsString() ? value.getAsString()->str()
                                    : text(get(value, "$type"));
    StringRef shortName(name);
    require(shortName.consume_front("IntentionModel."),
            "invalid Storage type tag");
    return shortName.str();
  }
  std::string path(const json::Value &value) {
    json::Path::Root path;
    std::string result;
    if (!parseFieldPath(value, result, path) && error.empty())
      error = toString(path.getError());
    return result;
  }
  EntrySchema parseEntryShape(const json::Value &value) {
    json::Path::Root path;
    EntrySchema result;
    if (!parseEntryShape(value, result, path) && error.empty())
      error = toString(path.getError());
    return result;
  }
  bool parseEntryShape(const json::Value &value, EntrySchema &result,
                       json::Path path) {
    std::string kind;
    if (!parseTag(value, kind, path))
      return false;
    json::ObjectMapper map(value, path);
    if (!map)
      return false;
    firrtl::FIRRTLBaseType type;
    if (kind == "UIntType" || kind == "SIntType") {
      int64_t width = 0;
      if (!map.map("width", width))
        return false;
      if (width <= 0 || width > std::numeric_limits<int>::max())
        return invalid(path.field("width"), "invalid Storage width");
      type =
          kind == "UIntType"
              ? firrtl::FIRRTLBaseType(firrtl::UIntType::get(&context, width))
              : firrtl::FIRRTLBaseType(firrtl::SIntType::get(&context, width));
    } else if (kind == "BundleType") {
      auto *members = getArrayField(value, "fields", path);
      if (!members)
        return false;
      if (members->empty())
        return invalid(path.field("fields"), "empty Storage aggregate");
      llvm::SmallVector<firrtl::BundleType::BundleElement> fields;
      llvm::StringSet<> names;
      uint64_t width = 0;
      auto fieldsPath = path.field("fields");
      for (auto member : llvm::enumerate(*members)) {
        auto fieldPath = fieldsPath.index(member.index());
        auto *pair = member.value().getAsArray();
        if (!pair || pair->size() != 2)
          return invalid(fieldPath, "invalid Storage bundle field");
        std::string name;
        if (!json::fromJSON((*pair)[0], name, fieldPath.index(0)))
          return false;
        if (name.empty() || !names.insert(name).second)
          return invalid(fieldPath.index(0),
                         "duplicate or empty Storage field");
        EntrySchema child;
        if (!parseEntryShape((*pair)[1], child, fieldPath.index(1)))
          return false;
        width += child.width;
        if (width > std::numeric_limits<int>::max())
          return invalid(fieldPath, "Storage aggregate width overflow");
        fields.push_back({StringAttr::get(&context, name), false, child.type});
      }
      std::reverse(fields.begin(), fields.end());
      type = firrtl::BundleType::get(&context, fields);
    } else if (kind == "VecType") {
      int64_t count = 0;
      if (!map.map("size", count))
        return false;
      if (count <= 0 || count > std::numeric_limits<int>::max())
        return invalid(path.field("size"), "invalid Storage vector size");
      auto *element = getField(value, "element", path);
      EntrySchema child;
      if (!element || !parseEntryShape(*element, child, path.field("element")))
        return false;
      if (count * uint64_t(child.width) > std::numeric_limits<int>::max())
        return invalid(path, "Storage aggregate width overflow");
      type = firrtl::FVectorType::get(child.type, count);
    } else
      return invalid(path, "unsupported Storage logical type");
    auto schema = EntrySchema::get(type);
    if (failed(schema))
      return invalid(path, "invalid Storage logical type");
    result = std::move(*schema);
    return true;
  }
  EntrySchema parseEntryLayout(const json::Value &value) {
    json::Path::Root path;
    EntrySchema result;
    if (!parseEntryLayout(value, result, path) && error.empty())
      error = toString(path.getError());
    return result;
  }
  bool parseEntryLayout(const json::Value &value, EntrySchema &result,
                        json::Path path) {
    auto *shape = getField(value, "shape", path);
    if (!shape || !parseEntryShape(*shape, result, path.field("shape")))
      return false;
    json::ObjectMapper map(value, path);
    int64_t width = 0;
    std::string packing;
    if (!map || !map.map("totalWidth", width) || !map.map("packing", packing))
      return false;
    if (width != result.width)
      return invalid(path.field("totalWidth"), "inconsistent Storage layout");
    if (packing != "chisel-asUInt-lsb-first-v1")
      return invalid(path.field("packing"), "inconsistent Storage layout");
    auto *leaves = getArrayField(value, "leaves", path);
    if (!leaves)
      return false;
    if (leaves->size() < result.fields.size())
      return invalid(path.field("leaves"), "missing Storage logical leaf");
    auto leavesPath = path.field("leaves");
    for (auto member : llvm::enumerate(result.fields)) {
      auto leafPath = leavesPath.index(member.index());
      auto &leaf = (*leaves)[member.index()];
      auto *selection = getField(leaf, "path", leafPath);
      std::string selected;
      if (!selection ||
          !parseFieldPath(*selection, selected, leafPath.field("path")))
        return false;
      json::ObjectMapper leafMap(leaf, leafPath);
      int64_t offset = 0, width = 0;
      bool isSigned = false;
      if (!leafMap || !leafMap.map("offset", offset) ||
          !leafMap.map("width", width) || !leafMap.map("signed", isSigned))
        return false;
      auto &field = member.value();
      if (selected != field.path || offset != field.offset ||
          width != field.width)
        return invalid(leafPath, "inconsistent Storage logical leaf");
      if (isSigned != isa<firrtl::SIntType>(field.type))
        return invalid(leafPath.field("signed"),
                       "inconsistent Storage signedness");
    }
    if (leaves->size() > result.fields.size())
      return invalid(leavesPath, "unexpected Storage logical leaf");
    return true;
  }
  bool validateCallback(const StorageFunction &callback, json::Path path) {
    if (!callback.ir)
      return invalid(path.field("chirrtl"), "invalid captured Storage circuit");
    auto circuits = (*callback.ir).getOps<firrtl::CircuitOp>();
    if (!llvm::hasSingleElement(circuits))
      return invalid(path.field("chirrtl"),
                     "Storage callback requires one circuit");
    auto modules = (*circuits.begin()).getOps<firrtl::FModuleOp>();
    if (!llvm::hasSingleElement(modules))
      return invalid(path.field("chirrtl"),
                     "Storage callback requires one module");
    auto function = *modules.begin();
    if (function.getName() != callback.module ||
        function.getNumPorts() != callback.inputs.size() + 1)
      return invalid(path, "invalid captured Storage ports");
    auto inputsPath = path.field("inputs");
    for (unsigned i = 0; i < callback.inputs.size(); ++i)
      if (function.getPortDirection(i) != firrtl::Direction::In ||
          (function.getPortType(i) != callback.inputs[i].type &&
           (i == 0 ||
            function.getPortType(i) !=
                firrtl::UIntType::get(&context, callback.inputs[i].width))))
        return invalid(inputsPath.index(i), "invalid captured Storage input");
    auto output = callback.inputs.size();
    if (function.getPortDirection(output) != firrtl::Direction::Out ||
        (function.getPortType(output) != callback.output.type &&
         function.getPortType(output) !=
             firrtl::UIntType::get(&context, callback.output.width)))
      return invalid(path.field("output"), "invalid captured Storage output");
    return true;
  }
  StorageFunction parseFunction(const json::Value &value,
                                llvm::DenseSet<uint64_t> &functions) {
    json::Path::Root path;
    StorageFunction result;
    if (!parseFunction(value, result, path)) {
      if (error.empty())
        error = toString(path.getError());
      return result;
    }
    require(functions.insert(result.id).second, "invalid Storage function");
    return result;
  }
  bool parseFunction(const json::Value &value, StorageFunction &result,
                     json::Path path) {
    auto *identity = getField(value, "id", path);
    if (!identity || !parseValueId(*identity, result.id, path.field("id")))
      return false;
    json::ObjectMapper map(value, path);
    if (!map || !map.map("module", result.module) ||
        !map.map("chirrtl", result.body))
      return false;
    const bool identifier =
        !result.module.empty() &&
        (isAlpha(result.module.front()) || result.module.front() == '_') &&
        llvm::all_of(result.module,
                     [](char c) { return isAlnum(c) || c == '_'; });
    if (!identifier || result.body.empty())
      return invalid(path, "invalid Storage function");
    auto *inputs = getArrayField(value, "inputs", path);
    if (!inputs)
      return false;
    auto inputsPath = path.field("inputs");
    for (auto input : llvm::enumerate(*inputs)) {
      EntrySchema schema;
      if (!parseEntryLayout(input.value(), schema,
                            inputsPath.index(input.index())))
        return false;
      result.inputs.push_back(std::move(schema));
    }
    auto *output = getField(value, "output", path);
    if (!output ||
        !parseEntryLayout(*output, result.output, path.field("output")))
      return false;
    result.ir = import(result.body);
    return validateCallback(result, path);
  }
  bool parseInitialState(const json::Value &value, StorageDescriptor &storage,
                         json::Path path) {
    std::string kind;
    if (!parseTag(value, kind, path))
      return false;
    if (kind == "UnspecifiedInitialState")
      return true;
    if (kind != "FieldInitialState")
      return invalid(path, "invalid Storage initialization");
    auto *entries = getArrayField(value, "fields", path);
    if (!entries)
      return false;
    if (entries->size() != storage.entries)
      return invalid(path.field("fields"), "invalid Storage reset capacity");
    storage.initialized = true;
    auto entriesPath = path.field("fields");
    for (auto entry : llvm::enumerate(*entries)) {
      auto entryPath = entriesPath.index(entry.index());
      auto *fields = entry.value().getAsArray();
      if (!fields)
        return invalid(entryPath, "expected Storage reset field array");
      llvm::StringSet<> paths;
      for (auto field : llvm::enumerate(*fields)) {
        auto fieldPath = entryPath.index(field.index());
        auto *selection = getField(field.value(), "path", fieldPath);
        std::string selected;
        if (!selection ||
            !parseFieldPath(*selection, selected, fieldPath.field("path")))
          return false;
        auto member =
            llvm::find_if(storage.entry.fields, [&](const EntryField &field) {
              return field.path == selected;
            });
        if (member == storage.entry.fields.end() ||
            !paths.insert(selected).second)
          return invalid(fieldPath.field("path"),
                         "invalid Storage reset field");
        json::ObjectMapper map(field.value(), fieldPath);
        std::string decimal;
        if (!map || !map.map("value", decimal))
          return false;
        APInt bits;
        if (decimal.empty() ||
            !llvm::all_of(decimal, [](char c) { return isDigit(c); }) ||
            StringRef(decimal).getAsInteger(10, bits) ||
            bits.getActiveBits() > member->width)
          return invalid(fieldPath.field("value"),
                         "Storage reset value exceeds its field width");
        storage.resets.push_back({unsigned(entry.index()), *member, decimal});
      }
    }
    return true;
  }
  bool parseOperation(const json::Value &value, StorageOperation &op,
                      const StorageDescriptor &storage,
                      const llvm::DenseSet<uint64_t> &functions,
                      unsigned ordinal, unsigned version, json::Path path) {
    json::ObjectMapper map(value, path);
    int64_t order = 0;
    if (!map || !map.map("ordinal", order) ||
        !parseIdField(value, "id", op.id, path) ||
        !parseTag(value, op.kind, path))
      return false;
    if (order != ordinal)
      return invalid(path.field("ordinal"), "invalid Storage operation order");
    auto operand = [&](StringLiteral name, uint64_t &id) {
      auto *field = getField(value, name, path);
      if (!field || !parseIdField(*field, "value", id, path.field(name)))
        return false;
      if (!storage.values.count(id))
        return invalid(path.field(name), "unresolved Storage operand");
      return true;
    };
    auto operands = [&](StringLiteral name, std::vector<uint64_t> &ids,
                        bool wrapped) {
      auto *field = getField(value, name, path);
      return field && parseOperands(*field, ids, wrapped, path.field(name));
    };
    if (op.kind == "ReadOp") {
      uint64_t result = 0;
      if (!operand("index", op.index) ||
          !parseIdField(value, "result", result, path))
        return false;
      op.results.push_back(result);
    } else if (op.kind == "WriteOp" || op.kind == "WriteFieldOp") {
      if (!operand("guard", op.guard) || !operand("index", op.index) ||
          !operand("value", op.value))
        return false;
      if (op.kind == "WriteFieldOp") {
        auto *selection = getField(value, "fieldPath", path);
        if (!selection ||
            !parseFieldPath(*selection, op.path, path.field("fieldPath")))
          return false;
      }
    } else if (op.kind == "UpdateOp" || op.kind == "ForeachOp") {
      if (!parseIdField(value, "transform", op.function, path))
        return false;
      if (version >= 7 && !operands("params", op.parameters, true))
        return false;
      if (op.kind == "UpdateOp" ? !operand("guard", op.guard)
                                : !operands("results", op.results, false))
        return false;
    } else if (op.kind == "CamQueryOp" || op.kind == "CamWriteOp") {
      if (!parseIdField(value, "predicate", op.function, path) ||
          !operands("params", op.parameters, true))
        return false;
      if (op.kind == "CamWriteOp") {
        if (!operand("guard", op.guard) || !operand("value", op.value))
          return false;
        auto *selected = getArrayField(value, "fieldPath", path);
        if (!selected)
          return false;
        if (selected->size() > 1)
          return invalid(path.field("fieldPath"),
                         "invalid optional Storage field");
        if (!selected->empty() &&
            !parseFieldPath(selected->front(), op.path,
                            path.field("fieldPath").index(0)))
          return false;
      } else {
        auto *query = getField(value, "query", path);
        if (!query || !parseTag(*query, op.query, path.field("query")))
          return false;
        if (op.query == "ReadMatches") {
          json::ObjectMapper queryMap(*query, path.field("query"));
          int64_t maxHits = 0;
          if (!queryMap || !queryMap.map("maxHits", maxHits))
            return false;
          if (maxHits <= 0 || maxHits > storage.entries)
            return invalid(path.field("query").field("maxHits"),
                           "invalid Storage query");
          op.maxHits = maxHits;
        } else if (op.query != "AnyMatch" && op.query != "HitVector" &&
                   op.query != "HitIndices")
          return invalid(path.field("query"), "invalid Storage query");
        if (!operands("results", op.results, false))
          return false;
      }
    } else
      return invalid(path.field("$type"), "unknown Storage operation");
    auto paramsPath = path.field("params");
    for (auto parameter : llvm::enumerate(op.parameters))
      if (!storage.values.count(parameter.value()))
        return invalid(paramsPath.index(parameter.index()),
                       "unresolved Storage parameter");
    auto resultsPath = path.field("results");
    for (auto result : llvm::enumerate(op.results))
      if (!storage.values.count(result.value())) {
        if (op.kind == "ReadOp")
          return invalid(path.field("result"), "unresolved Storage result");
        return invalid(resultsPath.index(result.index()),
                       "unresolved Storage result");
      }
    if (op.kind != "ReadOp" && op.kind != "WriteOp" &&
        op.kind != "WriteFieldOp" && !functions.count(op.function))
      return invalid(path, "unresolved Storage function");
    if (!op.path.empty() && !storage.entry.member(op.path))
      return invalid(path.field("fieldPath"),
                     "invalid Storage field selection");
    return true;
  }
  StorageDescriptor parseStorageDescriptor(const json::Value &value) {
    StorageDescriptor result;
    auto version = number(get(value, "schemaVersion"));
    require(version == 6 || version == 7,
            "unsupported Storage descriptor schema");
    result.id = id(get(value, "id"));
    auto entries = number(get(value, "entries"));
    require(entries > 0 && entries <= std::numeric_limits<int>::max(),
            "invalid Storage capacity");
    result.entries = entries;
    result.entry = parseEntryLayout(get(value, "entry"));
    require(get(get(value, "reset"), "synchronous").getAsBoolean() ==
                    std::optional<bool>(true) &&
                get(get(value, "reset"), "activeHigh").getAsBoolean() ==
                    std::optional<bool>(true),
            "Storage requires clock-sampled active-high reset");
    for (auto &item : array(get(value, "values")))
      require(
          result.values
              .emplace(id(get(item, "id")), parseEntryShape(get(item, "tpe")))
              .second,
          "duplicate Storage value");
    llvm::DenseSet<uint64_t> functions;
    for (auto &item : array(get(value, "functions")))
      result.functions.push_back(parseFunction(item, functions));
    json::Path::Root initialPath;
    if (!parseInitialState(get(value, "initial"), result, initialPath)) {
      if (error.empty())
        error = toString(initialPath.getError());
      return result;
    }
    llvm::DenseSet<uint64_t> operations;
    unsigned ordinal = 0;
    for (auto &item : array(get(value, "operations"))) {
      StorageOperation op;
      json::Path::Root path;
      if (!parseOperation(item, op, result, functions, ordinal++, version,
                          path)) {
        if (error.empty())
          error = toString(path.getError());
        return result;
      }
      require(operations.insert(op.id).second,
              "invalid Storage operation order");
      result.operations.push_back(std::move(op));
    }
    if (error.empty()) {
      json::Path::Root path;
      if (!validateStorageDescriptor(result, path))
        error = toString(path.getError());
    }
    return result;
  }
  bool validateOperation(const StorageDescriptor &storage,
                         const StorageOperation &op, json::Path path) {
    auto valueType = [&](uint64_t id) -> const EntrySchema & {
      return storage.values.at(id);
    };
    auto guard = [&] {
      if (valueType(op.guard).type != firrtl::UIntType::get(&context, 1))
        return invalid(path.field("guard"), "Storage guard must be one bit");
      return true;
    };
    auto index = [&] {
      if (!isa<firrtl::UIntType>(valueType(op.index).type) ||
          valueType(op.index).width > 64)
        return invalid(path.field("index"),
                       "Storage index must fit an unsigned word");
      return true;
    };
    if (op.kind == "ReadOp") {
      if (!index())
        return false;
      if (op.results.size() != 1 ||
          valueType(op.results.front()).type != storage.entry.type)
        return invalid(path.field("result"), "invalid Storage read result");
      return true;
    }
    if (op.kind == "WriteOp" || op.kind == "WriteFieldOp") {
      if (!guard() || !index())
        return false;
      if (valueType(op.value).type !=
          storageMember(storage.entry, op.path).type)
        return invalid(path.field("value"), "invalid Storage write value");
      return true;
    }
    auto &function =
        *llvm::find_if(storage.functions, [&](const auto &function) {
          return function.id == op.function;
        });
    if (function.inputs.size() != op.parameters.size() + 1 ||
        function.inputs.empty() ||
        function.inputs.front().type != storage.entry.type)
      return invalid(path, "invalid Storage callback signature");
    auto paramsPath = path.field("params");
    for (auto parameter : llvm::enumerate(op.parameters))
      if (function.inputs[parameter.index() + 1].type !=
          valueType(parameter.value()).type)
        return invalid(paramsPath.index(parameter.index()),
                       "invalid Storage callback parameter");
    if (op.kind == "UpdateOp") {
      if (!guard())
        return false;
      if (function.output.type != storage.entry.type)
        return invalid(path, "invalid Storage update result");
      return true;
    }
    if (op.kind == "CamWriteOp") {
      if (!guard())
        return false;
      if (function.output.type != firrtl::UIntType::get(&context, 1) ||
          valueType(op.value).type !=
              storageMember(storage.entry, op.path).type)
        return invalid(path, "invalid Storage CAM write");
      return true;
    }
    unsigned count = storage.entries;
    if (op.kind == "CamQueryOp") {
      if (function.output.type != firrtl::UIntType::get(&context, 1))
        return invalid(path, "invalid Storage predicate result");
      if (op.query == "AnyMatch")
        count = 1;
      if (op.query == "ReadMatches")
        count = op.maxHits * 2;
    }
    auto resultsPath = path.field("results");
    if (op.results.size() != count)
      return invalid(resultsPath, "invalid Storage query result count");
    for (auto result : llvm::enumerate(op.results)) {
      auto expected = function.output.width;
      if (op.kind == "CamQueryOp") {
        if (op.query == "ReadMatches")
          expected = result.index() % 2 ? 1 : storage.entry.width;
        else
          expected =
              op.query == "HitIndices" ? Log2_64(storage.entries) + 1 : 1;
      }
      if (valueType(result.value()).width != expected)
        return invalid(resultsPath.index(result.index()),
                       "invalid Storage query result width");
    }
    return true;
  }
  bool validateStorageDescriptor(const StorageDescriptor &storage,
                                 json::Path path) {
    llvm::DenseSet<uint64_t> results;
    auto operationsPath = path.field("operations");
    for (auto operation : llvm::enumerate(storage.operations)) {
      auto operationPath = operationsPath.index(operation.index());
      if (!validateOperation(storage, operation.value(), operationPath))
        return false;
      for (auto id : operation.value().results)
        if (!results.insert(id).second)
          return invalid(operationPath, "multiply defined Storage result");
    }
    return true;
  }
};
} // namespace

Expected<std::vector<StorageDescriptor>>
circt::ExportCpp::parseStorageDescriptors(const json::Value &input,
                                          MLIRContext &context,
                                          StorageImporter import) {
  Reader reader(context, import);
  std::vector<StorageDescriptor> result;
  llvm::DenseSet<uint64_t> ids;
  auto add = [&](const json::Value &value) {
    auto descriptor = reader.parseStorageDescriptor(value);
    reader.require(ids.insert(descriptor.id).second,
                   "duplicate Storage identity");
    result.push_back(std::move(descriptor));
  };
  if (auto *array = input.getAsArray())
    for (auto &value : *array)
      add(value);
  else
    add(input);
  if (!reader.error.empty())
    return createStringError(inconvertibleErrorCode(), reader.error);
  std::map<uint64_t, const StorageFunction *> functions;
  for (auto &storage : result)
    for (auto &function : storage.functions) {
      auto inserted = functions.emplace(function.id, &function);
      if (inserted.second)
        continue;
      const auto &previous = *inserted.first->second;
      bool compatible = previous.module == function.module &&
                        previous.output.type == function.output.type &&
                        previous.inputs.size() == function.inputs.size();
      if (compatible)
        for (auto pair : llvm::zip(previous.inputs, function.inputs))
          compatible &= std::get<0>(pair).type == std::get<1>(pair).type;
      reader.require(compatible && OperationEquivalence::isEquivalentTo(
                                       *previous.ir, *function.ir,
                                       OperationEquivalence::IgnoreLocations),
                     "conflicting global Storage function");
    }
  if (!reader.error.empty())
    return createStringError(inconvertibleErrorCode(), reader.error);
  llvm::sort(result, [](auto &a, auto &b) { return a.id < b.id; });
  return result;
}
EntryField circt::ExportCpp::storageMember(const EntrySchema &shape,
                                           StringRef path) {
  auto field = shape.member(path);
  assert(field && "validated Storage field");
  return *field;
}
