// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "IntentionIR.h"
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

static bool reportInvalid(json::Path path, StringLiteral message) {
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
    return reportInvalid(path, "invalid Storage type tag");
  result = name.str();
  return true;
}

static bool parseFieldPath(const json::Value &value, std::string &result,
                           json::Path path) {
  auto *steps = value.getAsArray();
  if (!steps)
    return reportInvalid(path, "expected Storage field path array");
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
        return reportInvalid(stepPath.field("index"),
                             "expected nonnegative Storage integer");
      result += "[" + std::to_string(index) + "]";
    } else
      return reportInvalid(stepPath, "unknown Storage field step");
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
    return reportInvalid(path.field("value"),
                         "expected nonnegative Storage integer");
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
    return reportInvalid(path, "expected Storage operand array");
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
  Reader(MLIRContext &context, IntentionImporter import)
      : import(import), context(context) {}
  IntentionImporter import;
  MLIRContext &context;
  bool parseEntryShape(const json::Value &value, EntryLayout &result,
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
        return reportInvalid(path.field("width"), "invalid Storage width");
      type =
          kind == "UIntType"
              ? firrtl::FIRRTLBaseType(firrtl::UIntType::get(&context, width))
              : firrtl::FIRRTLBaseType(firrtl::SIntType::get(&context, width));
    } else if (kind == "BundleType") {
      auto *members = getArrayField(value, "fields", path);
      if (!members)
        return false;
      if (members->empty())
        return reportInvalid(path.field("fields"), "empty Storage aggregate");
      llvm::SmallVector<firrtl::BundleType::BundleElement> fields;
      llvm::StringSet<> names;
      uint64_t width = 0;
      auto fieldsPath = path.field("fields");
      for (auto member : llvm::enumerate(*members)) {
        auto fieldPath = fieldsPath.index(member.index());
        auto *pair = member.value().getAsArray();
        if (!pair || pair->size() != 2)
          return reportInvalid(fieldPath, "invalid Storage bundle field");
        std::string name;
        if (!json::fromJSON((*pair)[0], name, fieldPath.index(0)))
          return false;
        if (name.empty() || !names.insert(name).second)
          return reportInvalid(fieldPath.index(0),
                               "duplicate or empty Storage field");
        EntryLayout child;
        if (!parseEntryShape((*pair)[1], child, fieldPath.index(1)))
          return false;
        width += child.width;
        if (width > std::numeric_limits<int>::max())
          return reportInvalid(fieldPath, "Storage aggregate width overflow");
        fields.push_back({StringAttr::get(&context, name), false, child.type});
      }
      std::reverse(fields.begin(), fields.end());
      type = firrtl::BundleType::get(&context, fields);
    } else if (kind == "VecType") {
      int64_t count = 0;
      if (!map.map("size", count))
        return false;
      if (count <= 0 || count > std::numeric_limits<int>::max())
        return reportInvalid(path.field("size"), "invalid Storage vector size");
      auto *element = getField(value, "element", path);
      EntryLayout child;
      if (!element || !parseEntryShape(*element, child, path.field("element")))
        return false;
      if (count * uint64_t(child.width) > std::numeric_limits<int>::max())
        return reportInvalid(path, "Storage aggregate width overflow");
      type = firrtl::FVectorType::get(child.type, count);
    } else
      return reportInvalid(path, "unsupported Storage logical type");
    auto schema = EntryLayout::get(type);
    if (failed(schema))
      return reportInvalid(path, "invalid Storage logical type");
    result = std::move(*schema);
    return true;
  }
  bool parseEntryLayout(const json::Value &value, EntryLayout &result,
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
      return reportInvalid(path.field("totalWidth"),
                           "inconsistent Storage layout");
    if (packing != "chisel-asUInt-lsb-first-v1")
      return reportInvalid(path.field("packing"),
                           "inconsistent Storage layout");
    auto *leaves = getArrayField(value, "leaves", path);
    if (!leaves)
      return false;
    if (leaves->size() < result.fields.size())
      return reportInvalid(path.field("leaves"),
                           "missing Storage logical leaf");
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
        return reportInvalid(leafPath, "inconsistent Storage logical leaf");
      if (isSigned != isa<firrtl::SIntType>(field.type))
        return reportInvalid(leafPath.field("signed"),
                             "inconsistent Storage signedness");
    }
    if (leaves->size() > result.fields.size())
      return reportInvalid(leavesPath, "unexpected Storage logical leaf");
    return true;
  }
  bool validateCallback(const IntentionFunction &callback, json::Path path) {
    if (!callback.ir)
      return reportInvalid(path.field("chirrtl"),
                           "invalid captured Storage circuit");
    auto circuits = (*callback.ir).getOps<firrtl::CircuitOp>();
    if (!llvm::hasSingleElement(circuits))
      return reportInvalid(path.field("chirrtl"),
                           "Storage callback requires one circuit");
    auto modules = (*circuits.begin()).getOps<firrtl::FModuleOp>();
    if (!llvm::hasSingleElement(modules))
      return reportInvalid(path.field("chirrtl"),
                           "Storage callback requires one module");
    auto function = *modules.begin();
    if (callback.inputs.empty())
      return reportInvalid(path.field("inputs"),
                           "Storage callback requires an Entry input");
    if (function.getName() != callback.module ||
        function.getNumPorts() != callback.inputs.size() + 1)
      return reportInvalid(path, "invalid captured Storage ports");
    auto inputsPath = path.field("inputs");
    for (unsigned i = 0; i < callback.inputs.size(); ++i)
      if (function.getPortDirection(i) != firrtl::Direction::In ||
          (function.getPortType(i) != callback.inputs[i].type &&
           (i == 0 ||
            function.getPortType(i) !=
                firrtl::UIntType::get(&context, callback.inputs[i].width))))
        return reportInvalid(inputsPath.index(i),
                             "invalid captured Storage input");
    auto output = callback.inputs.size();
    if (function.getPortDirection(output) != firrtl::Direction::Out ||
        (function.getPortType(output) != callback.output.type &&
         function.getPortType(output) !=
             firrtl::UIntType::get(&context, callback.output.width)))
      return reportInvalid(path.field("output"),
                           "invalid captured Storage output");
    return true;
  }
  bool parseFunction(const json::Value &value, IntentionFunction &result,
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
      return reportInvalid(path, "invalid Storage function");
    auto *inputs = getArrayField(value, "inputs", path);
    if (!inputs)
      return false;
    auto inputsPath = path.field("inputs");
    for (auto input : llvm::enumerate(*inputs)) {
      EntryLayout schema;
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
  bool parseInitialState(const json::Value &value, IntentionIR &storage,
                         json::Path path) {
    std::string kind;
    if (!parseTag(value, kind, path))
      return false;
    if (kind == "UnspecifiedInitialState")
      return true;
    if (kind != "FieldInitialState")
      return reportInvalid(path, "invalid Storage initialization");
    auto *entries = getArrayField(value, "fields", path);
    if (!entries)
      return false;
    if (entries->size() != storage.entries)
      return reportInvalid(path.field("fields"),
                           "invalid Storage reset capacity");
    storage.initialized = true;
    auto entriesPath = path.field("fields");
    for (auto entry : llvm::enumerate(*entries)) {
      auto entryPath = entriesPath.index(entry.index());
      auto *fields = entry.value().getAsArray();
      if (!fields)
        return reportInvalid(entryPath, "expected Storage reset field array");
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
          return reportInvalid(fieldPath.field("path"),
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
          return reportInvalid(fieldPath.field("value"),
                               "Storage reset value exceeds its field width");
        storage.resets.push_back({unsigned(entry.index()), *member, decimal});
      }
    }
    return true;
  }
  bool parseOperation(const json::Value &value, IntentionOperation &op,
                      const IntentionIR &storage,
                      const llvm::DenseSet<uint64_t> &functions,
                      unsigned ordinal, unsigned version, json::Path path) {
    json::ObjectMapper map(value, path);
    int64_t order = 0;
    if (!map || !map.map("ordinal", order) ||
        !parseIdField(value, "id", op.id, path) ||
        !parseTag(value, op.kind, path))
      return false;
    if (order != ordinal)
      return reportInvalid(path.field("ordinal"),
                           "invalid Storage operation order");
    if (version < 8 && (op.kind == "ReadFieldOp" ||
                        op.kind == "UpdateFieldOp" ||
                        op.kind == "ForeachFieldOp"))
      return reportInvalid(path.field("$type"),
                           "Storage field reads and callbacks require schema 8");
    auto operand = [&](StringLiteral name, uint64_t &id) {
      auto *field = getField(value, name, path);
      if (!field || !parseIdField(*field, "value", id, path.field(name)))
        return false;
      if (!storage.values.count(id))
        return reportInvalid(path.field(name), "unresolved Storage operand");
      return true;
    };
    auto operands = [&](StringLiteral name, std::vector<uint64_t> &ids,
                        bool wrapped) {
      auto *field = getField(value, name, path);
      return field && parseOperands(*field, ids, wrapped, path.field(name));
    };
    if (op.kind == "ReadOp" || op.kind == "ReadFieldOp") {
      uint64_t result = 0;
      if (!operand("index", op.index) ||
          !parseIdField(value, "result", result, path))
        return false;
      op.results.push_back(result);
      if (op.kind == "ReadFieldOp") {
        auto *selection = getField(value, "fieldPath", path);
        if (!selection ||
            !parseFieldPath(*selection, op.path, path.field("fieldPath")))
          return false;
        if (op.path.empty())
          return reportInvalid(path.field("fieldPath"),
                               "Storage field read must select a member");
      }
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
    } else if (op.kind == "UpdateOp" || op.kind == "ForeachOp" ||
               op.kind == "UpdateFieldOp" || op.kind == "ForeachFieldOp") {
      if (!parseIdField(value, "transform", op.function, path))
        return false;
      if (version >= 7 && !operands("params", op.parameters, true))
        return false;
      if (version < 7)
        if (auto *params = value.getAsObject()->get("params")) {
          auto *array = params->getAsArray();
          if (!array || !array->empty())
            return reportInvalid(path.field("params"),
                                 "Storage callback parameters require schema 7");
        }
      if (op.kind == "UpdateOp" || op.kind == "UpdateFieldOp") {
        if (!operand("guard", op.guard))
          return false;
      } else if (!operands("results", op.results, false))
        return false;
      if (op.kind == "UpdateFieldOp" || op.kind == "ForeachFieldOp") {
        auto *selection = getField(value, "fieldPath", path);
        if (!selection ||
            !parseFieldPath(*selection, op.path, path.field("fieldPath")))
          return false;
        if (op.path.empty())
          return reportInvalid(path.field("fieldPath"),
                               "Storage field callback must select a member");
      }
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
          return reportInvalid(path.field("fieldPath"),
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
            return reportInvalid(path.field("query").field("maxHits"),
                                 "invalid Storage query");
          op.maxHits = maxHits;
        } else if (op.query != "AnyMatch" && op.query != "HitVector" &&
                   op.query != "HitIndices")
          return reportInvalid(path.field("query"), "invalid Storage query");
        if (!operands("results", op.results, false))
          return false;
      }
    } else
      return reportInvalid(path.field("$type"), "unknown Storage operation");
    auto paramsPath = path.field("params");
    for (auto parameter : llvm::enumerate(op.parameters))
      if (!storage.values.count(parameter.value()))
        return reportInvalid(paramsPath.index(parameter.index()),
                             "unresolved Storage parameter");
    auto resultsPath = path.field("results");
    for (auto result : llvm::enumerate(op.results))
      if (!storage.values.count(result.value())) {
        if (op.kind == "ReadOp" || op.kind == "ReadFieldOp")
          return reportInvalid(path.field("result"),
                               "unresolved Storage result");
        return reportInvalid(resultsPath.index(result.index()),
                             "unresolved Storage result");
      }
    if (op.kind != "ReadOp" && op.kind != "ReadFieldOp" &&
        op.kind != "WriteOp" && op.kind != "WriteFieldOp" &&
        !functions.count(op.function))
      return reportInvalid(path, "unresolved Storage function");
    if (!op.path.empty() && !storage.entry.member(op.path))
      return reportInvalid(path.field("fieldPath"),
                           "invalid Storage field selection");
    return true;
  }
  bool parseIntentionIR(const json::Value &value, IntentionIR &result,
                        json::Path path) {
    json::ObjectMapper map(value, path);
    int64_t version = 0, entries = 0;
    if (!map || !map.map("schemaVersion", version) ||
        !map.map("entries", entries) ||
        !parseIdField(value, "id", result.id, path))
      return false;
    if (version != 6 && version != 7 && version != 8)
      return reportInvalid(path.field("schemaVersion"),
                           "unsupported Storage descriptor schema");
    if (entries <= 0 || entries > std::numeric_limits<int>::max())
      return reportInvalid(path.field("entries"), "invalid Storage capacity");
    result.entries = entries;
    auto *entry = getField(value, "entry", path);
    if (!entry || !parseEntryLayout(*entry, result.entry, path.field("entry")))
      return false;
    auto *reset = getField(value, "reset", path);
    if (!reset)
      return false;
    json::ObjectMapper resetMap(*reset, path.field("reset"));
    bool synchronous = false, activeHigh = false;
    if (!resetMap || !resetMap.map("synchronous", synchronous) ||
        !resetMap.map("activeHigh", activeHigh))
      return false;
    if (!synchronous || !activeHigh)
      return reportInvalid(path.field("reset"),
                           "Storage requires clock-sampled active-high reset");
    auto *values = getArrayField(value, "values", path);
    if (!values)
      return false;
    auto valuesPath = path.field("values");
    for (auto value : llvm::enumerate(*values)) {
      auto valuePath = valuesPath.index(value.index());
      uint64_t id = 0;
      if (!parseIdField(value.value(), "id", id, valuePath))
        return false;
      auto *type = getField(value.value(), "tpe", valuePath);
      EntryLayout schema;
      if (!type || !parseEntryShape(*type, schema, valuePath.field("tpe")))
        return false;
      if (!result.values.emplace(id, std::move(schema)).second)
        return reportInvalid(valuePath.field("id"), "duplicate Storage value");
    }
    // The frontend omits the default empty function list for read/write models.
    json::Value emptyFunctions = json::Array{};
    const auto *functionValue = value.getAsObject()->get("functions");
    if (!functionValue)
      functionValue = &emptyFunctions;
    auto *functions = functionValue->getAsArray();
    if (!functions)
      return reportInvalid(path.field("functions"),
                           "expected Storage descriptor array");
    llvm::DenseSet<uint64_t> functionIds;
    auto functionsPath = path.field("functions");
    for (auto function : llvm::enumerate(*functions)) {
      auto functionPath = functionsPath.index(function.index());
      IntentionFunction callback;
      if (!parseFunction(function.value(), callback, functionPath))
        return false;
      if (!functionIds.insert(callback.id).second)
        return reportInvalid(functionPath.field("id"),
                             "duplicate Storage function");
      result.functions.push_back(std::move(callback));
    }
    auto *initial = getField(value, "initial", path);
    if (!initial || !parseInitialState(*initial, result, path.field("initial")))
      return false;
    auto *operations = getArrayField(value, "operations", path);
    if (!operations)
      return false;
    llvm::DenseSet<uint64_t> operationIds;
    auto operationsPath = path.field("operations");
    for (auto operation : llvm::enumerate(*operations)) {
      auto operationPath = operationsPath.index(operation.index());
      IntentionOperation op;
      if (!parseOperation(operation.value(), op, result, functionIds,
                          operation.index(), version, operationPath))
        return false;
      if (!operationIds.insert(op.id).second)
        return reportInvalid(operationPath.field("id"),
                             "invalid Storage operation order");
      result.operations.push_back(std::move(op));
    }
    return validateIntentionIR(result, path);
  }
  bool validateOperation(const IntentionIR &storage,
                         const IntentionOperation &op, json::Path path) {
    auto valueType = [&](uint64_t id) -> const EntryLayout & {
      return storage.values.at(id);
    };
    auto guard = [&] {
      if (valueType(op.guard).type != firrtl::UIntType::get(&context, 1))
        return reportInvalid(path.field("guard"),
                             "Storage guard must be one bit");
      return true;
    };
    auto index = [&] {
      if (!isa<firrtl::UIntType>(valueType(op.index).type) ||
          valueType(op.index).width > 64)
        return reportInvalid(path.field("index"),
                             "Storage index must fit an unsigned word");
      return true;
    };
    if (op.kind == "ReadOp" || op.kind == "ReadFieldOp") {
      if (!index())
        return false;
      if (op.results.size() != 1 ||
          valueType(op.results.front()).type !=
              intentionMember(storage.entry, op.path).type)
        return reportInvalid(path.field("result"),
                             "invalid Storage read result");
      return true;
    }
    if (op.kind == "WriteOp" || op.kind == "WriteFieldOp") {
      if (!guard() || !index())
        return false;
      if (valueType(op.value).type !=
          intentionMember(storage.entry, op.path).type)
        return reportInvalid(path.field("value"),
                             "invalid Storage write value");
      return true;
    }
    auto &function =
        *llvm::find_if(storage.functions, [&](const auto &function) {
          return function.id == op.function;
        });
    bool fieldCallback =
        op.kind == "UpdateFieldOp" || op.kind == "ForeachFieldOp";
    auto inputType =
        intentionMember(storage.entry, fieldCallback ? op.path : "").type;
    if (function.inputs.size() != op.parameters.size() + 1 ||
        function.inputs.empty() || function.inputs.front().type != inputType)
      return reportInvalid(path, "invalid Storage callback signature");
    auto paramsPath = path.field("params");
    for (auto parameter : llvm::enumerate(op.parameters))
      if (function.inputs[parameter.index() + 1].type !=
          valueType(parameter.value()).type)
        return reportInvalid(paramsPath.index(parameter.index()),
                             "invalid Storage callback parameter");
    if (op.kind == "UpdateOp" || op.kind == "UpdateFieldOp") {
      if (!guard())
        return false;
      if (function.output.type != inputType)
        return reportInvalid(path, "invalid Storage update result");
      return true;
    }
    if (op.kind == "CamWriteOp") {
      if (!guard())
        return false;
      if (function.output.type != firrtl::UIntType::get(&context, 1) ||
          valueType(op.value).type !=
              intentionMember(storage.entry, op.path).type)
        return reportInvalid(path, "invalid Storage CAM write");
      return true;
    }
    unsigned count = storage.entries;
    if (op.kind == "CamQueryOp") {
      if (function.output.type != firrtl::UIntType::get(&context, 1))
        return reportInvalid(path, "invalid Storage predicate result");
      if (op.query == "AnyMatch")
        count = 1;
      if (op.query == "ReadMatches")
        count = op.maxHits * 2;
    }
    auto resultsPath = path.field("results");
    if (op.results.size() != count)
      return reportInvalid(resultsPath, "invalid Storage query result count");
    for (auto result : llvm::enumerate(op.results)) {
      if (op.kind == "ForeachFieldOp" &&
          valueType(result.value()).type != function.output.type)
        return reportInvalid(resultsPath.index(result.index()),
                             "invalid Storage field callback result type");
      auto expected = function.output.width;
      if (op.kind == "CamQueryOp") {
        if (op.query == "ReadMatches")
          expected = result.index() % 2 ? 1 : storage.entry.width;
        else
          expected =
              op.query == "HitIndices" ? Log2_64(storage.entries) + 1 : 1;
      }
      if (valueType(result.value()).width != expected)
        return reportInvalid(resultsPath.index(result.index()),
                             "invalid Storage query result width");
    }
    return true;
  }
  bool validateIntentionIR(const IntentionIR &storage, json::Path path) {
    llvm::DenseSet<uint64_t> results;
    auto operationsPath = path.field("operations");
    for (auto operation : llvm::enumerate(storage.operations)) {
      auto operationPath = operationsPath.index(operation.index());
      if (!validateOperation(storage, operation.value(), operationPath))
        return false;
      for (auto id : operation.value().results)
        if (!results.insert(id).second)
          return reportInvalid(operationPath,
                               "multiply defined Storage result");
    }
    return true;
  }
};
} // namespace

Expected<std::vector<IntentionIR>> circt::ExportCpp::importIntentionJson(
    const json::Value &input, MLIRContext &context, IntentionImporter import) {
  Reader reader(context, import);
  json::Path::Root root;
  json::Path path(root);
  std::vector<IntentionIR> result;
  llvm::DenseSet<uint64_t> ids;
  auto add = [&](const json::Value &value, json::Path path) {
    IntentionIR descriptor;
    if (!reader.parseIntentionIR(value, descriptor, path))
      return false;
    if (!ids.insert(descriptor.id).second)
      return reportInvalid(path.field("id"), "duplicate Storage identity");
    result.push_back(std::move(descriptor));
    return true;
  };
  if (auto *array = input.getAsArray()) {
    for (auto value : llvm::enumerate(*array))
      if (!add(value.value(), path.index(value.index())))
        return root.getError();
  } else if (!add(input, path))
    return root.getError();
  std::map<uint64_t, const IntentionFunction *> functions;
  for (auto storage : llvm::enumerate(result)) {
    auto storagePath = input.getAsArray() ? path.index(storage.index()) : path;
    auto functionsPath = storagePath.field("functions");
    for (auto function : llvm::enumerate(storage.value().functions)) {
      auto &callback = function.value();
      auto inserted = functions.emplace(callback.id, &callback);
      if (inserted.second)
        continue;
      const auto &previous = *inserted.first->second;
      bool compatible = previous.module == callback.module &&
                        previous.output.type == callback.output.type &&
                        previous.inputs.size() == callback.inputs.size();
      if (compatible)
        for (auto pair : llvm::zip(previous.inputs, callback.inputs))
          compatible &= std::get<0>(pair).type == std::get<1>(pair).type;
      if (!compatible || !OperationEquivalence::isEquivalentTo(
                             *previous.ir, *callback.ir,
                             OperationEquivalence::IgnoreLocations)) {
        functionsPath.index(function.index())
            .report("conflicting global Storage function");
        return root.getError();
      }
    }
  }
  llvm::sort(result, [](auto &a, auto &b) { return a.id < b.id; });
  return result;
}
EntryField circt::ExportCpp::intentionMember(const EntryLayout &shape,
                                             StringRef path) {
  auto field = shape.member(path);
  assert(field && "validated Storage field");
  return *field;
}
