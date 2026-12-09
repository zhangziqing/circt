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
            return reportInvalid(
                path.field("params"),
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
