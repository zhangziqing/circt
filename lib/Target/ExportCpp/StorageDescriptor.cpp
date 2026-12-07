// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "StorageProgram.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MathExtras.h"
#include <limits>
#include <set>

using namespace llvm;
using namespace circt::ExportCpp;
namespace {
// Decode the existing versioned capture format. Missing or invalid input never
// reaches emission; callbacks remain original FIRRTL rather than expressions in
// a second language. Decimal reset strings are retained without host rounding.
class Reader {
public:
  std::string error;
  void require(bool valid, StringRef message) {
    if (!valid && error.empty())
      error = message.str();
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
    std::string result;
    for (auto &step : array(value)) {
      auto kind = tag(step);
      if (kind == "BundleField")
        result += "." + text(get(step, "name"));
      else if (kind == "VecElement")
        result += "[" + std::to_string(number(get(step, "index"))) + "]";
      else
        require(false, "unknown Storage field step");
    }
    return result;
  }
  StorageShape shape(const json::Value &value) {
    StorageShape result;
    auto kind = tag(value);
    if (kind == "UIntType" || kind == "SIntType") {
      auto width = number(get(value, "width"));
      require(width > 0 && width <= std::numeric_limits<int>::max(),
              "invalid Storage width");
      result.width = width;
      result.type = (kind == "UIntType" ? "UInt<" : "SInt<") +
                    std::to_string(width) + ">";
      result.members.push_back({"", result.type, 0, result.width, true});
    } else if (kind == "BundleType" || kind == "VecType") {
      std::vector<std::pair<std::string, StorageShape>> children;
      if (kind == "BundleType") {
        std::set<std::string> names;
        for (auto &field : array(get(value, "fields"))) {
          auto &pair = array(field);
          require(pair.size() == 2, "invalid Storage bundle field");
          if (pair.size() != 2)
            continue;
          auto name = text(pair[0]);
          require(!name.empty() && names.insert(name).second,
                  "duplicate or empty Storage field");
          children.emplace_back("." + name, shape(pair[1]));
        }
        result.type = "{ ";
        for (auto it = children.rbegin(); it != children.rend(); ++it) {
          if (it != children.rbegin())
            result.type += ", ";
          result.type +=
              StringRef(it->first).drop_front().str() + " : " + it->second.type;
        }
        result.type += " }";
      } else {
        auto count = number(get(value, "size"));
        require(count > 0 && count <= std::numeric_limits<int>::max(),
                "invalid Storage vector size");
        auto child = shape(get(value, "element"));
        require(child.width && count * uint64_t(child.width) <=
                                   std::numeric_limits<int>::max(),
                "Storage aggregate width overflow");
        if (!error.empty())
          return result;
        for (unsigned i = 0; i < count; ++i)
          children.emplace_back("[" + std::to_string(i) + "]", child);
        result.type = child.type + "[" + std::to_string(count) + "]";
      }
      require(!children.empty(), "empty Storage aggregate");
      for (auto &child : children) {
        for (auto member : child.second.members) {
          member.path = child.first + member.path;
          member.offset += result.width;
          result.members.push_back(std::move(member));
        }
        require(uint64_t(result.width) + child.second.width <=
                    std::numeric_limits<int>::max(),
                "Storage aggregate width overflow");
        result.width += child.second.width;
      }
      result.members.push_back({"", result.type, 0, result.width, false});
    } else
      require(false, "unsupported Storage logical type");
    return result;
  }
  StorageShape layout(const json::Value &value) {
    auto result = shape(get(value, "shape"));
    require(number(get(value, "totalWidth")) == result.width &&
                text(get(value, "packing")) == "chisel-asUInt-lsb-first-v1",
            "inconsistent Storage layout");
    auto &leaves = array(get(value, "leaves"));
    unsigned index = 0;
    for (auto &member : result.members)
      if (member.leaf) {
        require(index < leaves.size(), "missing Storage logical leaf");
        if (index >= leaves.size())
          break;
        auto &leaf = leaves[index++];
        require(path(get(leaf, "path")) == member.path &&
                    number(get(leaf, "offset")) == member.offset &&
                    number(get(leaf, "width")) == member.width,
                "inconsistent Storage logical leaf");
        require(
            get(leaf, "signed").getAsBoolean() ==
                std::optional<bool>(StringRef(member.type).starts_with("SInt")),
            "inconsistent Storage signedness");
      }
    require(index == leaves.size(), "unexpected Storage logical leaf");
    return result;
  }
  std::vector<uint64_t> operands(const json::Value &value, bool wrapped) {
    std::vector<uint64_t> result;
    for (auto &operand : array(value))
      result.push_back(id(wrapped ? get(operand, "value") : operand));
    return result;
  }
  StorageDescriptor descriptor(const json::Value &value) {
    StorageDescriptor result;
    auto version = number(get(value, "schemaVersion"));
    require(version == 6 || version == 7 || version == 8,
            "unsupported Storage descriptor schema");
    result.id = id(get(value, "id"));
    auto entries = number(get(value, "entries"));
    require(entries > 0 && entries <= std::numeric_limits<int>::max(),
            "invalid Storage capacity");
    result.entries = entries;
    result.entry = layout(get(value, "entry"));
    require(get(get(value, "reset"), "synchronous").getAsBoolean() ==
                    std::optional<bool>(true) &&
                get(get(value, "reset"), "activeHigh").getAsBoolean() ==
                    std::optional<bool>(true),
            "Storage requires clock-sampled active-high reset");
    for (auto &item : array(get(value, "values")))
      require(
          result.values.emplace(id(get(item, "id")), shape(get(item, "tpe")))
              .second,
          "duplicate Storage value");
    std::set<uint64_t> functions;
    // Scala's serializer omits the default empty function list.
    const json::Value emptyFunctions(json::Array{});
    auto *object = value.getAsObject();
    auto *functionList = object ? object->get("functions") : nullptr;
    for (auto &item : array(functionList ? *functionList : emptyFunctions)) {
      StorageFunction f;
      f.id = id(get(item, "id"));
      f.module = text(get(item, "module"));
      f.body = text(get(item, "chirrtl"));
      const bool identifier =
          !f.module.empty() &&
          (isAlpha(f.module.front()) || f.module.front() == '_') &&
          llvm::all_of(f.module, [](char c) { return isAlnum(c) || c == '_'; });
      require(functions.insert(f.id).second && identifier && !f.body.empty(),
              "invalid Storage function");
      for (auto &input : array(get(item, "inputs")))
        f.inputs.push_back(layout(input));
      f.output = layout(get(item, "output"));
      result.functions.push_back(std::move(f));
    }
    auto &initial = get(value, "initial");
    auto initialKind = tag(initial);
    if (initialKind == "FieldInitialState") {
      auto &entries = array(get(initial, "fields"));
      require(entries.size() == result.entries,
              "invalid Storage reset capacity");
      unsigned index = 0;
      for (auto &entry : entries) {
        std::set<std::string> paths;
        for (auto &field : array(entry)) {
          auto selected = path(get(field, "path"));
          auto found = llvm::find_if(result.entry.members, [&](auto &m) {
            return m.path == selected && m.leaf;
          });
          require(found != result.entry.members.end() &&
                      paths.insert(selected).second,
                  "invalid Storage reset field");
          if (found != result.entry.members.end()) {
            auto decimal = text(get(field, "value"));
            APInt bits;
            require(
                !decimal.empty() &&
                    llvm::all_of(decimal, [](char c) { return isDigit(c); }) &&
                    !StringRef(decimal).getAsInteger(10, bits) &&
                    bits.getActiveBits() <= found->width,
                "Storage reset value exceeds its field width");
            result.resets.push_back({index, *found, decimal});
          }
        }
        ++index;
      }
    } else
      require(initialKind == "UnspecifiedInitialState",
              "invalid Storage initialization");
    std::set<uint64_t> operations;
    unsigned ordinal = 0;
    for (auto &item : array(get(value, "operations"))) {
      StorageOperation op;
      op.id = id(get(item, "id"));
      op.kind = tag(item);
      require(number(get(item, "ordinal")) == ordinal++ &&
                  operations.insert(op.id).second,
              "invalid Storage operation order");
      auto operand = [&](StringRef name) {
        auto valueId = id(get(get(item, name), "value"));
        require(result.values.count(valueId), "unresolved Storage operand");
        return valueId;
      };
      if (op.kind == "ReadOp" || op.kind == "ReadFieldOp") {
        op.index = operand("index");
        op.results.push_back(id(get(item, "result")));
        if (op.kind == "ReadFieldOp") {
          op.path = path(get(item, "fieldPath"));
          require(!op.path.empty(), "field reads must select a member");
        }
      } else if (op.kind == "WriteOp" || op.kind == "WriteFieldOp") {
        op.guard = operand("guard");
        op.index = operand("index");
        op.value = operand("value");
        if (op.kind == "WriteFieldOp")
          op.path = path(get(item, "fieldPath"));
      } else if (op.kind == "UpdateOp" || op.kind == "UpdateFieldOp" ||
                 op.kind == "ForeachOp") {
        op.function = id(get(item, "transform"));
        if (version >= 7)
          op.parameters = operands(get(item, "params"), true);
        if (op.kind == "UpdateOp" || op.kind == "UpdateFieldOp")
          op.guard = operand("guard");
        else
          op.results = operands(get(item, "results"), false);
        if (op.kind == "UpdateFieldOp") {
          require(version >= 8, "field updates require Storage schema 8");
          op.readPath = path(get(item, "readFieldPath"));
          op.path = path(get(item, "writeFieldPath"));
          require(!op.path.empty(), "field updates must write a member");
          require(llvm::any_of(
                      result.entry.members,
                      [&](auto &member) { return member.path == op.readPath; }),
                  "invalid Storage update read domain");
        }
      } else if (op.kind == "CamQueryOp" || op.kind == "CamWriteOp") {
        op.function = id(get(item, "predicate"));
        op.parameters = operands(get(item, "params"), true);
        if (op.kind == "CamWriteOp") {
          op.guard = operand("guard");
          op.value = operand("value");
          auto &selected = array(get(item, "fieldPath"));
          require(selected.size() <= 1, "invalid optional Storage field");
          if (!selected.empty())
            op.path = path(selected.front());
        } else {
          auto &query = get(item, "query");
          op.query = tag(query);
          if (op.query == "ReadMatches")
            op.maxHits = number(get(query, "maxHits"));
          op.results = operands(get(item, "results"), false);
          require(op.query == "AnyMatch" || op.query == "HitVector" ||
                      op.query == "HitIndices" ||
                      (op.query == "ReadMatches" && op.maxHits > 0 &&
                       op.maxHits <= result.entries),
                  "invalid Storage query");
        }
      } else
        require(false, "unknown Storage operation");
      for (auto id : op.parameters)
        require(result.values.count(id), "unresolved Storage parameter");
      for (auto id : op.results)
        require(result.values.count(id), "unresolved Storage result");
      if (op.kind != "ReadOp" && op.kind != "ReadFieldOp" &&
          op.kind != "WriteOp" && op.kind != "WriteFieldOp")
        require(functions.count(op.function), "unresolved Storage function");
      if (!op.path.empty())
        require(llvm::any_of(result.entry.members,
                             [&](auto &m) { return m.path == op.path; }),
                "invalid Storage field selection");
      result.operations.push_back(std::move(op));
    }
    if (error.empty())
      validate(result);
    return result;
  }
  void validate(const StorageDescriptor &storage) {
    std::set<uint64_t> results;
    for (auto &op : storage.operations) {
      auto valueType = [&](uint64_t id) -> const StorageShape & {
        return storage.values.at(id);
      };
      auto guard = [&] {
        require(valueType(op.guard).type == "UInt<1>",
                "Storage guard must be one bit");
      };
      auto index = [&] {
        require(StringRef(valueType(op.index).type).starts_with("UInt<") &&
                    valueType(op.index).width <= 64,
                "Storage index must fit an unsigned word");
      };
      auto &member = storageMember(storage.entry, op.path);
      if (op.kind == "ReadOp" || op.kind == "ReadFieldOp") {
        index();
        require(op.results.size() == 1 &&
                    valueType(op.results.front()).type == member.type,
                "invalid Storage read result");
      } else if (op.kind == "WriteOp" || op.kind == "WriteFieldOp") {
        guard();
        index();
        require(valueType(op.value).type == member.type,
                "invalid Storage write value");
      } else {
        auto f = llvm::find_if(storage.functions,
                               [&](auto &f) { return f.id == op.function; });
        require(f->inputs.size() == op.parameters.size() + 1 &&
                    !f->inputs.empty() &&
                    f->inputs.front().type ==
                        (op.kind == "UpdateFieldOp"
                             ? storageMember(storage.entry, op.readPath).type
                             : storage.entry.type),
                "invalid Storage callback signature");
        if (f->inputs.size() == op.parameters.size() + 1)
          for (unsigned i = 0; i < op.parameters.size(); ++i)
            require(f->inputs[i + 1].type == valueType(op.parameters[i]).type,
                    "invalid Storage callback parameter");
        if (op.kind == "UpdateOp" || op.kind == "UpdateFieldOp") {
          guard();
          require(f->output.type == member.type,
                  "invalid Storage update result");
        } else if (op.kind == "CamWriteOp") {
          guard();
          require(f->output.type == "UInt<1>" &&
                      valueType(op.value).type == member.type,
                  "invalid Storage CAM write");
        } else {
          unsigned count = storage.entries;
          if (op.kind == "CamQueryOp") {
            require(f->output.type == "UInt<1>",
                    "invalid Storage predicate result");
            if (op.query == "AnyMatch")
              count = 1;
            if (op.query == "ReadMatches")
              count = op.maxHits * 2;
          }
          require(op.results.size() == count,
                  "invalid Storage query result count");
          for (unsigned i = 0; i < op.results.size(); ++i) {
            auto expected = f->output.width;
            if (op.kind == "CamQueryOp") {
              if (op.query == "ReadMatches")
                expected = i % 2 ? 1 : storage.entry.width;
              else
                expected =
                    op.query == "HitIndices" ? Log2_64(storage.entries) + 1 : 1;
            }
            require(valueType(op.results[i]).width == expected,
                    "invalid Storage query result width");
          }
        }
      }
      for (auto id : op.results)
        require(results.insert(id).second, "multiply defined Storage result");
    }
  }
};
} // namespace

Expected<std::vector<StorageDescriptor>>
circt::ExportCpp::parseStorageDescriptors(const json::Value &input) {
  Reader reader;
  std::vector<StorageDescriptor> result;
  std::set<uint64_t> ids;
  auto add = [&](const json::Value &value) {
    auto descriptor = reader.descriptor(value);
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
  llvm::sort(result, [](auto &a, auto &b) { return a.id < b.id; });
  return result;
}
const StorageMember &circt::ExportCpp::storageMember(const StorageShape &shape,
                                                     StringRef path) {
  auto found =
      llvm::find_if(shape.members, [&](auto &m) { return m.path == path; });
  assert(found != shape.members.end() && "validated Storage field");
  return *found;
}
