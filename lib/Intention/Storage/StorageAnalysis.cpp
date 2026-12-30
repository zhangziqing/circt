//===- StorageAnalysis.cpp - Storage schema, model, and layout analysis ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Storage/StorageInternals.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/Intention/StorageOps.h"
#include "circt/Target/ExportCpp.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/TypeSwitch.h"
#include <algorithm>
#include <optional>

using namespace circt;
using namespace circt::intention;
using namespace mlir;
namespace {
using Range = std::pair<unsigned, unsigned>;
std::optional<Range> selection(Value value, Value root) {
  if (value == root)
    return Range{
        0, *firrtl::getBitWidth(cast<firrtl::FIRRTLBaseType>(root.getType()))};
  auto *op = value.getDefiningOp();
  if (!op)
    return std::nullopt;
  if (auto sub = dyn_cast<firrtl::SubfieldOp>(op)) {
    auto parent = selection(op->getOperand(0), root);
    if (!parent)
      return std::nullopt;
    auto bundle = cast<firrtl::BundleType>(op->getOperand(0).getType());
    unsigned offset = parent->first;
    for (unsigned i = bundle.getNumElements(); i-- > sub.getFieldIndex() + 1;)
      offset += *firrtl::getBitWidth(bundle.getElement(i).type);
    return Range{offset, *firrtl::getBitWidth(
                             cast<firrtl::FIRRTLBaseType>(value.getType()))};
  }
  if (auto sub = dyn_cast<firrtl::SubindexOp>(op)) {
    auto parent = selection(op->getOperand(0), root);
    if (!parent)
      return std::nullopt;
    auto width =
        *firrtl::getBitWidth(cast<firrtl::FIRRTLBaseType>(value.getType()));
    return Range{parent->first + sub.getIndex() * width, width};
  }
  auto name = op->getName().getStringRef();
  if (name == "firrtl.node" || name == "firrtl.asUInt" ||
      name == "firrtl.asSInt")
    return selection(op->getOperand(0), root);
  if (auto bits = dyn_cast<firrtl::BitsPrimOp>(op)) {
    auto parent = selection(op->getOperand(0), root);
    if (parent)
      return Range{parent->first + bits.getLo(),
                   bits.getHi() - bits.getLo() + 1};
  }
  return std::nullopt;
}
Value aggregateRoot(Value value) {
  while (auto *op = value.getDefiningOp()) {
    if (!isa<firrtl::SubfieldOp, firrtl::SubindexOp>(op))
      break;
    value = op->getOperand(0);
  }
  return value;
}
} // namespace

namespace {
void analyzeFunction(firrtl::FModuleOp function, StorageAnalysis &analysis,
                     unsigned &site, bool writeback, bool fieldWrite,
                     unsigned inputOffset = 0) {
  auto entry = function.getBodyBlock()->getArgument(0);
  unsigned bulk = site++;
  function.walk([&](Operation *op) {
    unsigned current = site++;
    auto mark = [&](std::optional<Range> range, bool write, bool compute,
                    unsigned at) {
      if (!range)
        return;
      range->first += inputOffset;
      for (auto field : llvm::enumerate(analysis.entry.fields))
        if (field.value().offset < range->first + range->second &&
            range->first < field.value().offset + field.value().width) {
          auto &access = analysis.accesses[field.index()];
          (write ? access.writes : access.reads).insert(at);
          if (compute)
            access.computes.insert(current);
        }
    };
    if (auto connect = dyn_cast<firrtl::FConnectLike>(op)) {
      auto source = selection(connect.getSrc(), entry);
      // StorageWrite_ modules encode a field-write operation, whose identity
      // default only describes preserved fields. Actual update callbacks keep
      // their complete ordered writeback, including identity fields.
      if (fieldWrite && source)
        return;
      mark(source, false, false, bulk);
      auto root = aggregateRoot(connect.getDest());
      if (writeback && root != entry && root.getType() == analysis.entry.type &&
          !(fieldWrite && source))
        mark(selection(connect.getDest(), root), true, false, bulk);
      return;
    }
    auto name = op->getName().getStringRef();
    if (name == "firrtl.subaccess") {
      auto range = selection(op->getOperand(0), entry);
      if (!range)
        range = selection(entry, entry);
      range->first += inputOffset;
      for (auto field : llvm::enumerate(analysis.entry.fields))
        if ((field.value().offset < range->first + range->second &&
             range->first < field.value().offset + field.value().width))
          analysis.accesses[field.index()].uncertain = true;
    }
    if (isa<firrtl::SubfieldOp, firrtl::SubindexOp>(op) ||
        name == "firrtl.node" || name == "firrtl.asUInt" ||
        name == "firrtl.asSInt")
      return;
    bool copy = name == "firrtl.cat";
    for (Value operand : op->getOperands())
      mark(selection(operand, entry), false, !copy, copy ? bulk : current);
  });
}
} // namespace

FailureOr<StorageAnalysis>
circt::intention::analyzeStorage(ModuleOp module) {
  auto circuits = module.getOps<firrtl::CircuitOp>();
  if (!llvm::hasSingleElement(circuits)) {
    module.emitError("C++ layout requires one Storage context circuit");
    return failure();
  }
  auto circuit = *circuits.begin();
  auto modules = circuit.getOps<firrtl::FModuleOp>();
  if (modules.empty() || (*modules.begin()).getNumPorts() == 0) {
    module.emitError("C++ layout requires a typed Entry input");
    return failure();
  }
  StorageAnalysis analysis;
  auto first = *modules.begin();
  auto schema =
      EntryLayout::get(first.getBodyBlock()->getArgument(0).getType());
  analysis.name = first.getName().str();
  if (failed(schema)) {
    first.emitError(
        "C++ layout requires nonempty passive fields with known widths");
    return failure();
  }
  analysis.entry = std::move(*schema);
  analysis.accesses.resize(analysis.entry.fields.size());
  unsigned site = 0;
  for (auto function : modules) {
    if (!function.getNumPorts())
      continue;
    auto entry = function.getBodyBlock()->getArgument(0);
    if (entry.getType() != analysis.entry.type) {
      function.emitError("Storage functions must share one Entry type");
      return failure();
    }
    analyzeFunction(function, analysis, site,
                    !function.getName().startswith("StorageRead_"),
                    function.getName().startswith("StorageWrite_"));
  }
  return analysis;
}

// Static costs describe IR sites rather than measured execution frequencies.
int64_t circt::intention::storageGroupCost(llvm::ArrayRef<unsigned> group,
                                           const StorageAnalysis &analysis) {
  constexpr int loadCost = 8, storeCost = 8, extractCost = 2, rmwCost = 5;
  std::set<unsigned> reads, writes;
  unsigned width = 0, accesses = 0;
  for (auto i : group) {
    width += analysis.entry.fields[i].width;
    const auto &access = analysis.accesses[i];
    reads.insert(access.reads.begin(), access.reads.end());
    writes.insert(access.writes.begin(), access.writes.end());
    accesses += access.computes.size();
  }
  unsigned words = (width + 63) / 64;
  int64_t result =
      (reads.size() * loadCost + writes.size() * storeCost) * words;
  if (group.size() > 1) {
    result += accesses * extractCost;
    for (unsigned write : writes)
      if (llvm::any_of(group, [&](unsigned i) {
            return !analysis.accesses[i].writes.count(write);
          }))
        result += rmwCost * words;
  }
  // Copying current/next includes the physical scalar's allocated bytes.
  result += width <= 8 ? 1 : width <= 16 ? 2 : width <= 32 ? 4 : words * 8;
  return result;
}

PredicateAnalysis::PredicateAnalysis(Value entry, const EntryLayout &schema)
    : entry(entry) {
  for (const auto &field : schema.fields)
    if (field.width == 1)
      eligibleBits.insert(field.offset);
}
bool PredicateAnalysis::dependsOnEntry(Value value) {
  if (value == entry)
    return true;
  if (auto found = dependencies.find(value); found != dependencies.end())
    return found->second;
  bool depends = false;
  if (auto *op = value.getDefiningOp())
    for (Value operand : op->getOperands())
      depends |= dependsOnEntry(operand);
  dependencies[value] = depends;
  return depends;
}
std::optional<unsigned> PredicateAnalysis::entryBit(Value value, unsigned bit) {
  if (value == entry)
    return bit;
  auto *op = value.getDefiningOp();
  if (!op)
    return std::nullopt;
  if (op->getName().getStringRef() == "comb.extract")
    return entryBit(op->getOperand(0),
                    bit + op->getAttrOfType<IntegerAttr>("lowBit").getInt());
  if (op->getName().getStringRef() == "comb.concat") {
    for (Value operand : llvm::reverse(op->getOperands())) {
      unsigned width = cast<IntegerType>(operand.getType()).getWidth();
      if (bit < width)
        return entryBit(operand, bit);
      bit -= width;
    }
  }
  return std::nullopt;
}
bool PredicateAnalysis::representable(Value value) {
  if (!value.getType().isInteger(1))
    return false;
  if (!dependsOnEntry(value))
    return true;
  if (auto bit = entryBit(value))
    return eligibleBits.count(*bit);
  auto *op = value.getDefiningOp();
  if (!op)
    return false;
  auto name = op->getName().getStringRef();
  if (name != "comb.and" && name != "comb.or" && name != "comb.xor" &&
      name != "comb.mux")
    return false;
  return llvm::all_of(op->getOperands(),
                      [&](Value v) { return representable(v); });
}
void PredicateAnalysis::collect(Value value) {
  if (representable(value)) {
    factors.push_back(value);
    return;
  }
  auto *op = value.getDefiningOp();
  if (op && op->getName().getStringRef() == "comb.and")
    for (Value operand : op->getOperands())
      collect(operand);
}

FailureOr<StorageAnalysis>
circt::intention::analyzeStorage(const StorageModel &storage) {
  StorageAnalysis analysis;
  analysis.entry = storage.entry;
  analysis.name = "Storage_" + std::to_string(storage.id);
  analysis.accesses.resize(analysis.entry.fields.size());
  unsigned site = 0;
  auto mark = [&](StringRef path, bool write) {
    auto field = storageMember(storage.entry, path);
    unsigned at = site++;
    for (auto slice : analysis.entry.slices(field.offset, field.width)) {
      auto &access = analysis.accesses[slice.field];
      (write ? access.writes : access.reads).insert(at);
    }
  };
  for (const auto &op : storage.operations) {
    if (op.kind == StorageOpKind::Read || op.kind == StorageOpKind::ReadField)
      mark(op.path, false);
    if (op.kind == StorageOpKind::Write ||
        op.kind == StorageOpKind::WriteField ||
        op.kind == StorageOpKind::CamWrite)
      mark(op.path, true);
    if (op.kind == StorageOpKind::Update ||
        op.kind == StorageOpKind::UpdateField)
      mark(op.path, true);
  }
  for (const auto &reset : storage.resets)
    mark(reset.field.path, true);
  for (const auto &function : storage.functions) {
    auto circuit = *(*function.ir).getOps<firrtl::CircuitOp>().begin();
    auto module = *circuit.getOps<firrtl::FModuleOp>().begin();
    std::set<unsigned> offsets;
    for (const auto &op : storage.operations) {
      if (op.kind == StorageOpKind::Read ||
          op.kind == StorageOpKind::ReadField ||
          op.kind == StorageOpKind::Write ||
          op.kind == StorageOpKind::WriteField || op.function != function.id)
        continue;
      auto field = storageMember(
          storage.entry,
          op.kind == StorageOpKind::UpdateField ||
                  op.kind == StorageOpKind::ForeachField
              ? op.path
              : "");
      offsets.insert(field.offset);
    }
    if (offsets.empty()) {
      if (module.getPortType(0) != analysis.entry.type) {
        module.emitError("unused Storage function must accept the Entry type");
        return failure();
      }
      offsets.insert(0);
    }
    for (unsigned offset : offsets)
      analyzeFunction(module, analysis, site, false, false, offset);
  }
  return analysis;
}

PhysicalLayout
circt::intention::planStoragePhysicalLayout(const StorageAnalysis &analysis) {
  using Group = llvm::SmallVector<unsigned>;
  llvm::SmallVector<Group> groups;
  for (unsigned i = 0; i < analysis.entry.fields.size(); ++i)
    groups.push_back({i});
  for (;;) {
    int64_t gain = 0;
    unsigned selected = 0;
    for (unsigned i = 0; i + 1 < groups.size(); ++i) {
      Group merged = groups[i];
      merged.append(groups[i + 1]);
      unsigned width = 0;
      bool eligible = true;
      for (unsigned f : merged) {
        const auto &field = analysis.entry.fields[f];
        width += field.width;
        const auto &access = analysis.accesses[f];
        eligible &= field.width != 1 && !access.uncertain &&
                    (!access.reads.empty() || !access.writes.empty());
      }
      if (!eligible || width > 128)
        continue;
      auto improvement = storageGroupCost(groups[i], analysis) +
                         storageGroupCost(groups[i + 1], analysis) -
                         storageGroupCost(merged, analysis);
      if (improvement > gain) {
        gain = improvement;
        selected = i;
      }
    }
    if (!gain)
      break;
    groups[selected].append(groups[selected + 1]);
    groups.erase(groups.begin() + selected + 1);
  }
  PhysicalLayout plan;
  plan.groupOf.resize(analysis.entry.fields.size());
  plan.shifts.resize(analysis.entry.fields.size());
  for (auto group : llvm::enumerate(groups)) {
    unsigned width = 0;
    for (unsigned field : group.value()) {
      plan.groupOf[field] = group.index();
      plan.shifts[field] = width;
      width += analysis.entry.fields[field].width;
    }
    plan.groups.push_back(
        {group.value(), width, storageGroupCost(group.value(), analysis)});
  }
  return plan;
}

namespace {
LogicalResult collectFields(firrtl::FIRRTLBaseType type, std::string path,
                            llvm::SmallVector<unsigned> indices,
                            EntryLayout &schema) {
  if (auto bundle = dyn_cast<firrtl::BundleType>(type)) {
    for (unsigned i = bundle.getNumElements(); i-- > 0;) {
      auto field = bundle.getElement(i);
      auto child = indices;
      child.push_back(i);
      if (field.isFlip ||
          failed(collectFields(field.type,
                               path + "." + field.name.getValue().str(),
                               std::move(child), schema)))
        return failure();
    }
    return success(!bundle.getElements().empty());
  }
  if (auto vector = dyn_cast<firrtl::FVectorType>(type)) {
    for (unsigned i = 0; i < vector.getNumElements(); ++i) {
      auto child = indices;
      child.push_back(i);
      if (failed(collectFields(vector.getElementType(),
                               path + "[" + std::to_string(i) + "]",
                               std::move(child), schema)))
        return failure();
    }
    return success(vector.getNumElements() != 0);
  }
  if (!isa<firrtl::UIntType, firrtl::SIntType>(type))
    return failure();
  auto width = type.getBitWidthOrSentinel();
  if (width < 1)
    return failure();
  schema.fields.push_back({std::move(path), type, schema.width, unsigned(width),
                           std::move(indices)});
  schema.width += width;
  return success();
}

Value unpackEntry(OpBuilder &builder, Location loc, Type type, Value packed,
                  const EntryLayout &schema, unsigned &nextField) {
  if (auto bundle = dyn_cast<firrtl::BundleType>(type)) {
    SmallVector<Value> fields(bundle.getNumElements());
    for (unsigned i = bundle.getNumElements(); i-- > 0;)
      fields[i] = unpackEntry(builder, loc, bundle.getElement(i).type, packed,
                              schema, nextField);
    return builder.create<firrtl::BundleCreateOp>(loc, bundle, fields);
  }
  if (auto vector = dyn_cast<firrtl::FVectorType>(type)) {
    SmallVector<Value> elements;
    for (unsigned i = 0; i < vector.getNumElements(); ++i)
      elements.push_back(unpackEntry(builder, loc, vector.getElementType(),
                                     packed, schema, nextField));
    return builder.create<firrtl::VectorCreateOp>(loc, vector, elements);
  }
  const auto &field = schema.fields[nextField++];
  Value bits = builder.create<firrtl::BitsPrimOp>(
      loc, packed, field.offset + field.width - 1, field.offset);
  if (isa<firrtl::SIntType>(type))
    bits = builder.create<firrtl::AsSIntPrimOp>(loc, bits);
  return bits;
}
} // namespace

FailureOr<EntryLayout> EntryLayout::get(Type type) {
  EntryLayout schema;
  schema.type = dyn_cast<firrtl::FIRRTLBaseType>(type);
  if (!schema.type || failed(collectFields(schema.type, "", {}, schema)))
    return failure();
  return schema;
}

llvm::SmallVector<EntrySlice> EntryLayout::slices(unsigned offset,
                                                  unsigned width) const {
  llvm::SmallVector<EntrySlice> result;
  for (auto field : llvm::enumerate(fields)) {
    unsigned low = std::max(offset, field.value().offset);
    unsigned high =
        std::min(offset + width, field.value().offset + field.value().width);
    if (low < high)
      result.push_back({unsigned(field.index()), low - field.value().offset,
                        high - low, low - offset});
  }
  return result;
}

FailureOr<EntryLayout> circt::intention::getStorageEntry(ModuleOp module) {
  auto type = module->getAttrOfType<TypeAttr>("cpp.entry_type");
  if (!type)
    return EntryLayout{};
  auto schema = EntryLayout::get(type.getValue());
  if (failed(schema))
    return module.emitError("invalid preserved C++ Entry type");
  return schema;
}

LogicalResult circt::intention::prepareStorageEntryImpl(ModuleOp module) {
  auto circuits = module.getOps<firrtl::CircuitOp>();
  if (circuits.empty())
    return success();
  if (!llvm::hasSingleElement(circuits))
    return module.emitError("C++ Entry capture requires one FIRRTL circuit");
  auto functions = (*circuits.begin()).getOps<firrtl::FModuleOp>();
  if (!llvm::hasSingleElement(functions))
    return module.emitError("C++ Entry capture requires one FIRRTL module");
  auto function = *functions.begin();
  if (function.getNumPorts() == 0 ||
      function.getPortDirection(0) != firrtl::Direction::In)
    return success();
  auto entry = function.getBodyBlock()->getArgument(0);
  if (!isa<firrtl::UIntType, firrtl::SIntType, firrtl::BundleType,
           firrtl::FVectorType>(entry.getType()))
    return success(); // Let the ordinary exporter diagnose unsupported ports.
  if (auto integer = dyn_cast<firrtl::IntType>(entry.getType()))
    if (integer.getWidthOrSentinel() < 1)
      return success();
  auto schema = EntryLayout::get(entry.getType());
  if (failed(schema))
    return function.emitError(
        "C++ Entry requires nonempty passive integer fields with known widths");
  auto original = schema->type;
  if (schema->width < 1)
    return function.emitError("C++ Entry must have a positive known width");
  module->setAttr("cpp.entry_type", TypeAttr::get(original));
  auto packed = firrtl::UIntType::get(module.getContext(), schema->width);
  if (original == packed)
    return success();
  SmallVector<Attribute> types(function.getPortTypes());
  types[0] = TypeAttr::get(packed);
  function->setAttr("portTypes", ArrayAttr::get(module.getContext(), types));
  entry.setType(packed);
  OpBuilder builder(function.getBodyBlock(), function.getBodyBlock()->begin());
  SmallVector<OpOperand *> uses;
  for (auto &use : entry.getUses())
    uses.push_back(&use);
  unsigned nextField = 0;
  auto unpack = unpackEntry(builder, function.getLoc(), original, entry,
                            *schema, nextField);
  for (auto *use : uses)
    use->set(unpack);
  return success();
}

std::optional<EntryField> EntryLayout::member(llvm::StringRef path) const {
  EntryField result{"", type, 0, width, {}};
  while (!path.empty()) {
    if (auto bundle = dyn_cast<firrtl::BundleType>(result.type)) {
      unsigned offset = 0;
      bool found = false;
      for (unsigned i = bundle.getNumElements(); i-- > 0;) {
        auto field = bundle.getElement(i);
        auto prefix = ("." + field.name.getValue()).str();
        if (path.starts_with(prefix) &&
            (path.size() == prefix.size() || path[prefix.size()] == '.' ||
             path[prefix.size()] == '[')) {
          path = path.drop_front(prefix.size());
          result.path += prefix;
          result.offset += offset;
          result.type = field.type;
          result.indices.push_back(i);
          found = true;
          break;
        }
        offset += *firrtl::getBitWidth(field.type);
      }
      if (!found)
        return std::nullopt;
    } else if (auto vector = dyn_cast<firrtl::FVectorType>(result.type)) {
      if (!path.consume_front("["))
        return std::nullopt;
      auto close = path.find(']');
      unsigned index = 0;
      if (close == llvm::StringRef::npos ||
          path.take_front(close).getAsInteger(10, index) ||
          index >= vector.getNumElements())
        return std::nullopt;
      path = path.drop_front(close + 1);
      result.path += "[" + std::to_string(index) + "]";
      result.type = vector.getElementType();
      result.offset += index * *firrtl::getBitWidth(result.type);
      result.indices.push_back(index);
    } else
      return std::nullopt;
  }
  result.width = *firrtl::getBitWidth(result.type);
  return result;
}

EntryField circt::intention::storageMember(const EntryLayout &shape,
                                           StringRef path) {
  auto field = shape.member(path);
  assert(field && "validated Storage field");
  return *field;
}

static EntryLayout entryLayout(Type type) {
  auto value = EntryLayout::get(type);
  assert(succeeded(value) && "verified Intention logical type");
  return std::move(*value);
}

static std::string formatFieldPath(ArrayAttr path) {
  std::string result;
  if (path)
    for (auto step : path) {
      if (auto name = dyn_cast<StringAttr>(step))
        result += "." + name.getValue().str();
      else
        result +=
            "[" +
            std::to_string(cast<IntegerAttr>(step).getValue().getZExtValue()) +
            "]";
    }
  return result;
}

static uint64_t valueIdentity(Value value) {
  auto id = intention::getValueId(value);
  assert(id && "verified Intention value identity");
  return *id;
}

static StorageOpKind classifyStorageOp(Operation &op) {
  return llvm::TypeSwitch<Operation *, StorageOpKind>(&op)
      .Case<intention::ReadOp>([](auto) { return StorageOpKind::Read; })
      .Case<intention::ReadFieldOp>(
          [](auto) { return StorageOpKind::ReadField; })
      .Case<intention::WriteOp>([](auto) { return StorageOpKind::Write; })
      .Case<intention::WriteFieldOp>(
          [](auto) { return StorageOpKind::WriteField; })
      .Case<intention::UpdateOp>([](auto) { return StorageOpKind::Update; })
      .Case<intention::UpdateFieldOp>(
          [](auto) { return StorageOpKind::UpdateField; })
      .Case<intention::ForeachOp>([](auto) { return StorageOpKind::Foreach; })
      .Case<intention::ForeachFieldOp>(
          [](auto) { return StorageOpKind::ForeachField; })
      .Case<intention::CamWriteOp>([](auto) { return StorageOpKind::CamWrite; })
      .Case<intention::CamQueryOp>([](auto) { return StorageOpKind::CamQuery; })
      .Default([](Operation *) -> StorageOpKind {
        llvm_unreachable("verified Storage operation");
      });
}

llvm::Expected<std::vector<StorageModel>>
circt::intention::readStorageModels(ModuleOp module) {
  if (failed(verify(module)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "invalid Intention IR");
  std::vector<StorageModel> models;
  llvm::DenseSet<uint64_t> ids;
  for (auto storage : module.getOps<intention::StorageOp>()) {
    if (!ids.insert(storage.getId()).second) {
      storage.emitOpError("duplicate Storage identity");
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "duplicate Storage identity");
    }
    StorageModel model;
    model.operation = storage;
    model.id = storage.getId();
    model.entries = storage.getEntries();
    model.initialized = storage.getInitialized();
    model.entry = entryLayout(storage.getEntry());
    for (auto item : llvm::enumerate(storage.getInitial()))
      for (auto attr : cast<ArrayAttr>(item.value())) {
        auto field = cast<DictionaryAttr>(attr);
        auto member = storageMember(
            model.entry, formatFieldPath(field.getAs<ArrayAttr>("path")));
        llvm::SmallString<64> decimal;
        field.getAs<IntegerAttr>("value").getValue().toStringUnsigned(decimal);
        model.resets.push_back(
            {unsigned(item.index()), member, decimal.str().str()});
      }
    for (auto function :
         storage.getBody().front().getOps<intention::FunctionOp>()) {
      auto callback = readCapturedFunction(function);
      if (!callback)
        return callback.takeError();
      model.functions.push_back(std::move(*callback));
    }
    for (auto &op : storage.getBody().front()) {
      if (isa<intention::FunctionOp>(op))
        continue;
      for (auto value : op.getResults())
        model.valueWidths.emplace(
            valueIdentity(value),
            static_cast<unsigned>(
                *intention::getLogicalBitWidth(value.getType())));
      if (isa<intention::SignalOp, intention::ConstantOp>(op))
        continue;
      StorageOperation operation;
      operation.id = op.getAttrOfType<IntegerAttr>("id").getInt();
      operation.kind = classifyStorageOp(op);
      operation.path = formatFieldPath(intention::getStorageFieldPath(&op));
      auto operands = op.getOperands();
      if (isa<intention::WriteOp, intention::WriteFieldOp, intention::UpdateOp,
              intention::UpdateFieldOp, intention::CamWriteOp>(op)) {
        operation.guard = valueIdentity(operands.front());
        operands = operands.drop_front();
      }
      if (intention::isStorageReadOp(&op) || intention::isStorageWriteOp(&op)) {
        operation.index = valueIdentity(operands.front());
        operands = operands.drop_front();
      }
      if (intention::isStorageWriteOp(&op) || isa<intention::CamWriteOp>(op)) {
        operation.value = valueIdentity(operands.front());
        operands = operands.drop_front();
      }
      if (auto callee = op.getAttrOfType<FlatSymbolRefAttr>("callee")) {
        auto callback = intention::lookupStorageFunction(storage, callee);
        operation.function = callback.getId();
      }
      if (auto query = dyn_cast<intention::CamQueryOp>(op)) {
        operation.query = query.getQuery().str();
        operation.maxHits = query.getMaxHits();
        if (query.getHasEnable())
          operands = operands.drop_front();
      }
      for (auto operand : operands)
        operation.parameters.push_back(valueIdentity(operand));
      for (auto result : op.getResults())
        operation.results.push_back(valueIdentity(result));
      model.operations.push_back(std::move(operation));
    }
    models.push_back(std::move(model));
  }
  std::map<uint64_t, const CapturedFunction *> functions;
  for (auto &model : models)
    for (auto &callback : model.functions) {
      auto [found, inserted] = functions.emplace(callback.id, &callback);
      if (!inserted && !isEquivalentCapturedFunction(*found->second, callback)) {
        model.operation.emitOpError("conflicting global Storage function");
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                       "conflicting Storage callback");
      }
    }
  llvm::sort(models, [](auto &a, auto &b) { return a.id < b.id; });
  return models;
}
