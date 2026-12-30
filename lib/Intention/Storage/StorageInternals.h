//===- StorageInternals.h - Internal Storage backend APIs -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_INTENTION_STORAGE_STORAGEINTERNALS_H
#define CIRCT_INTENTION_STORAGE_STORAGEINTERNALS_H

#include "IntentionInternals.h"
#include "circt/Dialect/FIRRTL/FIRRTLTypes.h"
#include "circt/Dialect/Intention/StorageOps.h"
#include "circt/Intention/Compiler.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace circt::ExportCpp {

using intention::CapturedFunction;
using intention::expandWidePorts;
using intention::formatCppDpiArguments;
using intention::formatCppWideAliases;
using intention::formatSvDpiArguments;
using intention::formatSvDpiValues;
using intention::IntentionArtifacts;
using intention::IntentionCompileKind;
using intention::IntentionCompiler;
using intention::IntentionImporter;
using intention::IntentionPort;
using intention::IntentionResultField;
using intention::IntentionResultPacking;
using intention::isEquivalentCapturedFunction;
using intention::readCapturedFunction;
using intention::resolveIntentionBodies;

struct EntryField {
  std::string path;
  firrtl::FIRRTLBaseType type;
  unsigned offset, width;
  llvm::SmallVector<unsigned> indices;
};

struct EntrySlice {
  unsigned field, offset, width, resultOffset;
};

/// Logical fields in packed hardware order, independent of physical groups.
struct EntryLayout {
  firrtl::FIRRTLBaseType type;
  llvm::SmallVector<EntryField> fields;
  unsigned width = 0;

  std::optional<EntryField> member(llvm::StringRef path) const;
  static mlir::FailureOr<EntryLayout> get(mlir::Type type);
  llvm::SmallVector<EntrySlice> slices(unsigned offset, unsigned width) const;
};

/// Recover the logical schema preserved across aggregate lowering.
mlir::FailureOr<EntryLayout> getCppEntry(mlir::ModuleOp module);

/// Return a verified Storage logical field member by path.
EntryField storageMember(const EntryLayout &shape, llvm::StringRef path);

enum class StorageOpKind {
  Read,
  ReadField,
  Write,
  WriteField,
  Update,
  UpdateField,
  Foreach,
  ForeachField,
  CamWrite,
  CamQuery
};

struct StorageOperation {
  uint64_t id = 0, function = 0, guard = 0, index = 0, value = 0;
  StorageOpKind kind = StorageOpKind::Read;
  std::string query, path;
  unsigned maxHits = 0;
  std::vector<uint64_t> parameters, results;
};

struct StorageReset {
  unsigned index = 0;
  EntryField field;
  std::string value;
};

/// Derived Storage backend analysis/emitter view parsed from `StorageOp`.
/// The MLIR dialect `intention.storage` remains the authoritative IR.
struct StorageModel {
  StorageModel() = default;
  StorageModel(StorageModel &&) = default;
  StorageModel &operator=(StorageModel &&) = default;
  StorageModel(const StorageModel &) = delete;
  StorageModel &operator=(const StorageModel &) = delete;

  intention::StorageOp operation;
  uint64_t id = 0;
  unsigned entries = 0;
  bool initialized = false;
  EntryLayout entry;
  std::map<uint64_t, unsigned> valueWidths;
  std::vector<CapturedFunction> functions;
  std::vector<StorageOperation> operations;
  std::vector<StorageReset> resets;
};

llvm::Expected<std::vector<StorageModel>>
readStorageModels(mlir::ModuleOp module);

/// Conjunctive factor analysis over 1-bit Storage Entry columns.
/// Only complete representable conjunctive factors may be discharged.
class PredicateAnalysis {
public:
  PredicateAnalysis(mlir::Value entry, const EntryLayout &schema);
  bool dependsOnEntry(mlir::Value value);
  std::optional<unsigned> entryBit(mlir::Value value, unsigned bit = 0);
  bool representable(mlir::Value value);
  void collect(mlir::Value value);
  llvm::SmallVector<mlir::Value> factors;

protected:
  std::set<unsigned> eligibleBits;

private:
  mlir::Value entry;
  llvm::DenseMap<mlir::Value, bool> dependencies;
};

struct FieldAccess {
  std::set<unsigned> reads, writes, computes;
  bool uncertain = false;
};

struct IntentionAnalysis {
  EntryLayout entry;
  std::string name;
  llvm::SmallVector<FieldAccess> accesses;
};

struct LayoutGroup {
  llvm::SmallVector<unsigned> fields;
  unsigned width;
  int64_t cost;
};

/// Physical layout decisions computed once, before Storage C++ emission.
struct PhysicalLayout {
  llvm::SmallVector<LayoutGroup> groups;
  llvm::SmallVector<unsigned> groupOf, shifts;
};

int64_t intentionCost(llvm::ArrayRef<unsigned> group,
                      const IntentionAnalysis &analysis);
mlir::FailureOr<IntentionAnalysis> analyzeIntention(mlir::ModuleOp module);
mlir::FailureOr<IntentionAnalysis>
analyzeIntention(const StorageModel &storage);
PhysicalLayout planPhysicalLayout(const IntentionAnalysis &analysis);

/// Logical and DPI-C ABI description for a Storage SystemVerilog bridge.
struct IntentionBridge {
  std::string kind, name, symbol;
  IntentionResultPacking packing;
  std::vector<IntentionPort> arguments;
  int64_t storage = 0, op = 0, function = 0;
  int64_t width = 0, count = 0;
  bool overflow = false;
  std::vector<int64_t> parameters, results;
  std::vector<IntentionPort> ports;
  std::vector<std::string> guards;

  /// Return the logical SV module ports, including control and result ports.
  /// The DPI arguments separately describe their expanded C ABI.
  std::vector<IntentionPort> getModulePorts() const;
};

std::string emitIntentionBridge(const IntentionBridge &bridge,
                                llvm::StringRef name);
llvm::Expected<IntentionBridge> readIntentionBridge(intention::BridgeOp request);
llvm::Expected<std::vector<IntentionBridge>>
prepareIntentionInterfaces(const StorageModel &storage);
mlir::LogicalResult
composeIntention(mlir::ModuleOp design, llvm::ArrayRef<StorageModel> models,
                 llvm::ArrayRef<std::vector<IntentionBridge>> interfaces,
                 bool batchReads);

mlir::LogicalResult emitStorageColumnsFunction(mlir::ModuleOp module,
                                               const EntryLayout &entry,
                                               llvm::raw_ostream &os);
mlir::LogicalResult emitStorageLayout(const EntryLayout &entry,
                                      llvm::StringRef name,
                                      const PhysicalLayout &layout,
                                      llvm::raw_ostream &os);
std::string intentionQueryCpp(const StorageModel &storage,
                              const StorageOperation &operation,
                              const IntentionBridge &bridge);
std::string
intentionExecutionCpp(llvm::ArrayRef<StorageModel> models,
                      llvm::ArrayRef<std::vector<IntentionBridge>> interfaces);
void emitIntentionRuntime(llvm::raw_ostream &os);
std::string intentionFunctionBindings(
    const std::map<uint64_t, const CapturedFunction *> &functions,
    const std::set<uint64_t> &predicates);

llvm::Expected<IntentionArtifacts>
compileCppStorage(mlir::ModuleOp module, llvm::StringRef sourceDirectory,
                  IntentionCompiler compile, IntentionImporter import,
                  mlir::ModuleOp design = {}, bool batchReads = false);
mlir::LogicalResult exportCppStorage(mlir::ModuleOp module,
                                     llvm::StringRef directory,
                                     llvm::StringRef sourceDirectory,
                                     IntentionCompiler compile,
                                     IntentionImporter import);
mlir::LogicalResult exportCppLayout(mlir::ModuleOp module,
                                    llvm::raw_ostream &os);
mlir::LogicalResult prepareCppEntry(mlir::ModuleOp module);
mlir::LogicalResult exportStorageCallbackImpl(mlir::ModuleOp module,
                                              llvm::raw_ostream &os);
mlir::LogicalResult exportCppPredicate(mlir::ModuleOp module,
                                       llvm::raw_ostream &os,
                                       bool disableFilter = false);

} // namespace circt::ExportCpp

#endif // CIRCT_INTENTION_STORAGE_STORAGEINTERNALS_H
