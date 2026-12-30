//===- IntentionInternals.h - Shared Intention compiler internals -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_INTENTION_INTENTIONINTERNALS_H
#define CIRCT_INTENTION_INTENTIONINTERNALS_H

#include "circt/Dialect/FIRRTL/FIRRTLAnnotationHelper.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/Intention/IntentionOps.h"
#include "circt/Intention/Artifacts.h"
#include "circt/Intention/Compiler.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include <string>
#include <vector>

namespace circt::intention {

/// A logical or expanded DPI port description shared by SV and C++ emission.
struct IntentionPort {
  std::string name;
  unsigned width = 0;
  bool output = false;
  std::string source{};
  unsigned offset = 0, bits = 0;
  bool isClock = false;
};

struct IntentionResultField {
  unsigned width, offset;
};

/// Pack a sequence of result bit widths into 64-bit DPI output words without
/// splitting a narrow field across a word boundary.
struct IntentionResultPacking {
  std::vector<IntentionResultField> fields;
  unsigned words = 0;
  explicit IntentionResultPacking(llvm::ArrayRef<unsigned> widths = {});
};

/// Expand ports wider than 64 bits into 64-bit word slices for DPI-C calls,
/// preserving port direction on each slice.
std::vector<IntentionPort> expandWidePorts(llvm::ArrayRef<IntentionPort> ports);

/// Format DPI-C C++ parameter declarations for \p ports.
std::string formatCppDpiArguments(llvm::ArrayRef<IntentionPort> ports);

/// Emit local `intention::Bits<W>` reconstructions for multi-word input ports.
std::string formatCppWideAliases(llvm::ArrayRef<IntentionPort> ports,
                                 llvm::ArrayRef<IntentionPort> arguments);

/// Format SystemVerilog DPI-C import argument lists for \p ports.
std::string formatSvDpiArguments(llvm::ArrayRef<IntentionPort> ports);

/// Format SystemVerilog DPI-C call value expressions for expanded \p arguments.
std::string formatSvDpiValues(llvm::ArrayRef<IntentionPort> arguments);

/// Captured FIRRTL callback loaded from an `intention.function` operation.
struct CapturedFunction {
  uint64_t id = 0;
  std::string module;
  mlir::OwningOpRef<mlir::ModuleOp> ir;
  llvm::SmallVector<mlir::Type> inputTypes;
  mlir::Type outputType;
};

/// Resolve external `source_file` callbacks on all `intention.function` ops in
/// \p module into inline FIRRTL circuits and verify the resulting module.
mlir::LogicalResult resolveIntentionBodies(mlir::ModuleOp module,
                                           llvm::StringRef directory,
                                           IntentionImporter import);

/// Materialize a verified, resolved `intention.function` into a standalone
/// `CapturedFunction` view.
llvm::Expected<CapturedFunction>
readCapturedFunction(intention::FunctionOp function);

/// Return true if two captured callbacks have identical signatures, module
/// names, and structurally equivalent FIRRTL IR (ignoring locations).
bool isEquivalentCapturedFunction(const CapturedFunction &lhs,
                                  const CapturedFunction &rhs);

/// Shared FIRRTL circuit composition helper for Intention backends.
///
/// Manages owner-module specialization along absolute instance paths, local
/// signal binding, zero-default anchor driving, and inline external-module
/// instantiation. Edits the FIRRTL circuit in place.
class CircuitComposer {
public:
  explicit CircuitComposer(firrtl::CircuitOp circuit);

  firrtl::CircuitOp getCircuit() const { return circuit; }

  /// Resolve \p instancePath from the circuit top, cloning shared modules when
  /// multiple instances reference the same definition so each Intention
  /// instance receives an isolated owner module.
  mlir::FailureOr<firrtl::FModuleOp>
  getOrSpecializeOwner(llvm::StringRef instancePath);

  /// Resolve a captured signal dictionary belonging to \p ownerPath into a
  /// FIRRTL value inside \p owner, checking width compatibility.
  mlir::Value bindLocalSignal(mlir::DictionaryAttr signal,
                              llvm::StringRef ownerPath,
                              firrtl::FModuleOp owner,
                              mlir::ImplicitLocOpBuilder &builder);

  /// Bitcast a passive FIRRTL value to an unsigned packed integer of the same
  /// bit width if it is not already that UInt type.
  mlir::Value packToUInt(mlir::Value value,
                         mlir::ImplicitLocOpBuilder &builder) const;

  /// Replace the unconditional zero-default driver on a captured anchor \p sink
  /// with \p source.
  mlir::LogicalResult driveAnchor(mlir::Value sink, mlir::Value source,
                                  mlir::ImplicitLocOpBuilder &builder);

  /// Declare an inline SystemVerilog `firrtl.extmodule`, instantiate it in
  /// \p owner, connect \p inputs, and return the output port values.
  llvm::StringMap<mlir::Value> instantiateInlineModule(
      llvm::StringRef moduleName, llvm::StringRef svText,
      llvm::ArrayRef<IntentionPort> modulePorts,
      const llvm::StringMap<mlir::Value> &inputs, firrtl::FModuleOp owner,
      mlir::ImplicitLocOpBuilder &builder);

private:
  firrtl::CircuitOp circuit;
  mlir::SymbolTable symbols;
  firrtl::CircuitTargetCache targets;
  llvm::StringMap<firrtl::FModuleOp> owners;
};

} // namespace circt::intention

#endif // CIRCT_INTENTION_INTENTIONINTERNALS_H
