set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${CIRCT_SOURCE_DIR}/include/circt/Intention/Runtime/Storage.h)
file(READ ${CIRCT_SOURCE_DIR}/include/circt/Intention/Runtime/Storage.h
  STORAGE_RUNTIME)
file(CONFIGURE OUTPUT StorageRuntime.inc CONTENT "R\"cpp(@STORAGE_RUNTIME@)cpp\"" @ONLY)

add_circt_library(CIRCTIntentionCompiler
  Artifacts.cpp
  CapturedFunction.cpp
  Compiler.cpp
  Composition.cpp
  DPI.cpp
  Storage/Compose.cpp
  Storage/Entry.cpp
  Storage/IntentionMLIR.cpp
  Storage/StorageAnalysis.cpp
  Storage/StorageBridge.cpp
  Storage/StorageEmitter.cpp
  Storage/StorageExport.cpp

  LINK_LIBS PUBLIC
  CIRCTExportCpp
  CIRCTFIRRTL
  CIRCTHW
  CIRCTIntention
  MLIRIR
  MLIRPass
  MLIRTransforms
)
target_include_directories(CIRCTIntentionCompiler PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/Storage
  ${CMAKE_CURRENT_BINARY_DIR}
)
