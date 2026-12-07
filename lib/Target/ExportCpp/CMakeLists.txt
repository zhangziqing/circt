set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${CIRCT_SOURCE_DIR}/include/circt/Target/CppRuntime/Bits.h
  ${CIRCT_SOURCE_DIR}/include/circt/Target/CppRuntime/Storage.h)
file(READ ${CIRCT_SOURCE_DIR}/include/circt/Target/CppRuntime/Bits.h CPP_RUNTIME)
configure_file(Runtime.inc.in Runtime.inc @ONLY)
file(READ ${CIRCT_SOURCE_DIR}/include/circt/Target/CppRuntime/Storage.h STORAGE_RUNTIME)
configure_file(StorageRuntime.inc.in StorageRuntime.inc @ONLY)

add_circt_translation_library(CIRCTExportCpp
  Export.cpp
  FunctionEmitter.cpp
  StorageAnalysis.cpp
  StorageDescriptor.cpp
  StorageProgram.cpp
  StorageABI.cpp
  StorageQueries.cpp
  StorageExecution.cpp
  StorageLayout.cpp
  StorageEmitter.cpp
  Predicate.cpp
  Entry.cpp

  LINK_COMPONENTS
  Core

  LINK_LIBS PUBLIC
  CIRCTComb
  CIRCTFIRRTL
  CIRCTHW
  MLIRIR
  MLIRTranslateLib
  MLIRTransforms
)
target_include_directories(CIRCTExportCpp PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
