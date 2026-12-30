set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${CIRCT_SOURCE_DIR}/include/circt/Intention/Runtime/Bits.h
  ${CIRCT_SOURCE_DIR}/include/circt/Intention/Runtime/Storage.h)
file(READ ${CIRCT_SOURCE_DIR}/include/circt/Intention/Runtime/Bits.h CPP_RUNTIME)
configure_file(Runtime.inc.in Runtime.inc @ONLY)
file(READ ${CIRCT_SOURCE_DIR}/include/circt/Intention/Runtime/Storage.h CPP_RUNTIME)
configure_file(Runtime.inc.in IntentionRuntime.inc @ONLY)

add_circt_translation_library(CIRCTExportCpp
  Export.cpp
  CppEmitter.cpp
  CppSupport.cpp
  StorageEmitter.cpp
  IntentionAnalysis.cpp
  IntentionMLIR.cpp
  Compose.cpp
  SVEmitter.cpp
  Entry.cpp

  LINK_COMPONENTS
  Core

  LINK_LIBS PUBLIC
  CIRCTComb
  CIRCTFIRRTL
  CIRCTHW
  CIRCTIntention
  MLIRIR
  MLIRTranslateLib
  MLIRTransforms
)
target_include_directories(CIRCTExportCpp PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
