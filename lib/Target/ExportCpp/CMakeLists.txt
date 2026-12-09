set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${CIRCT_SOURCE_DIR}/include/circt/Target/CppRuntime/Bits.h
  ${CIRCT_SOURCE_DIR}/include/circt/Target/CppRuntime/Intention.h)
file(READ ${CIRCT_SOURCE_DIR}/include/circt/Target/CppRuntime/Bits.h CPP_RUNTIME)
configure_file(Runtime.inc.in Runtime.inc @ONLY)
file(READ ${CIRCT_SOURCE_DIR}/include/circt/Target/CppRuntime/Intention.h CPP_RUNTIME)
configure_file(Runtime.inc.in IntentionRuntime.inc @ONLY)

add_circt_translation_library(CIRCTExportCpp
  Export.cpp
  CppEmitter.cpp
  IntentionAnalysis.cpp
  IntentionJsonImporter.cpp
  IntentionMLIR.cpp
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
