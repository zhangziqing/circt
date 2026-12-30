set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${CIRCT_SOURCE_DIR}/include/circt/Intention/Runtime/Bits.h)
file(READ ${CIRCT_SOURCE_DIR}/include/circt/Intention/Runtime/Bits.h CPP_RUNTIME)
configure_file(Runtime.inc.in Runtime.inc @ONLY)

add_circt_translation_library(CIRCTExportCpp
  Export.cpp
  CallbackEmitter.cpp
  CppSupport.cpp

  LINK_COMPONENTS
  Core

  LINK_LIBS PUBLIC
  CIRCTComb
  CIRCTHW
  MLIRIR
  MLIRTranslateLib
)
target_include_directories(CIRCTExportCpp PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
