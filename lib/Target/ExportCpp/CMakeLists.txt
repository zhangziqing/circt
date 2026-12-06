add_circt_translation_library(CIRCTExportCpp
  FunctionEmitter.cpp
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
