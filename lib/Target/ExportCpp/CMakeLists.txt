add_circt_translation_library(CIRCTExportCpp
  ExportCpp.cpp
  CppPredicate.cpp
  CppColumns.cpp

  LINK_COMPONENTS
  Core

  LINK_LIBS PUBLIC
  CIRCTComb
  CIRCTHW
  MLIRIR
  MLIRTranslateLib
  MLIRTransforms
)
