add_circt_dialect_library(CIRCTIntention
  IntentionDialect.cpp
  IntentionOps.cpp
  StorageOps.cpp
  DEPENDS MLIRIntentionIncGen
  LINK_LIBS PUBLIC CIRCTFIRRTL MLIRIR)
