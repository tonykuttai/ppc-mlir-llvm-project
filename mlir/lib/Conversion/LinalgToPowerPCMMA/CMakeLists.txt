add_mlir_conversion_library(MLIRLinalgToPowerPCMMA
  LinalgToPowerPCMMA.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Conversion/LinalgToPowerPCMMA

  DEPENDS
  MLIRConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRPowerPCMMADialect
  MLIRVectorDialect
  MLIRPass
  MLIRTransforms
)
