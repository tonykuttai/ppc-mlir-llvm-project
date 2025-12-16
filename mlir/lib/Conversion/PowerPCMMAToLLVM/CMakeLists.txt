add_mlir_conversion_library(MLIRPowerPCMMAToLLVM
  PowerPCMMAToLLVM.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Conversion/PowerPCMMAToLLVM

  DEPENDS
  MLIRConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRPowerPCMMADialect
  MLIRPass
)
