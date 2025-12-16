#ifndef MLIR_CONVERSION_POWERPCMMATOLLVM_POWERPCMMATOLLVM_H
#define MLIR_CONVERSION_POWERPCMMATOLLVM_POWERPCMMATOLLVM_H

#include <memory>

namespace mlir {
class LLVMTypeConverter;
class RewritePatternSet;
class Pass;

void populatePowerPCMMAToLLVMConversionPatterns(LLVMTypeConverter &converter,
                                                RewritePatternSet &patterns);

std::unique_ptr<Pass> createConvertPowerPCMMAToLLVMPass();

} // namespace mlir

#endif // MLIR_CONVERSION_POWERPCMMATOLLVM_POWERPCMMATOLLVM_H
