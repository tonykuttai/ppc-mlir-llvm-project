//===- LinalgToPowerPCMMA.h - Linalg to PowerPC MMA conversion --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_CONVERSION_LINALGTOPOWERPCMMA_LINALGTOPOWERPCMMA_H
#define MLIR_CONVERSION_LINALGTOPOWERPCMMA_LINALGTOPOWERPCMMA_H

#include <memory>

namespace mlir {
class Pass;
class RewritePatternSet;

/// Populate patterns to convert linalg.matmul to PowerPC MMA operations.
void populateLinalgToPowerPCMMAConversionPatterns(RewritePatternSet &patterns);

/// Create a pass to convert linalg.matmul operations to PowerPC MMA dialect.
std::unique_ptr<Pass> createConvertLinalgToPowerPCMMAPass();

} // namespace mlir

#endif // MLIR_CONVERSION_LINALGTOPOWERPCMMA_LINALGTOPOWERPCMMA_H
