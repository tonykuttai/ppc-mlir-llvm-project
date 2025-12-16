//===- AffineToLinalg.h - Affine to Linalg conversion ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the patterns and passes for converting Affine dialect
// operations to Linalg dialect operations, particularly for matrix operations.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_CONVERSION_AFFINETOLINALG_AFFINETOLINALG_H
#define MLIR_CONVERSION_AFFINETOLINALG_AFFINETOLINALG_H

#include <memory>

namespace mlir {
class Pass;
class RewritePatternSet;

#define GEN_PASS_DECL_CONVERTAFFINETOLINALGPASS
#include "mlir/Conversion/Passes.h.inc"

/// Populate the given list with patterns that convert Affine loop nests
/// to Linalg operations.
void populateAffineToLinalgConversionPatterns(RewritePatternSet &patterns);

/// Create a pass to convert Affine operations to Linalg operations.
std::unique_ptr<Pass> createConvertAffineToLinalgPass();

/// Create a pass to tile linalg.matmul operations for PowerPC MMA.
std::unique_ptr<Pass> createLinalgMatmulTilingPass();

} // namespace mlir

#endif // MLIR_CONVERSION_AFFINETOLINALG_AFFINETOLINALG_H
