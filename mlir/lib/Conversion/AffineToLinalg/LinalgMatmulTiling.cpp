//===- LinalgMatmulTiling.cpp - Tile Linalg matmul for PowerPC MMA -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/AffineToLinalg/AffineToLinalg.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
#define GEN_PASS_DEF_LINALGMATMULTILINGPASS
#include "mlir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::linalg;

namespace {

struct LinalgMatmulTilingPass
    : public impl::LinalgMatmulTilingPassBase<LinalgMatmulTilingPass> {

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext *context = &getContext();

    // Collect all matmul operations
    SmallVector<MatmulOp> matmuls;
    funcOp.walk([&](MatmulOp op) {
      matmuls.push_back(op);
    });

    if (matmuls.empty())
      return;

    // Configure tiling options: 4x4x4 for PowerPC MMA
    scf::SCFTilingOptions options;
    
    // Create tile sizes as OpFoldResult
    IRRewriter rewriter(context);
    SmallVector<OpFoldResult> tileSizes;
    tileSizes.push_back(rewriter.getIndexAttr(4)); // M dimension
    tileSizes.push_back(rewriter.getIndexAttr(4)); // N dimension
    tileSizes.push_back(rewriter.getIndexAttr(4)); // K dimension
    
    options.setTileSizes(tileSizes);
    options.setLoopType(scf::SCFTilingOptions::LoopType::ForOp);

    // Apply tiling to each matmul
    for (MatmulOp matmulOp : matmuls) {
      rewriter.setInsertionPoint(matmulOp);

      // Cast to TilingInterface (MatmulOp implements this interface)
      auto tilingInterfaceOp = cast<TilingInterface>(matmulOp.getOperation());

      // Tile the operation
      FailureOr<scf::SCFTilingResult> tilingResult =
          scf::tileUsingSCF(rewriter, tilingInterfaceOp, options);

      if (failed(tilingResult)) {
        matmulOp.emitError("failed to tile matmul operation");
        signalPassFailure();
        return;
      }

      // Replace the original matmul with the tiled version
      rewriter.replaceOp(matmulOp, tilingResult->replacements);
    }
  }
};

} // namespace

std::unique_ptr<Pass> mlir::createLinalgMatmulTilingPass() {
  return std::make_unique<LinalgMatmulTilingPass>();
}