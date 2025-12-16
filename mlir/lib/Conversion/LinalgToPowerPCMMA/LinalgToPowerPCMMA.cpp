//===- LinalgToPowerPCMMA.cpp - Linalg to PowerPC MMA conversion ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/LinalgToPowerPCMMA/LinalgToPowerPCMMA.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/PowerPCMMA/IR/PowerPCMMA.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
#define GEN_PASS_DEF_CONVERTLINALGTOPOWERPCMMAPASS
#include "mlir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::linalg;

namespace {

//===----------------------------------------------------------------------===//
// Pattern: Convert 4x4 linalg.matmul to PowerPC MMA operations
//===----------------------------------------------------------------------===//

struct ConvertLinalgMatmulToPowerPCMMA : public OpRewritePattern<MatmulOp> {
  using OpRewritePattern<MatmulOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(MatmulOp matmulOp,
                                PatternRewriter &rewriter) const override {
    Location loc = matmulOp.getLoc();
    MLIRContext *ctx = rewriter.getContext();

    auto inputs = matmulOp.getInputs();
    auto outputs = matmulOp.getOutputs();

    // 1. Check types and shapes (Strict 4x4x4)
    auto aType = dyn_cast<MemRefType>(inputs[0].getType());
    auto bType = dyn_cast<MemRefType>(inputs[1].getType());
    auto cType = dyn_cast<MemRefType>(outputs[0].getType());

    if (!aType || !bType || !cType)
      return failure();

    // Helper to check 4x4 shape
    auto is4x4 = [](MemRefType t) {
      return t.hasStaticShape() && t.getShape() == ArrayRef<int64_t>{4, 4};
    };

    if (!is4x4(aType) || !is4x4(bType) || !is4x4(cType))
      return failure();

    Value A = inputs[0];
    Value B = inputs[1];
    Value C = outputs[0];

    // Helper values
    // OPTIMIZATION: Use createOrFold for constants.
    // This looks up existing constants instead of always creating new ones.
    Value c0 = rewriter.createOrFold<arith::ConstantIndexOp>(loc, 0);
    Value f0 = rewriter.createOrFold<arith::ConstantOp>(
        loc, rewriter.getF32FloatAttr(0.0f));
        
    VectorType vec4Type = VectorType::get({4}, rewriter.getF32Type());
    Type accType = ppc_mma::AccType::get(ctx);

    // 2. Load Existing C (Accumulator Initialization)
    // TODO: optimization - if C is known to be zero (e.g. linalg.fill 0.0), 
    // we can skip this load and use XvF32GerOp for the first k-loop iteration.
    SmallVector<Value, 4> cRows;
    for (int i = 0; i < 4; ++i) {
      cRows.push_back(loadRow(rewriter, loc, C, i, vec4Type, f0, c0));
    }

    // Initialize accumulator with C
    Value acc = ppc_mma::AssembleAccOp::create(
        rewriter, loc, accType, cRows[0], cRows[1], cRows[2], cRows[3]);

    // 3. Perform 4 Rank-1 Updates
    for (int k = 0; k < 4; ++k) {
      Value aCol = loadColumn(rewriter, loc, A, k, vec4Type, c0);
      Value bRow = loadRow(rewriter, loc, B, k, vec4Type, f0, c0);

      // Accumulate
      acc = ppc_mma::XvF32GerPPOp::create(rewriter, loc, accType, acc, aCol,
                                          bRow);
    }

    // 4. Store Result
    SmallVector<Type, 4> resultTypes(4, vec4Type);
    auto disasm =
        ppc_mma::DisassembleAccOp::create(rewriter, loc, resultTypes, acc);

    storeRow(rewriter, loc, C, 0, disasm.getRow0(), c0);
    storeRow(rewriter, loc, C, 1, disasm.getRow1(), c0);
    storeRow(rewriter, loc, C, 2, disasm.getRow2(), c0);
    storeRow(rewriter, loc, C, 3, disasm.getRow3(), c0);

    rewriter.eraseOp(matmulOp);
    return success();
  }

private:
  Value loadColumn(PatternRewriter &rewriter, Location loc, Value matrix,
                   int colIdx, VectorType vecType, Value c0) const {
    Value colIdxVal = rewriter.createOrFold<arith::ConstantIndexOp>(loc, colIdx);

    Value vec = rewriter.createOrFold<arith::ConstantOp>(
        loc, rewriter.getZeroAttr(vecType));

    for (int row = 0; row < 4; ++row) {
      Value rowIdx = rewriter.createOrFold<arith::ConstantIndexOp>(loc, row);
      Value elem = memref::LoadOp::create(rewriter, loc, matrix,
                                         ValueRange{rowIdx, colIdxVal});
      vec = vector::InsertOp::create(rewriter, loc, elem, vec,
                                    ArrayRef<int64_t>{row});
    }
    return vec;
  }

  Value loadRow(PatternRewriter &rewriter, Location loc, Value matrix,
                int rowIdx, VectorType vecType, Value padding, Value c0) const {
    Value rowIdxVal = rewriter.createOrFold<arith::ConstantIndexOp>(loc, rowIdx);
    SmallVector<Value> indices = {rowIdxVal, c0};

    SmallVector<bool> inBounds(vecType.getRank(), true);
    return vector::TransferReadOp::create(
        rewriter, loc, vecType, matrix, indices, padding, inBounds);
  }

  void storeRow(PatternRewriter &rewriter, Location loc, Value matrix,
                int rowIdx, Value vec, Value c0) const {
    Value rowIdxVal = rewriter.createOrFold<arith::ConstantIndexOp>(loc, rowIdx);
    SmallVector<Value> indices = {rowIdxVal, c0};

    SmallVector<bool> inBounds(1, true);
    vector::TransferWriteOp::create(rewriter, loc, vec, matrix, indices,
                                    inBounds);
  }
};

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

struct ConvertLinalgToPowerPCMMAPass
    : public impl::ConvertLinalgToPowerPCMMAPassBase<
          ConvertLinalgToPowerPCMMAPass> {

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);

    populateLinalgToPowerPCMMAConversionPatterns(patterns);

    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

void mlir::populateLinalgToPowerPCMMAConversionPatterns(
    RewritePatternSet &patterns) {
  patterns.add<ConvertLinalgMatmulToPowerPCMMA>(patterns.getContext());
}

//===----------------------------------------------------------------------===//
// Pass Creation
//===----------------------------------------------------------------------===//

std::unique_ptr<Pass> mlir::createConvertLinalgToPowerPCMMAPass() {
  return std::make_unique<ConvertLinalgToPowerPCMMAPass>();
}
