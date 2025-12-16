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
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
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
// Helper Functions
//===----------------------------------------------------------------------===//

static Value loadRow(PatternRewriter &rewriter, Location loc, Value memref,
                     int i, VectorType vecType, Value f0, Value c0) {
  Value idxI = rewriter.createOrFold<arith::ConstantIndexOp>(loc, i);
  
  AffineMap map = AffineMap::getMinorIdentityMap(2, 1, rewriter.getContext());
  SmallVector<bool> inBounds(1, true);

  return vector::TransferReadOp::create(
      rewriter, loc, 
      vecType, 
      memref, 
      ValueRange{idxI, c0}, 
      f0, 
      map,      
      inBounds  
  );
}

static Value loadColumn(PatternRewriter &rewriter, Location loc, Value memref,
                        int j, VectorType vecType, Value c0) {
  Value idxJ = rewriter.createOrFold<arith::ConstantIndexOp>(loc, j);
  
  // Create undefined vector
  Value vec = LLVM::UndefOp::create(rewriter, loc, vecType);
  
  for (int i = 0; i < 4; ++i) {
    Value idxI = rewriter.createOrFold<arith::ConstantIndexOp>(loc, i);
    Value scalar = memref::LoadOp::create(rewriter, loc, memref, ValueRange{idxI, idxJ});
    
    // vector.insert scalar, vec[i]
    vec = vector::InsertOp::create(rewriter, loc, scalar, vec, ArrayRef<int64_t>{i});
  }
  return vec;
}

static void storeRow(PatternRewriter &rewriter, Location loc, Value memref,
                     int i, Value vec, Value c0) {
  Value idxI = rewriter.createOrFold<arith::ConstantIndexOp>(loc, i);
  
  AffineMap map = AffineMap::getMinorIdentityMap(2, 1, rewriter.getContext());
  SmallVector<bool> inBounds(1, true);

  vector::TransferWriteOp::create(
      rewriter, loc, 
      vec, 
      memref, 
      ValueRange{idxI, c0}, 
      map,      
      inBounds  
  );
}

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

    auto aType = dyn_cast<MemRefType>(inputs[0].getType());
    auto bType = dyn_cast<MemRefType>(inputs[1].getType());
    auto cType = dyn_cast<MemRefType>(outputs[0].getType());

    if (!aType || !bType || !cType) return failure();

    auto is4x4 = [](MemRefType t) {
      return t.hasStaticShape() && t.getShape() == ArrayRef<int64_t>{4, 4};
    };

    if (!is4x4(aType) || !is4x4(bType) || !is4x4(cType)) return failure();

    Value A = inputs[0];
    Value B = inputs[1];
    Value C = outputs[0];

    // Helper types
    VectorType f32Vec4 = VectorType::get({4}, rewriter.getF32Type());
    Type accType = ppc_mma::AccType::get(ctx);

    // Constants
    Value c0 = rewriter.createOrFold<arith::ConstantIndexOp>(loc, 0);
    Value f0 = rewriter.createOrFold<arith::ConstantOp>(
        loc, rewriter.getF32FloatAttr(0.0f));

    // ------------------------------------------------------------------------
    // Step 1: Load existing C values (Accumulation Semantics)
    // ------------------------------------------------------------------------
    SmallVector<Value, 4> cRows;
    for (int i = 0; i < 4; ++i) {
      cRows.push_back(loadRow(rewriter, loc, C, i, f32Vec4, f0, c0));
    }

    // ------------------------------------------------------------------------
    // Step 2: Compute A * B using MMA (Isolated Accumulator)
    // ------------------------------------------------------------------------
    
    // K=0: Initialize Accumulator with A[0]*B[0] (Non-Accumulating)
    Value aCol0 = loadColumn(rewriter, loc, A, 0, f32Vec4, c0);
    Value bRow0 = loadRow(rewriter, loc, B, 0, f32Vec4, f0, c0);
    
    // *** FIX: Pass vector<4xf32> directly. Do NOT Bitcast here. ***
    Value accAB = ppc_mma::XvF32GerOp::create(rewriter, loc, accType, aCol0, bRow0);

    // K=1..3: Accumulate remaining parts of A*B
    for (int k = 1; k < 4; ++k) {
      Value aCol = loadColumn(rewriter, loc, A, k, f32Vec4, c0);
      Value bRow = loadRow(rewriter, loc, B, k, f32Vec4, f0, c0);
      
      // *** FIX: Pass vector<4xf32> directly ***
      accAB = ppc_mma::XvF32GerPPOp::create(rewriter, loc, accType, accAB, aCol, bRow);
    }

    // ------------------------------------------------------------------------
    // Step 3: Disassemble A*B result
    // ------------------------------------------------------------------------
    SmallVector<Type, 4> resultTypes(4, f32Vec4);
    auto disasmAB = ppc_mma::DisassembleAccOp::create(rewriter, loc, resultTypes, accAB);

    // ------------------------------------------------------------------------
    // Step 4: Final Accumulation (C_new = C_old + (A * B))
    // ------------------------------------------------------------------------
    // We add the computed product to the C values we loaded in Step 1.
    Value row0_result = arith::AddFOp::create(rewriter, loc, cRows[0], disasmAB.getResult(0));
    Value row1_result = arith::AddFOp::create(rewriter, loc, cRows[1], disasmAB.getResult(1));
    Value row2_result = arith::AddFOp::create(rewriter, loc, cRows[2], disasmAB.getResult(2));
    Value row3_result = arith::AddFOp::create(rewriter, loc, cRows[3], disasmAB.getResult(3));

    // ------------------------------------------------------------------------
    // Step 5: Store final result
    // ------------------------------------------------------------------------
    storeRow(rewriter, loc, C, 0, row0_result, c0);
    storeRow(rewriter, loc, C, 1, row1_result, c0);
    storeRow(rewriter, loc, C, 2, row2_result, c0);
    storeRow(rewriter, loc, C, 3, row3_result, c0);

    rewriter.eraseOp(matmulOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

struct ConvertLinalgToPowerPCMMAPass
    : public impl::ConvertLinalgToPowerPCMMAPassBase<
          ConvertLinalgToPowerPCMMAPass> {

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, 
                    ppc_mma::PowerPCMMADialect,
                    vector::VectorDialect,
                    arith::ArithDialect,
                    memref::MemRefDialect>();
  }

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
// Public API
//===----------------------------------------------------------------------===//

namespace mlir {

void populateLinalgToPowerPCMMAConversionPatterns(
    RewritePatternSet &patterns) {
  patterns.add<ConvertLinalgMatmulToPowerPCMMA>(patterns.getContext());
}

std::unique_ptr<Pass> createConvertLinalgToPowerPCMMAPass() {
  return std::make_unique<ConvertLinalgToPowerPCMMAPass>();
}

} // namespace mlir