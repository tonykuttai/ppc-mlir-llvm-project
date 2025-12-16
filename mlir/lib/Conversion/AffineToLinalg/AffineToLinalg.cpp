//===- AffineToLinalg.cpp - Affine to Linalg conversion ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/AffineToLinalg/AffineToLinalg.h"

#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/IR/Block.h" 
#include "llvm/Support/Debug.h"
#include <iterator>

#define DEBUG_TYPE "affine-to-linalg"

namespace mlir {
#define GEN_PASS_DEF_CONVERTAFFINETOLINALGPASS
#include "mlir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::affine;

namespace {

//----------------------------------------------------------------------------//
// Helper Methods
//----------------------------------------------------------------------------//

// Helper to find the first op of a certain type in a block
template <typename OpTy>
OpTy getFirstOp(Block *block) {
  for (Operation &op : *block) {
    if (auto casted = dyn_cast<OpTy>(op))
      return casted;
  }
  return OpTy(); // Returns a null-like object if not found
}

//===----------------------------------------------------------------------===//
// Pattern: Convert Affine Matmul Loop Nest to linalg.matmul
//===----------------------------------------------------------------------===//

struct AffineMatmulToLinalgMatmul : public OpRewritePattern<AffineForOp> {
  using OpRewritePattern<AffineForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(AffineForOp forOp,
                                PatternRewriter &rewriter) const override {
    // 1. Check outer loop
    if (!isMatmulOuterLoop(forOp))
      return failure();

    // 2. Check structure
    AffineForOp middleLoop, innerLoop;
    if (!verifyLoopNestStructure(forOp, middleLoop, innerLoop)) {
      return failure();
    }

    // 3. Check body & extract
    Value A, B, C;
    if (!verifyMatmulBody(forOp, middleLoop, innerLoop, A, B, C)) {
      LLVM_DEBUG(llvm::dbgs() << "Failed to verify matmul body at "
                              << forOp.getLoc() << "\n");
      return failure();
    }

    // 4. Rewrite
    createLinalgMatmul(forOp, A, B, C, rewriter);
    return success();
  }

private:
  bool isMatmulOuterLoop(AffineForOp outerLoop) const {
    return !outerLoop.getRegion().front().empty();
  }
  
  bool verifyLoopNestStructure(AffineForOp outerLoop, 
                               AffineForOp &middleLoop,
                               AffineForOp &innerLoop) const {
    SmallVector<AffineForOp, 3> loops;
    getPerfectlyNestedLoops(loops, outerLoop);

    if (loops.size() != 3) {
      return false;
    }

    middleLoop = loops[1];
    innerLoop = loops[2];

    // Verify perfect nesting: each loop should contain only the next loop + terminator
    Block &outerBlock = outerLoop.getRegion().front();
    if (std::distance(outerBlock.begin(), outerBlock.end()) != 2) {
      return false;
    }

    Block &middleBlock = middleLoop.getRegion().front();
    if (std::distance(middleBlock.begin(), middleBlock.end()) != 2) {
      LLVM_DEBUG(llvm::dbgs() << "Middle loop has extra ops.\n");
      return false;
    }
    return true;
  }

  bool verifyMatmulBody(AffineForOp outerLoop, AffineForOp middleLoop,
                        AffineForOp innerLoop, Value &A, Value &B,
                        Value &C) const {
    Block *body = &innerLoop.getRegion().front();

    // --- STRICTNESS CHECK ---
    long opCount = std::distance(body->begin(), body->end());
    if (opCount != 7) {
      llvm::dbgs() << "Inner loop op count mismatch. Expected 7, got " << opCount << "\n";
      for (Operation &op : *body) {
         llvm::dbgs() << " - Found Op: " << op.getName() << "\n";
      }
      return false;
    }
    // ------------------------

    // Robust way to get ops without relying on Block::getOps<T>()
    AffineStoreOp storeOp = getFirstOp<AffineStoreOp>(body);
    arith::AddFOp addOp = getFirstOp<arith::AddFOp>(body);
    arith::MulFOp mulOp = getFirstOp<arith::MulFOp>(body);

    if (!storeOp || !addOp || !mulOp) {
      return false;
    }

    // Use getValue() to get the stored value
    if (storeOp.getValue() != addOp.getResult()) {
      LLVM_DEBUG(llvm::dbgs() << "Store value != Add result\n");
      return false;
    }

    Value valFromMul = mulOp.getResult();
    Value valFromLoadC;

    if (addOp.getLhs() == valFromMul) {
      valFromLoadC = addOp.getRhs();
    } else if (addOp.getRhs() == valFromMul) {
      valFromLoadC = addOp.getLhs();
    } else {
      LLVM_DEBUG(llvm::dbgs() << "Add operands mismatch Mul result\n");
      return false;
    }

    AffineLoadOp loadC = valFromLoadC.getDefiningOp<AffineLoadOp>();
    AffineLoadOp loadOp1 = mulOp.getLhs().getDefiningOp<AffineLoadOp>();
    AffineLoadOp loadOp2 = mulOp.getRhs().getDefiningOp<AffineLoadOp>();
    if (!loadC || !loadOp1 || !loadOp2) {
      return false;
    }

    Value i = outerLoop.getInductionVar();
    Value j = middleLoop.getInductionVar();
    Value k = innerLoop.getInductionVar();

    // Fix for ValueRange errors: use iterators
    auto checkIndices = [&](OperandRange operands, Value idx1, Value idx2) {
      if (std::distance(operands.begin(), operands.end()) != 2) return false;
      auto it = operands.begin();
      return *it == idx1 && *++it == idx2;
    };

    if (!checkIndices(loadC.getMapOperands(), i, j) || 
        !checkIndices(storeOp.getMapOperands(), i, j)) {
      LLVM_DEBUG(llvm::dbgs() << "C indices mismatch (expected [i,j])\n");
      return false;
    }
    
    C = loadC.getMemRef();

    bool caseStandard = checkIndices(loadOp1.getMapOperands(), i, k) &&
                        checkIndices(loadOp2.getMapOperands(), k, j);
    bool caseSwapped = checkIndices(loadOp1.getMapOperands(), k, j) &&
                       checkIndices(loadOp2.getMapOperands(), i, k);

    if (caseStandard) {
      A = loadOp1.getMemRef();
      B = loadOp2.getMemRef();
    } else if (caseSwapped) {
      B = loadOp1.getMemRef();
      A = loadOp2.getMemRef();
    } else {
      LLVM_DEBUG(llvm::dbgs() << "A/B indices mismatch (not [i,k]*[k,j])\n");
      return false;
    }

    return true;
  }

  void createLinalgMatmul(AffineForOp outerLoop, Value A, Value B, Value C,
                          PatternRewriter &rewriter) const {
    rewriter.setInsertionPoint(outerLoop);
    rewriter.replaceOpWithNewOp<linalg::MatmulOp>(
        outerLoop, TypeRange{}, ValueRange{A, B}, ValueRange{C});
  }
};

struct ConvertAffineToLinalgPass
    : public impl::ConvertAffineToLinalgPassBase<ConvertAffineToLinalgPass> {
  
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    populateAffineToLinalgConversionPatterns(patterns);
    
    if (failed(applyPatternsGreedily(getOperation(), 
                                            std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace

void mlir::populateAffineToLinalgConversionPatterns(
    RewritePatternSet &patterns) {
  patterns.add<AffineMatmulToLinalgMatmul>(patterns.getContext());
}

std::unique_ptr<Pass> mlir::createConvertAffineToLinalgPass() {
  return std::make_unique<ConvertAffineToLinalgPass>();
}
