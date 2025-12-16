#include "mlir/Conversion/PowerPCMMAToLLVM/PowerPCMMAToLLVM.h"

#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/PowerPCMMA/IR/PowerPCMMA.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;
using namespace mlir::ppc_mma;

namespace mlir {
#define GEN_PASS_DEF_CONVERTPOWERPCMMATOLLVMPASS
#include "mlir/Conversion/Passes.h.inc"
} // namespace mlir

namespace {

// Helper: Cast any 128-bit vector to <16 x i8> (LLVM requirement)
static Value castToByteVector(ConversionPatternRewriter &rewriter, Location loc, Value input) {
  Type byteVecType = VectorType::get({16}, rewriter.getI8Type());
  return LLVM::BitcastOp::create(rewriter, loc, byteVecType, input);
}

// Helper: Cast <16 x i8> back to <4 x f32>
static Value castToF32Vector(ConversionPatternRewriter &rewriter, Location loc, Value input) {
  Type f32VecType = VectorType::get({4}, rewriter.getF32Type());
  return LLVM::BitcastOp::create(rewriter, loc, f32VecType, input);
}

static LLVM::LLVMFuncOp getOrDefineIntrinsic(OpBuilder &b, ModuleOp module,
                                             StringRef name, Type resultType,
                                             ArrayRef<Type> argTypes) {
  if (LLVM::LLVMFuncOp func = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
    return func;

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(module.getBody());
  auto funcType = LLVM::LLVMFunctionType::get(resultType, argTypes);
  return LLVM::LLVMFuncOp::create(b, b.getUnknownLoc(), name, funcType);
}

//===----------------------------------------------------------------------===//
// Lowering for AssembleAccOp
//===----------------------------------------------------------------------===//
struct AssembleAccOpLowering : public ConvertOpToLLVMPattern<AssembleAccOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(AssembleAccOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    auto resultType = getTypeConverter()->convertType(op.getType()); // vector<512xi1>
    
    // Intrinsic expects <16 x i8> inputs
    SmallVector<Value, 4> castedOperands;
    for (auto operand : adaptor.getOperands())
      castedOperands.push_back(castToByteVector(rewriter, op.getLoc(), operand));

    SmallVector<Type, 4> argTypes(4, castedOperands[0].getType());

    LLVM::LLVMFuncOp intrinsic = getOrDefineIntrinsic(
        rewriter, module, "llvm.ppc.mma.assemble.acc", resultType, argTypes);

    rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, intrinsic, castedOperands);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lowering for DisassembleAccOp
//===----------------------------------------------------------------------===//
struct DisassembleAccOpLowering : public ConvertOpToLLVMPattern<DisassembleAccOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(DisassembleAccOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    
    // Intrinsic returns struct of <16 x i8>
    Type byteVecType = VectorType::get({16}, rewriter.getI8Type());
    SmallVector<Type, 4> structBody(4, byteVecType);
    Type structType = LLVM::LLVMStructType::getLiteral(getContext(), structBody);

    SmallVector<Type, 1> argTypes = {adaptor.getAcc().getType()};

    LLVM::LLVMFuncOp intrinsic = getOrDefineIntrinsic(
        rewriter, module, "llvm.ppc.mma.disassemble.acc", structType, argTypes);

    auto callOp = LLVM::CallOp::create(rewriter, op.getLoc(), intrinsic, adaptor.getAcc());
    Value resultStruct = callOp.getResult();

    // Extract <16 x i8> and cast back to <4 x f32>
    SmallVector<Value, 4> results;
    for(int i=0; i<4; ++i) {
      Value extracted = LLVM::ExtractValueOp::create(rewriter, op.getLoc(), resultStruct, ArrayRef<int64_t>{i});
      results.push_back(castToF32Vector(rewriter, op.getLoc(), extracted));
    }

    rewriter.replaceOp(op, results);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// NEW: Lowering for XvF32GerOp (Non-Accumulating)
//===----------------------------------------------------------------------===//
struct XvF32GerOpLowering : public ConvertOpToLLVMPattern<XvF32GerOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(XvF32GerOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    auto resultType = getTypeConverter()->convertType(op.getType());

    // Cast inputs to <16 x i8>
    Value castedLhs = castToByteVector(rewriter, op.getLoc(), adaptor.getLhs());
    Value castedRhs = castToByteVector(rewriter, op.getLoc(), adaptor.getRhs());

    // Intrinsic signature: (lhs, rhs) -> acc
    // Unlike GerPP, this does NOT take an existing accumulator input
    SmallVector<Type, 2> argTypes = {castedLhs.getType(), castedRhs.getType()};

    LLVM::LLVMFuncOp intrinsic = getOrDefineIntrinsic(
        rewriter, module, "llvm.ppc.mma.xvf32ger", resultType, argTypes);

    rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        op, intrinsic, ValueRange{castedLhs, castedRhs});
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Lowering for XvF32GerPPOp (Accumulating)
//===----------------------------------------------------------------------===//
struct XvF32GerPPOpLowering : public ConvertOpToLLVMPattern<XvF32GerPPOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(XvF32GerPPOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    auto resultType = getTypeConverter()->convertType(op.getType());

    // Cast inputs to <16 x i8>
    Value castedLhs = castToByteVector(rewriter, op.getLoc(), adaptor.getLhs());
    Value castedRhs = castToByteVector(rewriter, op.getLoc(), adaptor.getRhs());

    SmallVector<Type, 3> argTypes = {adaptor.getAccIn().getType(),
                                     castedLhs.getType(),
                                     castedRhs.getType()};

    LLVM::LLVMFuncOp intrinsic = getOrDefineIntrinsic(
        rewriter, module, "llvm.ppc.mma.xvf32gerpp", resultType, argTypes);

    rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        op, intrinsic, ValueRange{adaptor.getAccIn(), castedLhs, castedRhs});
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

struct ConvertPowerPCMMAToLLVMPass
    : public ::impl::ConvertPowerPCMMAToLLVMPassBase<ConvertPowerPCMMAToLLVMPass> {

  void runOnOperation() override {
    LLVMConversionTarget target(getContext());
    RewritePatternSet patterns(&getContext());
    LLVMTypeConverter typeConverter(&getContext());

    // Accumulator map to <512 x i1>
    typeConverter.addConversion([&](AccType type) {
      return VectorType::get({512}, IntegerType::get(&getContext(), 1));
    });

    populatePowerPCMMAToLLVMConversionPatterns(typeConverter, patterns);
    target.addLegalDialect<LLVM::LLVMDialect>();

    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

void mlir::populatePowerPCMMAToLLVMConversionPatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns) {
  // Added XvF32GerOpLowering to the list
  patterns.add<AssembleAccOpLowering, DisassembleAccOpLowering,
               XvF32GerOpLowering, XvF32GerPPOpLowering>(converter);
}

std::unique_ptr<Pass> mlir::createConvertPowerPCMMAToLLVMPass() {
  return std::make_unique<ConvertPowerPCMMAToLLVMPass>();
}