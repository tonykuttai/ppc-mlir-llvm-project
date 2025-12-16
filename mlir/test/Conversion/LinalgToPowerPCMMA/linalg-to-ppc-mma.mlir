// RUN: mlir-opt %s -convert-linalg-to-powerpc-mma -split-input-file | FileCheck %s

// CHECK-LABEL: func.func @test_mma_4x4
// CHECK-SAME: (%[[ARG0:.*]]: memref<4x4xf32>, %[[ARG1:.*]]: memref<4x4xf32>, %[[ARG2:.*]]: memref<4x4xf32>)
func.func @test_mma_4x4(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>, %arg2: memref<4x4xf32>) {
  
  // 1. Check that we load the existing C matrix (accumulator initialization)
  // CHECK: %[[C_ROW0:.*]] = vector.transfer_read %[[ARG2]]
  // CHECK: %[[C_ROW1:.*]] = vector.transfer_read %[[ARG2]]
  // CHECK: %[[C_ROW2:.*]] = vector.transfer_read %[[ARG2]]
  // CHECK: %[[C_ROW3:.*]] = vector.transfer_read %[[ARG2]]

  // 2. Check the K=0 iteration (Non-Accumulating GER)
  //    Matches the sequence: 4 inserts for A, then 1 transfer_read for B
  // CHECK: vector.insert
  // CHECK: vector.insert
  // CHECK: vector.insert
  // CHECK: %[[A_COL0:.*]] = vector.insert
  // CHECK: %[[B_ROW0:.*]] = vector.transfer_read %[[ARG1]]
  // CHECK: %[[ACC_0:.*]] = ppc_mma.xvf32ger %[[A_COL0]], %[[B_ROW0]]

  // 3. Check the K=1 iteration (Accumulating GERPP)
  //    Again, skip the inserts for A, find B load, then the MMA op chaining from ACC_0
  // CHECK: %[[B_ROW1:.*]] = vector.transfer_read %[[ARG1]]
  // CHECK: %[[ACC_1:.*]] = ppc_mma.xvf32gerpp %[[ACC_0]], {{.*}}, %[[B_ROW1]]

  // 4. Check remaining accumulations (K=2, K=3)
  // CHECK: %[[ACC_2:.*]] = ppc_mma.xvf32gerpp %[[ACC_1]]
  // CHECK: %[[ACC_3:.*]] = ppc_mma.xvf32gerpp %[[ACC_2]]

  // 5. Check Disassembly
  // CHECK: %[[RES_0:.*]], %[[RES_1:.*]], %[[RES_2:.*]], %[[RES_3:.*]] = ppc_mma.disassemble_acc %[[ACC_3]]

  // 6. Check Final Accumulation (Adding MMA result to loaded C)
  // CHECK: %[[FIN_0:.*]] = arith.addf %[[C_ROW0]], %[[RES_0]]
  // CHECK: %[[FIN_1:.*]] = arith.addf %[[C_ROW1]], %[[RES_1]]
  // CHECK: %[[FIN_2:.*]] = arith.addf %[[C_ROW2]], %[[RES_2]]
  // CHECK: %[[FIN_3:.*]] = arith.addf %[[C_ROW3]], %[[RES_3]]

  // 7. Check Store
  // CHECK: vector.transfer_write %[[FIN_0]], %[[ARG2]]
  // CHECK: vector.transfer_write %[[FIN_1]], %[[ARG2]]
  // CHECK: vector.transfer_write %[[FIN_2]], %[[ARG2]]
  // CHECK: vector.transfer_write %[[FIN_3]], %[[ARG2]]

  linalg.matmul ins(%arg0, %arg1 : memref<4x4xf32>, memref<4x4xf32>) outs(%arg2 : memref<4x4xf32>)
  return
}

// -----

// CHECK-LABEL: func.func @test_ignore_large_matmul
// CHECK: linalg.matmul
func.func @test_ignore_large_matmul(%arg0: memref<64x64xf32>, %arg1: memref<64x64xf32>, %arg2: memref<64x64xf32>) {
  // Should NOT be converted because it is not 4x4
  linalg.matmul ins(%arg0, %arg1 : memref<64x64xf32>, memref<64x64xf32>) outs(%arg2 : memref<64x64xf32>)
  return
}