// RUN: mlir-opt %s -convert-linalg-to-powerpc-mma -split-input-file | FileCheck %s

// CHECK-LABEL: func.func @test_mma_4x4
func.func @test_mma_4x4(%A: memref<4x4xf32>, %B: memref<4x4xf32>, %C: memref<4x4xf32>) {
  linalg.matmul ins(%A, %B : memref<4x4xf32>, memref<4x4xf32>)
                outs(%C : memref<4x4xf32>)
  return
}

// 1. Accumulator Init
// CHECK:      %[[ACC_0:.*]] = ppc_mma.assemble_acc

// 2. Rank-1 Updates (Loop Unrolled)

// Iteration 0
// We look for the FINAL insert (index [3]) to get the full column vector
// CHECK:      %[[A_COL0:.*]] = vector.insert {{.*}} [3]
// CHECK:      %[[B_ROW0:.*]] = vector.transfer_read %arg1{{.*}}
// CHECK:      %[[ACC_1:.*]] = ppc_mma.xvf32gerpp %[[ACC_0]], %[[A_COL0]], %[[B_ROW0]]

// Iteration 1
// CHECK:      %[[A_COL1:.*]] = vector.insert {{.*}} [3]
// CHECK:      %[[B_ROW1:.*]] = vector.transfer_read %arg1{{.*}}
// CHECK:      %[[ACC_2:.*]] = ppc_mma.xvf32gerpp %[[ACC_1]], %[[A_COL1]], %[[B_ROW1]]

// Iteration 2
// CHECK:      %[[A_COL2:.*]] = vector.insert {{.*}} [3]
// CHECK:      %[[B_ROW2:.*]] = vector.transfer_read %arg1{{.*}}
// CHECK:      %[[ACC_3:.*]] = ppc_mma.xvf32gerpp %[[ACC_2]], %[[A_COL2]], %[[B_ROW2]]

// Iteration 3
// CHECK:      %[[A_COL3:.*]] = vector.insert {{.*}} [3]
// CHECK:      %[[B_ROW3:.*]] = vector.transfer_read %arg1{{.*}}
// CHECK:      %[[ACC_4:.*]] = ppc_mma.xvf32gerpp %[[ACC_3]], %[[A_COL3]], %[[B_ROW3]]

// 3. Store
// CHECK:      ppc_mma.disassemble_acc %[[ACC_4]]
// CHECK-COUNT-4: vector.transfer_write

// -----

// CHECK-LABEL: func.func @test_ignore_large_matmul
func.func @test_ignore_large_matmul(%A: memref<64x64xf32>, %B: memref<64x64xf32>, %C: memref<64x64xf32>) {
  // CHECK: linalg.matmul
  // CHECK-NOT: ppc_mma.xvf32gerpp
  linalg.matmul ins(%A, %B : memref<64x64xf32>, memref<64x64xf32>)
                outs(%C : memref<64x64xf32>)
  return
}