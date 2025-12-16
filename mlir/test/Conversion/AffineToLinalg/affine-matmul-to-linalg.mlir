// RUN: mlir-opt %s -convert-affine-to-linalg -split-input-file | FileCheck %s

// CHECK-LABEL: func.func @matmul_static
// CHECK-SAME: (%[[A:.*]]: memref<64x64xf32>, %[[B:.*]]: memref<64x64xf32>, %[[C:.*]]: memref<64x64xf32>)
func.func @matmul_static(%A: memref<64x64xf32>, %B: memref<64x64xf32>, %C: memref<64x64xf32>) {
  // CHECK: linalg.matmul
  // CHECK-SAME: ins(%[[A]], %[[B]] : memref<64x64xf32>, memref<64x64xf32>)
  // CHECK-SAME: outs(%[[C]] : memref<64x64xf32>)
  affine.for %i = 0 to 64 {
    affine.for %j = 0 to 64 {
      affine.for %k = 0 to 64 {
        %a = affine.load %A[%i, %k] : memref<64x64xf32>
        %b = affine.load %B[%k, %j] : memref<64x64xf32>
        %mul = arith.mulf %a, %b : f32
        %c = affine.load %C[%i, %j] : memref<64x64xf32>
        %sum = arith.addf %c, %mul : f32
        affine.store %sum, %C[%i, %j] : memref<64x64xf32>
      }
    }
  }
  return
}

// -----

// CHECK-LABEL: func.func @matmul_dynamic
// CHECK-SAME: (%[[A:.*]]: memref<?x?xf32>, %[[B:.*]]: memref<?x?xf32>, %[[C:.*]]: memref<?x?xf32>)
func.func @matmul_dynamic(%A: memref<?x?xf32>, %B: memref<?x?xf32>, %C: memref<?x?xf32>) {
  %c0 = arith.constant 0 : index
  %M = memref.dim %A, %c0 : memref<?x?xf32>
  %c1 = arith.constant 1 : index
  %K = memref.dim %A, %c1 : memref<?x?xf32>
  %N = memref.dim %B, %c1 : memref<?x?xf32>
  
  // CHECK: linalg.matmul
  // CHECK-SAME: ins(%[[A]], %[[B]] : memref<?x?xf32>, memref<?x?xf32>)
  // CHECK-SAME: outs(%[[C]] : memref<?x?xf32>)
  affine.for %i = 0 to %M {
    affine.for %j = 0 to %N {
      affine.for %k = 0 to %K {
        %a = affine.load %A[%i, %k] : memref<?x?xf32>
        %b = affine.load %B[%k, %j] : memref<?x?xf32>
        %mul = arith.mulf %a, %b : f32
        %c = affine.load %C[%i, %j] : memref<?x?xf32>
        %sum = arith.addf %c, %mul : f32
        affine.store %sum, %C[%i, %j] : memref<?x?xf32>
      }
    }
  }
  return
}

// -----

// CHECK-LABEL: func.func @not_matmul_wrong_access
func.func @not_matmul_wrong_access(%A: memref<64x64xf32>, %B: memref<64x64xf32>, %C: memref<64x64xf32>) {
  // CHECK-NOT: linalg.matmul
  // CHECK: affine.for
  affine.for %i = 0 to 64 {
    affine.for %j = 0 to 64 {
      affine.for %k = 0 to 64 {
        // Wrong: A[i,j] instead of A[i,k]
        %a = affine.load %A[%i, %j] : memref<64x64xf32>
        %b = affine.load %B[%k, %j] : memref<64x64xf32>
        %mul = arith.mulf %a, %b : f32
        %c = affine.load %C[%i, %j] : memref<64x64xf32>
        %sum = arith.addf %c, %mul : f32
        affine.store %sum, %C[%i, %j] : memref<64x64xf32>
      }
    }
  }
  return
}

// -----

// CHECK-LABEL: func.func @not_matmul_extra_op
func.func @not_matmul_extra_op(%A: memref<64x64xf32>, %B: memref<64x64xf32>, %C: memref<64x64xf32>) {
  // CHECK-NOT: linalg.matmul
  // CHECK: affine.for
  affine.for %i = 0 to 64 {
    %zero = arith.constant 0.0 : f32  // Extra operation breaks perfect nesting
    affine.store %zero, %C[%i, %i] : memref<64x64xf32>
    affine.for %j = 0 to 64 {
      affine.for %k = 0 to 64 {
        %a = affine.load %A[%i, %k] : memref<64x64xf32>
        %b = affine.load %B[%k, %j] : memref<64x64xf32>
        %mul = arith.mulf %a, %b : f32
        %c = affine.load %C[%i, %j] : memref<64x64xf32>
        %sum = arith.addf %c, %mul : f32
        affine.store %sum, %C[%i, %j] : memref<64x64xf32>
      }
    }
  }
  return
}


