// RUN: mlir-opt %s -linalg-matmul-tiling -split-input-file | FileCheck %s

// CHECK-LABEL: func.func @tile_static_matmul
func.func @tile_static_matmul(%A: memref<64x64xf32>, %B: memref<64x64xf32>, %C: memref<64x64xf32>) {
  // We strictly check for 3 nested loops
  // CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
  // CHECK:   scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
  // CHECK:     scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
  
  // Inside the innermost loop, we expect 3 subviews (tiles)
  // CHECK:       %[[TILE_A:.*]] = memref.subview {{.*}} [4, 4]
  // CHECK:       %[[TILE_B:.*]] = memref.subview {{.*}} [4, 4]
  // CHECK:       %[[TILE_C:.*]] = memref.subview {{.*}} [4, 4]
  
  // And finally the small 4x4 matmul
  // CHECK:       linalg.matmul ins(%[[TILE_A]], %[[TILE_B]] {{.*}}) outs(%[[TILE_C]] {{.*}})
  
  linalg.matmul ins(%A, %B : memref<64x64xf32>, memref<64x64xf32>) 
                outs(%C : memref<64x64xf32>)
  return
}

// -----

// RUN: mlir-opt %s -convert-affine-to-linalg -linalg-matmul-tiling | FileCheck %s --check-prefix=FULL-PIPELINE

// FULL-PIPELINE-LABEL: func.func @matmul_tiling_from_affine
func.func @matmul_tiling_from_affine(%A: memref<64x64xf32>, %B: memref<64x64xf32>, %C: memref<64x64xf32>) {
  // FULL-PIPELINE: scf.for
  // FULL-PIPELINE:   scf.for
  // FULL-PIPELINE:     scf.for
  // FULL-PIPELINE:       memref.subview {{.*}} [4, 4]
  // FULL-PIPELINE:       memref.subview {{.*}} [4, 4]
  // FULL-PIPELINE:       memref.subview {{.*}} [4, 4]
  // FULL-PIPELINE:       linalg.matmul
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