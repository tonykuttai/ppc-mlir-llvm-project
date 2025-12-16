// RUN: mlir-opt %s -convert-powerpc-mma-to-llvm -split-input-file | FileCheck %s

// CHECK-LABEL: func.func @test_assemble
// CHECK-SAME: (%[[ARG0:.*]]: vector<4xf32>, %[[ARG1:.*]]: vector<4xf32>, %[[ARG2:.*]]: vector<4xf32>, %[[ARG3:.*]]: vector<4xf32>)
func.func @test_assemble(%arg0: vector<4xf32>, %arg1: vector<4xf32>, %arg2: vector<4xf32>, %arg3: vector<4xf32>) -> !ppc_mma.acc {
  // CHECK: %[[V0:.*]] = llvm.bitcast %[[ARG0]] : vector<4xf32> to vector<16xi8>
  // CHECK: %[[V1:.*]] = llvm.bitcast %[[ARG1]] : vector<4xf32> to vector<16xi8>
  // CHECK: %[[V2:.*]] = llvm.bitcast %[[ARG2]] : vector<4xf32> to vector<16xi8>
  // CHECK: %[[V3:.*]] = llvm.bitcast %[[ARG3]] : vector<4xf32> to vector<16xi8>
  // CHECK: %[[RES:.*]] = llvm.call @llvm.ppc.mma.assemble.acc(%[[V0]], %[[V1]], %[[V2]], %[[V3]])
  // CHECK: builtin.unrealized_conversion_cast %[[RES]]
  
  // FIX: Added parentheses around the input types
  %0 = ppc_mma.assemble_acc %arg0, %arg1, %arg2, %arg3 : (vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>) -> !ppc_mma.acc
  return %0 : !ppc_mma.acc
}

// -----

// CHECK-LABEL: func.func @test_gerpp
// CHECK-SAME: (%[[ACC:.*]]: !ppc_mma.acc, %[[A:.*]]: vector<4xf32>, %[[B:.*]]: vector<4xf32>)
func.func @test_gerpp(%arg0: !ppc_mma.acc, %arg1: vector<4xf32>, %arg2: vector<4xf32>) -> !ppc_mma.acc {
  // CHECK: %[[ACC_LLVM:.*]] = builtin.unrealized_conversion_cast %[[ACC]] : !ppc_mma.acc to vector<512xi1>
  // CHECK: %[[A_I8:.*]] = llvm.bitcast %[[A]] : vector<4xf32> to vector<16xi8>
  // CHECK: %[[B_I8:.*]] = llvm.bitcast %[[B]] : vector<4xf32> to vector<16xi8>
  // CHECK: %[[RES:.*]] = llvm.call @llvm.ppc.mma.xvf32gerpp(%[[ACC_LLVM]], %[[A_I8]], %[[B_I8]])
  // CHECK: builtin.unrealized_conversion_cast %[[RES]]
  %0 = ppc_mma.xvf32gerpp %arg0, %arg1, %arg2 : (!ppc_mma.acc, vector<4xf32>, vector<4xf32>) -> !ppc_mma.acc
  return %0 : !ppc_mma.acc
}

// -----

// CHECK-LABEL: func.func @test_ger
// CHECK-SAME: (%[[A:.*]]: vector<4xf32>, %[[B:.*]]: vector<4xf32>)
func.func @test_ger(%arg0: vector<4xf32>, %arg1: vector<4xf32>) -> !ppc_mma.acc {
  // CHECK: %[[A_I8:.*]] = llvm.bitcast %[[A]] : vector<4xf32> to vector<16xi8>
  // CHECK: %[[B_I8:.*]] = llvm.bitcast %[[B]] : vector<4xf32> to vector<16xi8>
  // CHECK: %[[RES:.*]] = llvm.call @llvm.ppc.mma.xvf32ger(%[[A_I8]], %[[B_I8]])
  // CHECK: builtin.unrealized_conversion_cast %[[RES]]
  %0 = ppc_mma.xvf32ger %arg0, %arg1 : (vector<4xf32>, vector<4xf32>) -> !ppc_mma.acc
  return %0 : !ppc_mma.acc
}

// -----

// CHECK-LABEL: func.func @test_disassemble
// CHECK-SAME: (%[[ACC:.*]]: !ppc_mma.acc)
func.func @test_disassemble(%arg0: !ppc_mma.acc) -> (vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>) {
  // CHECK: %[[ACC_LLVM:.*]] = builtin.unrealized_conversion_cast %[[ACC]] : !ppc_mma.acc to vector<512xi1>
  // CHECK: %[[RES_STRUCT:.*]] = llvm.call @llvm.ppc.mma.disassemble.acc(%[[ACC_LLVM]]) : (vector<512xi1>) -> !llvm.struct<(vector<16xi8>, vector<16xi8>, vector<16xi8>, vector<16xi8>)>
  
  // CHECK: %[[V0_I8:.*]] = llvm.extractvalue %[[RES_STRUCT]][0]
  // CHECK: %[[V0:.*]] = llvm.bitcast %[[V0_I8]] : vector<16xi8> to vector<4xf32>
  
  // CHECK: %[[V1_I8:.*]] = llvm.extractvalue %[[RES_STRUCT]][1]
  // CHECK: %[[V1:.*]] = llvm.bitcast %[[V1_I8]] : vector<16xi8> to vector<4xf32>
  
  // CHECK: %[[V2_I8:.*]] = llvm.extractvalue %[[RES_STRUCT]][2]
  // CHECK: %[[V2:.*]] = llvm.bitcast %[[V2_I8]] : vector<16xi8> to vector<4xf32>
  
  // CHECK: %[[V3_I8:.*]] = llvm.extractvalue %[[RES_STRUCT]][3]
  // CHECK: %[[V3:.*]] = llvm.bitcast %[[V3_I8]] : vector<16xi8> to vector<4xf32>
  
  // CHECK: return %[[V0]], %[[V1]], %[[V2]], %[[V3]]
  %0, %1, %2, %3 = ppc_mma.disassemble_acc %arg0 : (!ppc_mma.acc) -> (vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>)
  return %0, %1, %2, %3 : vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>
}