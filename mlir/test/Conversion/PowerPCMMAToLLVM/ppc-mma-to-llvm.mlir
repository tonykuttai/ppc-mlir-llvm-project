// RUN: mlir-opt %s -convert-powerpc-mma-to-llvm -split-input-file | FileCheck %s

// CHECK-LABEL: func.func @test_assemble
// CHECK-SAME: (%[[V0:.*]]: vector<4xf32>, %[[V1:.*]]: vector<4xf32>, %[[V2:.*]]: vector<4xf32>, %[[V3:.*]]: vector<4xf32>)
func.func @test_assemble(%v0: vector<4xf32>, %v1: vector<4xf32>, %v2: vector<4xf32>, %v3: vector<4xf32>) -> !ppc_mma.acc {
  
  // CHECK: %[[RES:.*]] = llvm.call @llvm.ppc.mma.assemble.acc(%[[V0]], %[[V1]], %[[V2]], %[[V3]]) 
  // CHECK-SAME: (vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>) -> vector<512xi1>
  %acc = ppc_mma.assemble_acc %v0, %v1, %v2, %v3 : (vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>) -> !ppc_mma.acc
  
  // The pass adds a cast because the function signature is still !ppc_mma.acc
  // CHECK: builtin.unrealized_conversion_cast %[[RES]] : vector<512xi1> to !ppc_mma.acc
  return %acc : !ppc_mma.acc
}

// -----

// CHECK-LABEL: func.func @test_gerpp
// CHECK-SAME: (%[[ACC:.*]]: !ppc_mma.acc, %[[A:.*]]: vector<4xf32>, %[[B:.*]]: vector<4xf32>)
func.func @test_gerpp(%acc: !ppc_mma.acc, %a: vector<4xf32>, %b: vector<4xf32>) -> !ppc_mma.acc {
  
  // CHECK: %[[ACC_LLVM:.*]] = builtin.unrealized_conversion_cast %[[ACC]] : !ppc_mma.acc to vector<512xi1>
  // CHECK: %[[RES:.*]] = llvm.call @llvm.ppc.mma.xvf32gerpp(%[[ACC_LLVM]], %[[A]], %[[B]])
  // CHECK-SAME: (vector<512xi1>, vector<4xf32>, vector<4xf32>) -> vector<512xi1>
  %res = ppc_mma.xvf32gerpp %acc, %a, %b : (!ppc_mma.acc, vector<4xf32>, vector<4xf32>) -> !ppc_mma.acc
  
  return %res : !ppc_mma.acc
}

// -----

// CHECK-LABEL: func.func @test_disassemble
// CHECK-SAME: (%[[ACC:.*]]: !ppc_mma.acc)
func.func @test_disassemble(%acc: !ppc_mma.acc) -> (vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>) {
  
  // CHECK: %[[ACC_LLVM:.*]] = builtin.unrealized_conversion_cast %[[ACC]] : !ppc_mma.acc to vector<512xi1>
  // CHECK: %[[STRUCT:.*]] = llvm.call @llvm.ppc.mma.disassemble.acc(%[[ACC_LLVM]])
  // CHECK-SAME: (vector<512xi1>) -> !llvm.struct<(vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>)>
  
  // CHECK: %[[R0:.*]] = llvm.extractvalue %[[STRUCT]][0]
  // CHECK: %[[R1:.*]] = llvm.extractvalue %[[STRUCT]][1]
  // CHECK: %[[R2:.*]] = llvm.extractvalue %[[STRUCT]][2]
  // CHECK: %[[R3:.*]] = llvm.extractvalue %[[STRUCT]][3]
  
  %0, %1, %2, %3 = ppc_mma.disassemble_acc %acc : (!ppc_mma.acc) -> (vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>)
  
  // CHECK: return %[[R0]], %[[R1]], %[[R2]], %[[R3]]
  return %0, %1, %2, %3 : vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>
}