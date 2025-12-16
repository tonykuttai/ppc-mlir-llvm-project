# Compiler-Only Matrix Multiplication for PowerPC MMA

## Overview

This project demonstrates a complete, end-to-end MLIR compiler pipeline that accelerates General Matrix-Matrix Multiplication (GEMM) on IBM POWER10 processors using the Matrix Math Assist (MMA) hardware accelerator.

**Key Achievement:** **12.8x performance speedup** (23.30 vs 1.82 GFLOPS) over highly-optimized GCC/Clang baselines through a pure compiler approach - no hand-written assembly or BLAS libraries required.

### Motivation

Traditional approaches to high-performance matrix multiplication rely on:
- Hand-tuned assembly code (OpenBLAS, BLIS, Intel MKL)
- Architecture-specific libraries that require manual porting
- Significant engineering effort for each new hardware generation

This project validates the **compiler-only** approach proposed by Kuzma et al. (2023), implementing the layered optimization strategy (tiling + micro-kernel generation) entirely within the MLIR compiler infrastructure.

## Architecture

### The Layered Approach

Following the methodology from "Fast Matrix Multiplication via Compiler-only Layered Data Reorganization" (CGO 2023), our pipeline implements:

1. **Macro-Kernel Layer (Tiling)**: Break large matrices into cache-friendly 4×4 tiles
2. **Micro-Kernel Layer (Hardware Mapping)**: Map tiles to PowerPC MMA instructions
3. **Code Generation**: Emit optimized assembly using LLVM backend
```
C/C++ Source Code
       ↓
[Polygeist Frontend]
       ↓
Affine/SCF Dialect  ← Polyhedral representation
       ↓
[convert-affine-to-linalg]
       ↓
Linalg Dialect      ← Structured operations
       ↓
[linalg-matmul-tiling]  (4×4 tiles)
       ↓
Tiled Linalg
       ↓
[convert-linalg-to-powerpc-mma]  ← CUSTOM PASS (PR #3)
       ↓
ppc_mma Dialect     ← Hardware-specific IR
       ↓
[convert-powerpc-mma-to-llvm]    ← CUSTOM PASS (PR #4)
       ↓
LLVM IR (with MMA intrinsics)
       ↓
[llc -mcpu=pwr10]
       ↓
PowerPC Assembly (xvf32gerpp instructions)
```

## Technical Implementation

### Custom MLIR Passes

This project introduces four custom components integrated into LLVM/MLIR:

#### 1. Affine-to-Linalg Bridge (PR #1)
- **File**: `mlir/lib/Conversion/AffineToLinalg/ConvertAffineMatmulToLinalg.cpp`
- **Purpose**: Recognize affine loop nests and convert them to `linalg.matmul` operations
- **Why**: Enables access to high-level Linalg optimization passes

#### 2. PowerPC MMA-Aware Tiling (PR #2)
- **File**: `mlir/lib/Dialect/Linalg/Transforms/LinalgMatmulTiling.cpp`
- **Purpose**: Tile `linalg.matmul` into 4×4 micro-kernels
- **Configuration**: Hardcoded for `mr=4, nr=4, kr=4` (optimal for F32 MMA)
- **Output**: Nested loops with 4×4×4 inner computation

#### 3. Linalg-to-PowerPC-MMA Conversion (PR #3)
- **File**: `mlir/lib/Conversion/LinalgToPowerPCMMA/LinalgToPowerPCMMA.cpp`
- **Purpose**: Pattern-match tiled matmul and generate PPC MMA dialect ops
- **Operations**:
  - `ppc_mma.xvf32gerpp.init` - Initialize accumulator
  - `ppc_mma.xvf32gerpp` - Fused multiply-accumulate (outer product)
  - `ppc_mma.disassemble_acc` - Extract results

#### 4. PowerPC-MMA-to-LLVM Lowering (PR #4)
- **File**: `mlir/lib/Conversion/PowerPCMMAToLLVM/PowerPCMMAToLLVM.cpp`
- **Purpose**: Lower `ppc_mma` dialect to LLVM intrinsics
- **Mapping**:
```cpp
  ppc_mma.xvf32gerpp → @llvm.ppc.mma.xvf32gerpp
  ppc_mma.disassemble_acc → @llvm.ppc.mma.disassemble.acc
```

### Critical Implementation Details

#### ABI Compatibility Fix
The default MLIR function lowering expands memref arguments into 21-parameter memory descriptors, breaking C/C++ ABI compatibility. 

**Solution**: Use bare-pointer calling convention:
```bash
--convert-func-to-llvm{use-bare-ptr-memref-call-conv=1}
```

This ensures memref arguments are passed as simple `float*` pointers, matching the C function signature.

## Performance Results

### Benchmark Configuration
- **Hardware**: IBM POWER10 (pwr10)
- **Workload**: Square matrix multiplication (N×N×N)
- **Metric**: GFLOPS (Giga Floating-Point Operations Per Second)
- **Formula**: `FLOPS = 2 × N³` (each output element requires N multiply-adds)
- **Iterations**: 10,000 repetitions for stable measurements

### Results (N=128)

| Compiler | GFLOPS | Time (10K iter) | Speedup vs Clang |
|----------|--------|-----------------|------------------|
| GCC -O3 -mcpu=power10 | 1.78 | 23.51s | 0.98× |
| Clang -O3 -mcpu=pwr10 | 1.82 | 23.06s | 1.00× (baseline) |
| **Custom MLIR (MMA)** | **23.30** | **1.80s** | **12.8×** |

### Verification
All implementations pass numerical correctness checks (ε < 0.01).


## Implementation Notes

### Why 4×4 Tiles?

The PowerPC MMA unit operates on 4×4 matrices for F32:
- **Input**: Two 4-element vectors (128-bit VSRs)
- **Output**: 4×4 matrix (512-bit accumulator)
- **Instruction**: `xvf32gerpp` (outer product with accumulate)

This matches our micro-kernel size perfectly.

### Memory Layout

Current implementation assumes **contiguous, row-major** matrices. For optimal performance on large or non-contiguous matrices, a data packing layer would be beneficial (see Future Work).

## Future Work

### Phase 2: Data Packing Layer

Implement explicit memory reorganization to ensure optimal cache utilization:
- **A-matrix**: Pack into column-major panels
- **B-matrix**: Pack into row-major panels
- **Benefits**: Eliminates cache misses from strided access

Expected additional speedup: 1.5-2× on large matrices (N ≥ 512)

### Additional Enhancements
- [ ] Support for BF16 precision (brain float)
- [ ] Multi-threaded parallelization (OpenMP)
- [ ] Epilogue fusion (bias addition, ReLU activation)
- [ ] Non-square matrix support
- [ ] Integration with ML frameworks (PyTorch, TensorFlow)

## References

1. Kuzma, B. et al. (2023). "Fast Matrix Multiplication via Compiler-only Layered Data Reorganization and Intrinsic Lowering" *IEEE/ACM CGO*
2. Vasudevan, R. et al. (2024). "Towards a High-Performance AI Compiler with MLIR" (Intel/Red Hat collaboration)
3. IBM. "Power ISA v3.1" - Matrix-Multiply Assist specification
4. ARM SME Dialect - MLIR reference implementation for similar hardware

## Acknowledgments

This work builds upon:
- **LLVM/MLIR Infrastructure**: Lattner et al.
- **Layered GEMM methodology**: Kuzma et al., Goto & van de Geijn
- **ARM SME Dialect**: Reference patterns for matrix accelerator support
- **OpenBLAS Production Code**: Real-world usage patterns for MMA instructions

## License

This project extends LLVM/MLIR and follows the Apache 2.0 License with LLVM Exceptions.

## Contact

For questions or collaboration:
- **GitHub**: https://github.com/tonykuttai/ppc-mlir-llvm-project
- **Pull Requests**: See [closed PRs](https://github.com/tonykuttai/ppc-mlir-llvm-project/pulls?q=is%3Apr+is%3Aclosed) for implementation details

---

*"Compilers can generate high-performance micro-kernels without hand-written assembly - this project proves it."*