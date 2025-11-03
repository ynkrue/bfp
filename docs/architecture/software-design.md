# Software Design Blueprint

This document outlines the design of the BlockedFP library, tracing the flow
from scalar types through backends and the planned implementation phases. Use it
as the primary reference when discussing architecture or planning work items.

## 1. Vision and Scope
- Provide a C++ and CUDA library that stores tensors in blocked floating-point
  formats inspired by the OCP MX specification.
- Support per-block scale and optional bias so that a full-precision block
  `X` can be approximated as `X ≈ s ⋅ Y + t`.
- Target hardware with CUDA compute capability 9.0 and above while retaining a
  functional CPU-only path.
- Focus on dense tensors whose dimensions are multiples of the block shape; add
  padding for arbitrary sizes only if time permits.

## 2. Requirements Recap
- **Block shapes:** 1D blocks of 128 elements and 2D blocks of 128×128 elements.
  Block dimensions and element formats are template parameters.
- **Element types:** Base format is FP8 `E4M3` with room for FP8 `E8M0`, FP4, or
  integer representations.
- **Scale/Bias types:** Default to FP32 values but expose hooks to select
  narrower types.
- **Quantisation schemes:** Ship max-abs scaling first, then extend with
  L2-norm, percentile, or log-sum strategies.
- **Backends:** implement a simulated backend, a CPU BLAS backend, and a CUDA
  backend leveraging cuBLAS FP8 kernels or custom kernels.
- **Benchmarking:** Provide micro-benchmarks for encode/decode and arithmetic
  kernels plus optional macro benchmarks.
- **Diagnostics:** Surface metrics that help determine when a block needs to be
  re-quantised.

## 3. Architecture Overview
```{plantuml}
@startuml
left to right direction
skinparam packageStyle rectangle

package "bfp::scalar" {
    class Float8_E4M3 {
        +encode(value: float) : uint8_t
        +decode(bits: uint8_t) : float
    }
    note bottom
      Conversion helpers for FP8 formats.
    end note
}

package "bfp::quantization" {
    class QuantPolicy {
        +use_bias : bool
        +strategy : StrategyId
    }
    class Quantizer {
        +encode(src: span<float>, dst: storage::BlockView) : void
        +decode(src: storage::ConstBlockView, dst: span<float>) : void
        +requantize(block: storage::BlockView, policy: QuantPolicy) : void
    }
}

package "bfp::storage" {
    class TensorData {
        +allocate(blocks: size_t, elements: size_t, where: MemoryType) : void
        +view(block_id: size_t) : BlockView
        +blocks() : size_t
        +block_size() : size_t
    }
    class BlockView {
        +values : span<ElementT>
        +scale : scalar::scale_t*
        +bias : scalar::bias_t*
    }
    class ConstBlockView {
        +values : span<const ElementT>
        +scale : const scalar::scale_t*
        +bias : const scalar::bias_t*
    }
}

package "bfp::tensor" {
    class BlockVector {
        +allocate(length: size_t, blockSize: size_t, where: MemoryType) : void
        +length() : size_t
        +blocks() : size_t
        +block(i: size_t) : storage::BlockView
        +alias() : BlockVector
    }
    class BlockMatrix {
        +allocate(rows: size_t, cols: size_t, blockRows: size_t, blockCols: size_t, where: MemoryType) : void
        +rows() : size_t
        +cols() : size_t
        +block(r: size_t, c: size_t) : storage::BlockView
        +alias() : BlockMatrix
    }
}

package "bfp::kernel" {
    interface KernelBase {
        +scale(n: int, alpha: const S*, x: S*, incx: int) : void
        +axpy(n: int, alpha: const S*, x: const S*, incx: int, y: S*, incy: int) : void
        +gemm(...) : void
        +gemv(...) : void
    }
    class CBlasKernel {
        -ctx : cblas::Context
    }
}

package "Linear Algebra Backend" <<external>> {
    interface LinearAlgebraBackend {
        +dot(a: tensor::BlockVector, b: tensor::BlockVector) : float
        +matvec(A: tensor::BlockMatrix, x: tensor::BlockVector, y: tensor::BlockVector) : void
        +matmul(A: tensor::BlockMatrix, B: tensor::BlockMatrix, C: tensor::BlockMatrix) : void
    }
    class SimulatedBackend {
        -workspace : std::vector<float>
        -quantizer : quantization::Quantizer
    }
    class CpuBackend {
        -kernel : kernel::KernelBase*
    }
    class CudaBackend {
        -kernel : kernel::KernelBase*
        -handler : runtime::Handler*
    }
}

Float8_E4M3 --> Quantizer
Quantizer --> BlockView : encode/decode
Quantizer --> ConstBlockView : decode
TensorData o-- BlockView
TensorData o-- ConstBlockView
BlockVector --> TensorData
BlockMatrix --> TensorData
BlockVector --> Quantizer : uses (requantize)
BlockMatrix --> Quantizer : uses (requantize)
LinearAlgebraBackend --> BlockVector
LinearAlgebraBackend --> BlockMatrix
SimulatedBackend --> Quantizer : decode/requantize
CpuBackend --> KernelBase
CudaBackend --> KernelBase
CBlasKernel ..|> KernelBase

@enduml
```

The diagram above summarises the current layering in the `structure` branch. The highlights
below keep the overview readable.

### 3.1 Scalar & Metadata
- All scalar helpers live under `bfp::scalar`; `Float8_E4M3` remains the primary FP8 type.
- Scale and bias aliases stay as plain `float` to match Gian’s original memory write-up.

### 3.2 Quantisation (WIP)
- The `bfp::quantization` module exposes `QuantPolicy` and placeholder `Quantizer` entry
  points. Actual encode/decode math will be wired in once the policy work lands.

### 3.3 Storage & Runtime
- `bfp::storage::TensorData` owns values, scales, and biases via `bfp::Memory`. It offers
  span-based `BlockView` helpers so tensors can access raw block payloads.
- `bfp::Memory` (documented in detail by Gian) keeps responsibility for ownership, async
  copies, and aliasing. Namespace changes in the structure branch do not alter those rules.

### 3.4 Tensor Containers
- `bfp::tensor::BlockVector` and `BlockMatrix` wrap `TensorData` with shape metadata and
  provide lightweight accessors (`block()`, `alias()`, `requantize()` stubs).
- The current implementation assumes perfectly aligned dimensions; padding/transpose support
  remains on the TODO list.

### 3.5 Kernels & Backends
- `bfp::kernel::KernelBase` defines a BLAS-like façade. `CBlasKernel` is the first concrete
  adapter and will host CPU BLAS calls.
- Linear algebra backends are still housed in the legacy namespace (placeholder package in
  the diagram). They delegate to the kernel adapters today and will move under `bfp`
  once the refactor is complete.

### 3.6 Tooling
- Planned micro-benchmarks and validation harnesses consume only the public tensor/backend
  APIs so they stay agnostic of the runtime internals.

## 4. Quantisation Strategy
1. **Bias selection:** start with block mean; offer median or mode variants.
2. **Scale selection:** use max-abs first (`s = max(|X - t|) / max_value`), then
   allow L2 or percentile scaling.
3. **Re-quantisation policies:** `Always`, `Never`, and `Threshold` heuristics
   driven by tracked block statistics.
4. **Precision management:** accumulate in FP32, document error bounds, and
   consider compensated summation (Kahan) for reductions.
