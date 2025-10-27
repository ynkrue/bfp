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
!include ../diagrams/library_overview.puml
```

### 3.1 Scalar and Metadata Layer
- `Float8_E4M3`, `Float8_E8M0`, and `Uint8` wrappers expose bit-level
  conversions.
- `QuantParams<ScaleT, BiasT>` stores per-block metadata with helpers:
  - `static QuantParams from_block(span<const float>)`
  - `void update(span<const float>)`

### 3.2 Quantisation Layer
- `Quantizer<BlockSize, ElementT, ScaleT, BiasT>` provides:
  - `encode(span<const float> input, QuantizedBlock &out)`
  - `decode(const QuantizedBlock &in, span<float> output)`
  - `requantize(const QuantizedBlock &in, QuantizerConfig cfg)`
- Policies select scale and bias strategies, keeping the quantiser extensible.

### 3.3 Storage Layer
- `BlockLayout` interface exposes:
  - `value_ptr(block_id)`, `scale_ptr(block_id)`, `bias_ptr(block_id)`
- Implementations:
  - `AoSLayout` keeps values, scale, and bias together (simple prototyping).
  - `SoAView` separates arrays for GPU-friendly access.
- `BlockBuffer<Dim, BlockSize, ElementT>` owns the quantised payload (host or
  device memory).
- `QuantizedBlock<Dim, BlockSize, ElementT, ScaleT, BiasT>` ties the buffer and
  metadata together, exposing `element_span`, `apply`, and load/store helpers.

### 3.4 Tensor Containers
- `BlockVector<Length, BlockSize, ElementT, ScaleT, BiasT>` ensures
  `Length % BlockSize == 0` and exposes block views and sub-spans.
- `BlockMatrix<Rows, Cols, BlockSize, ElementT, ScaleT, BiasT>` enforces block
  compatibility along both axes and supplies iterators for row-major and
  column-major traversal.
- `TensorView` adapters allow the library to wrap external memory without
  taking ownership.

### 3.5 Backend Abstraction
- `LinearAlgebraBackend` interface:
  - `void dot(const BlockVector&, const BlockVector&, Output&)`
  - `void matvec(const BlockMatrix&, const BlockVector&, BlockVector&)`
  - `void matmul(const BlockMatrix&, const BlockMatrix&, BlockMatrix&)`
  - `BackendCapabilities capabilities() const`
- `SimulatedBackend` decodes to FP32, performs operations block-wise, then
  re-quantises results.
- `CpuBlasBackend` converts to contiguous FP32 buffers, calls CBLAS, and
  re-quantises.
- `CudaBackend` keeps quantised blocks in device memory with an SoA layout and
  calls cuBLASLt FP8 APIs, falling back to custom kernels if needed.

### 3.6 Utilities
- `MicrobenchmarkSuite` executes repeatable workloads and records latency,
  throughput, and quantisation error.
- `Validation` compares BlockedFP outputs against FP32 references.
- `Serialization` captures AoS or SoA payloads for debugging or dataset
  preparation.

## 4. Quantisation Strategy
1. **Bias selection:** start with block mean; offer median or mode variants.
2. **Scale selection:** use max-abs first (`s = max(|X - t|) / max_value`), then
   allow L2 or percentile scaling.
3. **Re-quantisation policies:** `Always`, `Never`, and `Threshold` heuristics
   driven by tracked block statistics.
4. **Precision management:** accumulate in FP32, document error bounds, and
   consider compensated summation (Kahan) for reductions.
