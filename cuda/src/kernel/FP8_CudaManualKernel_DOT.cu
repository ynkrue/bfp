#include "bfp/cu/kernel/FP8_CudaManualKernel.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/utils.h"

// Baseline manual DOT kernel:
// - One element (or tail) per thread, single CTA reduction in shared memory.
// - No vectorised loads, no block-level scale caching; correctness-first path.
// - Accumulation is FP32; alpha/beta semantics are handled at the call site.

namespace bfp::cu::kernel::manual
{
    using bfp::cu::THREADS_PER_BLOCK;

    /**
     * @brief Manual FP8 block dot product (shared-memory reduction).
     *
     * Uses one CTA-wide reduction with per-thread accumulation of a single
     * element, then reduces in shared memory (warp-reduced for efficiency).
     * This is the baseline manual implementation (no extra vectorisation or
     * balanced work-per-thread tweaks).
     */
    template<int BlockSize>
    __global__ void DOTKernelManual(std::size_t n,
                                    const f8* __restrict__ x_elements,
                                    const float* __restrict__ x_scales,
                                    const float* __restrict__ x_biases,
                                    const f8* __restrict__ y_elements,
                                    const float* __restrict__ y_scales,
                                    const float* __restrict__ y_biases,
                                    float* __restrict__ result)
    {
        extern __shared__ float cta_sum[];

        const std::size_t tid = threadIdx.x;
        const std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

        if (idx >= n)
        {
            cta_sum[tid] = 0.0f;
        }
        else
        {
            const std::size_t block_id = idx / BlockSize;
            const float x = static_cast<float>(x_elements[idx]);
            const float y = static_cast<float>(y_elements[idx]);
            cta_sum[tid] = (x_scales[block_id] * x + x_biases[block_id]) *
                           (y_scales[block_id] * y + y_biases[block_id]);
        }
        __syncthreads();

        for (std::size_t stride = blockDim.x / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride)
            {
                cta_sum[tid] += cta_sum[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0)
        {
            atomicAdd(result, cta_sum[0]);
        }
    }

    template<int BlockSize>
    void launchDOTKernelManual(std::size_t n,
                               const Float8_E4M3* x_elements,
                               const float* x_scales,
                               const float* x_biases,
                               const Float8_E4M3* y_elements,
                               const float* y_scales,
                               const float* y_biases,
                               float* result)
    {
        if (n == 0)
            return;

        const std::size_t num_ctas =
            (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        const std::size_t shared_bytes = THREADS_PER_BLOCK * sizeof(float);

        DOTKernelManual<BlockSize><<<num_ctas, THREADS_PER_BLOCK, shared_bytes>>>(
            n,
            detail::toDevicePtr(x_elements), x_scales, x_biases,
            detail::toDevicePtr(y_elements), y_scales, y_biases,
            result);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

#define INSTANTIATE_MANUAL_DOT(BLOCK_SIZE)                                                                                                                \
    template void launchDOTKernelManual<BLOCK_SIZE>(std::size_t, const Float8_E4M3*, const float*, const float*, const Float8_E4M3*, const float*, const float*, float*);

    INSTANTIATE_MANUAL_DOT(2)
    INSTANTIATE_MANUAL_DOT(4)
    INSTANTIATE_MANUAL_DOT(8)
    INSTANTIATE_MANUAL_DOT(16)
    INSTANTIATE_MANUAL_DOT(32)
    INSTANTIATE_MANUAL_DOT(64)
    INSTANTIATE_MANUAL_DOT(128)
    INSTANTIATE_MANUAL_DOT(256)

#undef INSTANTIATE_MANUAL_DOT
} // namespace bfp::cu::kernel::manual
