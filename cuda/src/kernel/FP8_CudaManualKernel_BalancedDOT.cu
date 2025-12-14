#include "bfp/cu/kernel/FP8_CudaManualKernel_Balanced.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/utils.h"

// Balanced DOT kernel:
// - Each thread chews multiple elements (`ELEMENTS_PER_THREAD`) to hide latency.
// - Per-thread accumulation in registers, warp-level reduction, then CTA-level reduction.
// - Uses the same scale/bias lookup as the manual path but fewer atomics.
namespace bfp::cu::kernel::balance
{
    using bfp::cu::THREADS_PER_BLOCK;
    using bfp::cu::WARP_SIZE;
    using bfp::cu::ElementsPerThreadConfig;

    inline constexpr int kDotElementsPerThread = ElementsPerThreadConfig::balanced_dot;

    // Balanced dot kernel: vectorized per-thread accumulation and warp-level reduction.
    template<int BlockSize>
    __global__ void DOTKernelBalanced(std::size_t n,
                                      const f8* __restrict__ x_elements,
                                      const float* __restrict__ x_scales,
                                      const float* __restrict__ x_biases,
                                      const f8* __restrict__ y_elements,
                                      const float* __restrict__ y_scales,
                                      const float* __restrict__ y_biases,
                                      float* __restrict__ result)
    {
        extern __shared__ float cta_sum[];

        std::size_t tid = threadIdx.x;
        std::size_t i = blockIdx.x * blockDim.x * kDotElementsPerThread + threadIdx.x;

        cta_sum[tid] = 0;
        
        #pragma unroll
        for (std::size_t j = 0; j < kDotElementsPerThread; ++j) {
            std::size_t idx = i + j * blockDim.x;
            if (idx < n) {
                std::size_t tb_id = idx / BlockSize;
                    float x = static_cast<float>(x_elements[idx]);
                    float y = static_cast<float>(y_elements[idx]);
                    cta_sum[tid] += (x_scales[tb_id] * x + x_biases[tb_id]) * (y_scales[tb_id] * y + y_biases[tb_id]);
            }
        }
        
        __syncthreads();

        // Do reduction in shared memory
        // The stride double each iteration (1,2,4,8,...)
        for (std::size_t s=blockDim.x/2; s > 0; s >>= 1) {
            if (tid < s) {
                cta_sum[tid] += cta_sum[tid + s];
            }
            __syncthreads();
        }

        // if (tid == 0) result[blockIdx.x] = cta_sum[0];
        if (tid == 0) atomicAdd(result, cta_sum[0]);
    }

    // warp reduction
    template<int BlockSize>
    __global__ void dotKernel1(std::size_t n,
                               const f8* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               const f8* __restrict__ y_elements,
                               const float* __restrict__ y_scales,
                               const float* __restrict__ y_biases,
                               float* __restrict__ result)
    {
        extern __shared__ float cta_sum[];

        std::size_t tid = threadIdx.x;
        std::size_t i = blockIdx.x * blockDim.x * kDotElementsPerThread + threadIdx.x;

        cta_sum[tid] = 0;
        
        #pragma unroll
        for (std::size_t j = 0; j < kDotElementsPerThread; ++j) {
            std::size_t idx = i + j * blockDim.x;
            if (idx < n) {
                std::size_t tb_id = idx / BlockSize;
                float x = static_cast<float>(x_elements[idx]);
                float y = static_cast<float>(y_elements[idx]);
                cta_sum[tid] += (x_scales[tb_id] * x + x_biases[tb_id]) * (y_scales[tb_id] * y + y_biases[tb_id]);
            }
        }
        
        __syncthreads();

        // Do reduction in shared memory
        // The stride double each iteration (1,2,4,8,...)
        for (std::size_t s=blockDim.x/2; s > 32; s >>= 1) {
            if (tid < s) {
                cta_sum[tid] += cta_sum[tid + s];
            }
            __syncthreads();
        }

        if (tid < 32) detail::warpReduceShared(cta_sum, tid);

        // if (tid == 0) result[blockIdx.x] = cta_sum[0];
        if (tid == 0) atomicAdd(result, cta_sum[0]);
    }

    // warp reduction in register
    template<int BlockSize>
    __global__ void dotKernel2(std::size_t n,
                               const f8* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               const f8* __restrict__ y_elements,
                               const float* __restrict__ y_scales,
                               const float* __restrict__ y_biases,
                               float* __restrict__ result)
    {
        extern __shared__ float cta_sum[];

        std::size_t tid = threadIdx.x;
        std::size_t i = blockIdx.x * blockDim.x * kDotElementsPerThread + threadIdx.x;

        float val = 0.0f;

#pragma unroll
        for (std::size_t j = 0; j < kDotElementsPerThread; ++j) {
            std::size_t idx = i + j * blockDim.x;
            if (idx < n) {
                std::size_t tb_id = idx / BlockSize;
                float x = static_cast<float>(x_elements[idx]);
                float y = static_cast<float>(y_elements[idx]);
                val += (x_scales[tb_id] * x + x_biases[tb_id]) * (y_scales[tb_id] * y + y_biases[tb_id]);
            }
        }
        __syncthreads();

        // reduce within each warp, only lane 0 write to smem
        val = detail::warpReduceSum(val);
        if ((tid & 31) == 0) cta_sum[tid >> 5] = val;
        __syncthreads();

        // reduce across warps
        float warp_val = (tid < blockDim.x / WARP_SIZE) ? cta_sum[tid] : 0.0f;
        warp_val = detail::warpReduceSum(warp_val);
        // if (tid == 0) result[blockIdx.x] = warp_val;
        if (tid == 0) atomicAdd(result, warp_val);
    }

    template<int BlockSize>
    void launchDOTKernelBalanced(std::size_t n,
                         const Float8_E4M3* x_elements,
                         const float* x_scales,
                         const float* x_biases,
                         const Float8_E4M3* y_elements,
                         const float* y_scales,
                         const float* y_biases,
                         float* result)
    {
        if (n == 0) return;
        
        // define gpu layout
        const std::size_t num_ctas = (n + THREADS_PER_BLOCK * kDotElementsPerThread - 1) / (THREADS_PER_BLOCK * kDotElementsPerThread); // number of cuda thread blocks
        const std::size_t shared_bytes = THREADS_PER_BLOCK * sizeof(float);

        DOTKernelBalanced<BlockSize><<<num_ctas, THREADS_PER_BLOCK, shared_bytes>>>(n,
            detail::toDevicePtr(x_elements), x_scales, x_biases,
            detail::toDevicePtr(y_elements), y_scales, y_biases,
            result);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

#define INSTANTIATE_BALANCED_DOT(BLOCK_SIZE)                                                                                                             \
    template void launchDOTKernelBalanced<BLOCK_SIZE>(std::size_t, const Float8_E4M3*, const float*, const float*, const Float8_E4M3*, const float*, const float*, float*); \

    INSTANTIATE_BALANCED_DOT(2)
    INSTANTIATE_BALANCED_DOT(4)
    INSTANTIATE_BALANCED_DOT(8)
    INSTANTIATE_BALANCED_DOT(16)
    INSTANTIATE_BALANCED_DOT(32)
    INSTANTIATE_BALANCED_DOT(64)
    INSTANTIATE_BALANCED_DOT(128)
    INSTANTIATE_BALANCED_DOT(256)

#undef INSTANTIATE_BALANCED_DOT
}
