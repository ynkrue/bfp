#include "bfp/cu/kernel/FP8_CudaManualKernel_Vectorized.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/utils.h"

// Vectorized DOT kernel:
// - Loads FP8 data as fp8x4 packs when aligned; falls back to scalar per-lane decode.
// - Caches per-block scale/bias in shared memory to reduce global reads.
// - Warp-level reductions minimize atomics; accumulation remains FP32.
namespace bfp::cu::kernel::vec
{
    using bfp::cu::ElementsPerThreadConfig;
    using bfp::cu::THREADS_PER_BLOCK;
    using bfp::cu::WARP_SIZE;
    using detail::f8;

    inline constexpr int elements_per_thr = ElementsPerThreadConfig::vectorized_dot;

    template<int BlockSize>
    __global__ void DOTKernelVectorized(std::size_t n,
                               const f8* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               const f8* __restrict__ y_elements,
                               const float* __restrict__ y_scales,
                               const float* __restrict__ y_biases,
                               float* __restrict__ result)
    {
        // handle blocksize elements per thread
        extern __shared__ float cta_sum[];

        const std::size_t tid = threadIdx.x;
        const std::size_t thread_elem_base =
            (static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid) * elements_per_thr;

        float val = 0.0f;

        // Walk elements_per_thr contiguous elements; reuse scale/bias within a tensor block.
        std::size_t idx = thread_elem_base;
        std::size_t remaining = elements_per_thr;
        while (remaining > 0 && idx < n) {
            const std::size_t tb_id = idx / BlockSize;
            const float x_scale = x_scales[tb_id];
            const float x_bias = x_biases[tb_id];
            const float y_scale = y_scales[tb_id];
            const float y_bias = y_biases[tb_id];

            const std::size_t block_end = (tb_id + 1) * BlockSize;
            const std::size_t chunk_end = block_end < n ? block_end : n;
            const std::size_t take = remaining < (chunk_end - idx) ? remaining : (chunk_end - idx);

        // Use packed FP8x4 loads when aligned and enough data remains; fall back to scalars.
        std::size_t off = 0;
        if (((idx & 0x3u) == 0) && take >= 4) {
            const std::size_t packed_limit = take & ~std::size_t(3);
#pragma unroll
            for (; off < packed_limit; off += 4) {
                const std::size_t elem_idx = idx + off;
                const __nv_fp8x4_e4m3 x4 = reinterpret_cast<const __nv_fp8x4_e4m3*>(x_elements + elem_idx)[0];
                const __nv_fp8x4_e4m3 y4 = reinterpret_cast<const __nv_fp8x4_e4m3*>(y_elements + elem_idx)[0];
                const float4 xf = static_cast<float4>(x4);
                const float4 yf = static_cast<float4>(y4);
                val += (x_scale * xf.x + x_bias) * (y_scale * yf.x + y_bias);
                val += (x_scale * xf.y + x_bias) * (y_scale * yf.y + y_bias);
                val += (x_scale * xf.z + x_bias) * (y_scale * yf.z + y_bias);
                val += (x_scale * xf.w + x_bias) * (y_scale * yf.w + y_bias);
            }
        }

#pragma unroll
        // tail handling
        for (; off < take; ++off) {
            const std::size_t elem_idx = idx + off;
            const float x = static_cast<float>(x_elements[elem_idx]);
            const float y = static_cast<float>(y_elements[elem_idx]);
            val += (x_scale * x + x_bias) * (y_scale * y + y_bias);
        }

        idx += take;
        remaining -= take;
    }
        __syncthreads();

        // reduce within each warp, only lane 0 write to smem
        val = detail::warpReduceSum(val);
        if ((tid & 31) == 0) cta_sum[tid >> 5] = val;
        __syncthreads();

        // reduce across warps
        float warp_val = (tid < blockDim.x / WARP_SIZE) ? cta_sum[tid] : 0.0f;
        warp_val = detail::warpReduceSum(warp_val);
        if (tid == 0) atomicAdd(result, warp_val);
    }


    template<int BlockSize>
    void launchDOTKernelVec(std::size_t n,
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
        const std::size_t num_ctas = (n + THREADS_PER_BLOCK * elements_per_thr - 1) / (THREADS_PER_BLOCK * elements_per_thr); // number of cuda thread blocks
        const std::size_t shared_bytes = THREADS_PER_BLOCK * sizeof(float);

        DOTKernelVectorized<BlockSize><<<num_ctas, THREADS_PER_BLOCK, shared_bytes>>>(n,
            detail::toDevicePtr(x_elements), x_scales, x_biases,
            detail::toDevicePtr(y_elements), y_scales, y_biases,
            result);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

#define INSTANTIATE_VECTORIZED_DOT(BLOCK_SIZE) \
    template void launchDOTKernelVec<BLOCK_SIZE>(std::size_t, const Float8_E4M3*, const float*, const float*, const Float8_E4M3*, const float*, const float*, float*);

    INSTANTIATE_VECTORIZED_DOT(2)
    INSTANTIATE_VECTORIZED_DOT(4)
    INSTANTIATE_VECTORIZED_DOT(8)
    INSTANTIATE_VECTORIZED_DOT(16)
    INSTANTIATE_VECTORIZED_DOT(32)
    INSTANTIATE_VECTORIZED_DOT(64)
    INSTANTIATE_VECTORIZED_DOT(128)
    INSTANTIATE_VECTORIZED_DOT(256)

#undef INSTANTIATE_VECTORIZED_DOT
}
