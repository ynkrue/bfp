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

    inline constexpr int pack_width = 4;
    static_assert((ElementsPerThreadConfig::vectorized_dot % pack_width) == 0, "vectorized_dot must be a multiple of the vector width (4)");

    inline constexpr int packs_per_thr = ElementsPerThreadConfig::vectorized_dot / pack_width;
    inline constexpr std::size_t thr_pack_stride = THREADS_PER_BLOCK * pack_width;
    inline constexpr std::size_t elements_per_cta = THREADS_PER_BLOCK * packs_per_thr * pack_width;

    // Helpers kept small and inlined to stay off the hot path cost-wise.
    template<int BlockSize>
    __device__ __forceinline__ void load_tensor_block_params(std::size_t tid,
                                                             std::size_t blocks_this_cta,
                                                             std::size_t cta_block_base,
                                                             const float* x_scales, const float* x_biases,
                                                             const float* y_scales, const float* y_biases,
                                                             float* sh_x_scale, float* sh_x_bias,
                                                             float* sh_y_scale, float* sh_y_bias)
    {
        for (std::size_t block = tid; block < blocks_this_cta; block += THREADS_PER_BLOCK)
        {
            const std::size_t global_block = cta_block_base + block;
            sh_x_scale[block] = __ldg(x_scales + global_block);
            sh_x_bias[block] = __ldg(x_biases + global_block);
            sh_y_scale[block] = __ldg(y_scales + global_block);
            sh_y_bias[block] = __ldg(y_biases + global_block);
        }
    }

    template<int BlockSize>
    __device__ __forceinline__ float accumulate_full_pack(std::size_t thread_elem_base,
                                                          std::size_t cta_elem_base,
                                                          const __nv_fp8x4_e4m3* x_packed,
                                                          const __nv_fp8x4_e4m3* y_packed,
                                                          const float* sh_x_scale, const float* sh_x_bias,
                                                          const float* sh_y_scale, const float* sh_y_bias)
    {
        const std::size_t vec_idx = thread_elem_base / pack_width;
        const float4 x_vals = static_cast<float4>(x_packed[vec_idx]);
        const float4 y_vals = static_cast<float4>(y_packed[vec_idx]);
        const float x_comp[4] = {x_vals.x, x_vals.y, x_vals.z, x_vals.w};
        const float y_comp[4] = {y_vals.x, y_vals.y, y_vals.z, y_vals.w};

        float acc = 0.0f;
#pragma unroll
        for (int lane = 0; lane < pack_width; ++lane)
        {
            const std::size_t elem_idx = thread_elem_base + static_cast<std::size_t>(lane);
            const std::size_t tensor_block_local = (elem_idx - cta_elem_base) / BlockSize;
            const float x_dec =
                __fmaf_rn(sh_x_scale[tensor_block_local], x_comp[lane], sh_x_bias[tensor_block_local]);
            const float y_dec =
                __fmaf_rn(sh_y_scale[tensor_block_local], y_comp[lane], sh_y_bias[tensor_block_local]);
            acc = __fmaf_rn(x_dec, y_dec, acc);
        }
        return acc;
    }

    template<int BlockSize>
    __device__ __forceinline__ float accumulate_tail(std::size_t thread_elem_base,
                                                     std::size_t n,
                                                     std::size_t cta_elem_base,
                                                     const f8* x_scalar,
                                                     const f8* y_scalar,
                                                     const float* sh_x_scale, const float* sh_x_bias,
                                                     const float* sh_y_scale, const float* sh_y_bias)
    {
        float acc = 0.0f;
#pragma unroll
        for (int lane = 0; lane < pack_width; ++lane)
        {
            const std::size_t elem_idx = thread_elem_base + static_cast<std::size_t>(lane);
            if (elem_idx >= n)
            {
                break;
            }
            const std::size_t tensor_block_local = (elem_idx - cta_elem_base) / BlockSize;
            const float x_dec =
                __fmaf_rn(sh_x_scale[tensor_block_local], static_cast<float>(x_scalar[elem_idx]), sh_x_bias[tensor_block_local]);
            const float y_dec =
                __fmaf_rn(sh_y_scale[tensor_block_local], static_cast<float>(y_scalar[elem_idx]), sh_y_bias[tensor_block_local]);
            acc = __fmaf_rn(x_dec, y_dec, acc);
        }
        return acc;
    }

    template<int BlockSize>
    __global__ void DOTKernelVectorized(std::size_t n,
                               const __nv_fp8x4_e4m3* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               const __nv_fp8x4_e4m3* __restrict__ y_elements,
                               const float* __restrict__ y_scales,
                               const float* __restrict__ y_biases,
                               float* __restrict__ result)
    {
        static_assert(elements_per_cta % BlockSize == 0, "CTA must cover a whole-number of tensor blocks");
        constexpr std::size_t TensorBlock_per_cta = elements_per_cta / BlockSize;
        constexpr std::size_t WarpCount = THREADS_PER_BLOCK / WARP_SIZE;

        extern __shared__ float warp_sums[];

        float* shared_x_scale = warp_sums + WarpCount;
        float* shared_x_bias = shared_x_scale + TensorBlock_per_cta;
        float* shared_y_scale = shared_x_bias + TensorBlock_per_cta;
        float* shared_y_bias = shared_y_scale + TensorBlock_per_cta;

        const std::size_t tid = threadIdx.x;
        const f8* x_scalar = reinterpret_cast<const f8*>(x_elements);
        const f8* y_scalar = reinterpret_cast<const f8*>(y_elements);

        float thread_sum = 0.0f;
        const std::size_t grid_stride = static_cast<std::size_t>(gridDim.x) * elements_per_cta;
        std::size_t cta_elem_base = static_cast<std::size_t>(blockIdx.x) * elements_per_cta;
        const std::size_t total_blocks = (n + BlockSize - 1) / BlockSize;

        while (cta_elem_base < n)
        {
            const std::size_t cta_block_base = cta_elem_base / BlockSize;
            const std::size_t blocks_remaining = total_blocks > cta_block_base ? (total_blocks - cta_block_base) : 0;
            const std::size_t blocks_this_cta =
                blocks_remaining < TensorBlock_per_cta ? blocks_remaining : TensorBlock_per_cta;

            load_tensor_block_params<BlockSize>(tid, blocks_this_cta, cta_block_base,
                                                x_scales, x_biases, y_scales, y_biases,
                                                shared_x_scale, shared_x_bias, shared_y_scale, shared_y_bias);
            __syncthreads();

            const std::size_t thread_base_elem = cta_elem_base + tid * pack_width;
#pragma unroll
            for (int pack = 0; pack < packs_per_thr; ++pack)
            {
                const std::size_t elem_base =
                    thread_base_elem + static_cast<std::size_t>(pack) * thr_pack_stride;
                if (elem_base >= n)
                {
                    break;
                }

                if ((elem_base + pack_width) <= n)
                {
                    thread_sum += accumulate_full_pack<BlockSize>(elem_base, cta_elem_base,
                                                                  x_elements, y_elements,
                                                                  shared_x_scale, shared_x_bias,
                                                                  shared_y_scale, shared_y_bias);
                }
                else
                {
                    thread_sum += accumulate_tail<BlockSize>(elem_base, n, cta_elem_base,
                                                             x_scalar, y_scalar,
                                                             shared_x_scale, shared_x_bias,
                                                             shared_y_scale, shared_y_bias);
                }
            }

            __syncthreads();
            cta_elem_base += grid_stride;
        }

        thread_sum = detail::warpReduceSum(thread_sum);
        if ((tid & (WARP_SIZE - 1)) == 0)
        {
            warp_sums[tid >> 5] = thread_sum;
        }
        __syncthreads();

        float warp_val = (tid < blockDim.x / WARP_SIZE) ? warp_sums[tid] : 0.0f;
        warp_val = detail::warpReduceSum(warp_val);
        if (tid == 0)
        {
            atomicAdd(result, warp_val);
        }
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
        if (n == 0)
            return;

        static_assert(elements_per_cta % BlockSize == 0, "CTA size must be divisible by BlockSize");
        constexpr std::size_t blocks_per_cta = elements_per_cta / BlockSize;
        constexpr std::size_t warp_count = THREADS_PER_BLOCK / WARP_SIZE;
        const std::size_t num_ctas =
            (n + elements_per_cta - 1) / elements_per_cta;
        const std::size_t shared_kernel =
            (warp_count + 4 * blocks_per_cta) * sizeof(float);

        const __nv_fp8x4_e4m3* packed_x = detail::toPackedDevicePtr(x_elements);
        const __nv_fp8x4_e4m3* packed_y = detail::toPackedDevicePtr(y_elements);

        vec::DOTKernelVectorized<BlockSize><<<num_ctas, THREADS_PER_BLOCK, shared_kernel>>>(n,
                                                                                             packed_x, x_scales, x_biases,
                                                                                             packed_y, y_scales, y_biases, result);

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
