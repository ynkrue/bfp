#include "bfp/cu/kernel/FP8_CudaManualKernel_Vectorized.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/utils.h"

namespace bfp::cu::kernel::vec
{
    using bfp::cu::ElementsPerThreadConfig;
    using bfp::cu::THREADS_PER_BLOCK;
    using bfp::cu::WARP_SIZE;
    using detail::f8;

    inline constexpr int kVecPackWidth = 4;
    static_assert(ElementsPerThreadConfig::vectorized_dot > 0, "vectorized_dot must be positive");
    static_assert((ElementsPerThreadConfig::vectorized_dot % kVecPackWidth) == 0, "vectorized_dot must be a multiple of the vector width (4)");
    inline constexpr int kDotElementsPerThread = ElementsPerThreadConfig::vectorized_dot;
    inline constexpr int kPacksPerThread = kDotElementsPerThread / kVecPackWidth;
    inline constexpr std::size_t kElementsPerThreadVec =
        static_cast<std::size_t>(kPacksPerThread) * kVecPackWidth;
    inline constexpr std::size_t kThreadPackStride =
        static_cast<std::size_t>(THREADS_PER_BLOCK) * kVecPackWidth;
    inline constexpr std::size_t kElementsPerCtaVec =
        static_cast<std::size_t>(THREADS_PER_BLOCK) * kElementsPerThreadVec;

    template<int BlockSize>
    __global__ void dotKernel0(std::size_t n,
                               const __nv_fp8x4_e4m3* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               const __nv_fp8x4_e4m3* __restrict__ y_elements,
                               const float* __restrict__ y_scales,
                               const float* __restrict__ y_biases,
                               float* __restrict__ result)
    {
        extern __shared__ float cta_sum[];

        constexpr std::size_t ElementsPerCta = THREADS_PER_BLOCK * 4;

        const std::size_t tid = threadIdx.x;
        const f8* x_scalar = reinterpret_cast<const f8*>(x_elements);
        const f8* y_scalar = reinterpret_cast<const f8*>(y_elements);

        float thread_sum = 0.0f;
        const std::size_t grid_stride = static_cast<std::size_t>(gridDim.x) * ElementsPerCta;
        std::size_t cta_elem_offset = static_cast<std::size_t>(blockIdx.x) * ElementsPerCta;

        while (cta_elem_offset < n)
        {
            const std::size_t thread_elem_base = cta_elem_offset + tid * 4;
            if (thread_elem_base < n)
            {
                const bool has_full_pack = (thread_elem_base + 4) <= n;
                std::size_t cached_block = static_cast<std::size_t>(-1);
                float cached_x_scale = 0.0f;
                float cached_x_bias = 0.0f;
                float cached_y_scale = 0.0f;
                float cached_y_bias = 0.0f;

                if (has_full_pack)
                {
                    const std::size_t vec_idx = thread_elem_base / 4;
                    const float4 x_vals = static_cast<float4>(x_elements[vec_idx]);
                    const float4 y_vals = static_cast<float4>(y_elements[vec_idx]);
                    const float x_components[4] = {
                        x_vals.x, x_vals.y, x_vals.z, x_vals.w};
                    const float y_components[4] = {
                        y_vals.x, y_vals.y, y_vals.z, y_vals.w};

#pragma unroll
                    for (int lane = 0; lane < 4; ++lane)
                    {
                        const std::size_t elem_idx =
                            thread_elem_base + static_cast<std::size_t>(lane);
                        const std::size_t block_idx = elem_idx / BlockSize;
                        if (block_idx != cached_block)
                        {
                            cached_block = block_idx;
                            cached_x_scale = __ldg(x_scales + block_idx);
                            cached_x_bias = __ldg(x_biases + block_idx);
                            cached_y_scale = __ldg(y_scales + block_idx);
                            cached_y_bias = __ldg(y_biases + block_idx);
                        }
                        const float x_dec = fmaf(cached_x_scale, x_components[lane], cached_x_bias);
                        const float y_dec = fmaf(cached_y_scale, y_components[lane], cached_y_bias);
                        thread_sum = fmaf(x_dec, y_dec, thread_sum);
                    }
                }
                else
                {
#pragma unroll
                    for (int lane = 0; lane < 4; ++lane)
                    {
                        const std::size_t elem_idx =
                            thread_elem_base + static_cast<std::size_t>(lane);
                        if (elem_idx >= n)
                        {
                            continue;
                        }
                        const std::size_t block_idx = elem_idx / BlockSize;
                        if (block_idx != cached_block)
                        {
                            cached_block = block_idx;
                            cached_x_scale = __ldg(x_scales + block_idx);
                            cached_x_bias = __ldg(x_biases + block_idx);
                            cached_y_scale = __ldg(y_scales + block_idx);
                            cached_y_bias = __ldg(y_biases + block_idx);
                        }
                        const float x = static_cast<float>(x_scalar[elem_idx]);
                        const float y = static_cast<float>(y_scalar[elem_idx]);
                        const float x_dec = fmaf(cached_x_scale, x, cached_x_bias);
                        const float y_dec = fmaf(cached_y_scale, y, cached_y_bias);
                        thread_sum = fmaf(x_dec, y_dec, thread_sum);
                    }
                }
            }

            cta_elem_offset += grid_stride;
        }

        __syncthreads();

        thread_sum = detail::warpReduceSum(thread_sum);
        if ((tid & (WARP_SIZE - 1)) == 0)
        {
            cta_sum[tid >> 5] = thread_sum;
        }
        __syncthreads();

        float warp_val = (tid < blockDim.x / WARP_SIZE) ? cta_sum[tid] : 0.0f;
        warp_val = detail::warpReduceSum(warp_val);
        if (tid == 0)
        {
            atomicAdd(result, warp_val);
        }
    }

    template<int BlockSize>
    __global__ void dotKernel1(std::size_t n,
                               const __nv_fp8x4_e4m3* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               const __nv_fp8x4_e4m3* __restrict__ y_elements,
                               const float* __restrict__ y_scales,
                               const float* __restrict__ y_biases,
                               float* __restrict__ result)
    {
        constexpr std::size_t ElementsPerCta = kElementsPerCtaVec;
        static_assert(ElementsPerCta % BlockSize == 0, "CTA must cover a whole-number of tensor blocks");
        constexpr std::size_t BlocksPerCta = ElementsPerCta / BlockSize;
        constexpr std::size_t WarpCount = THREADS_PER_BLOCK / WARP_SIZE;

        extern __shared__ float shared_mem[];
        float* warp_sums = shared_mem;
        float* shared_x_scale = warp_sums + WarpCount;
        float* shared_x_bias = shared_x_scale + BlocksPerCta;
        float* shared_y_scale = shared_x_bias + BlocksPerCta;
        float* shared_y_bias = shared_y_scale + BlocksPerCta;

        const std::size_t tid = threadIdx.x;
        const f8* x_scalar = reinterpret_cast<const f8*>(x_elements);
        const f8* y_scalar = reinterpret_cast<const f8*>(y_elements);

        float thread_sum = 0.0f;
        const std::size_t grid_stride = static_cast<std::size_t>(gridDim.x) * ElementsPerCta;
        std::size_t cta_elem_offset = static_cast<std::size_t>(blockIdx.x) * ElementsPerCta;
        const std::size_t total_blocks = (n + BlockSize - 1) / BlockSize;

        while (cta_elem_offset < n)
        {
            const std::size_t cta_block_base = cta_elem_offset / BlockSize;
            const std::size_t blocks_remaining = total_blocks > cta_block_base ? (total_blocks - cta_block_base) : 0;
            const std::size_t blocks_this_cta =
                blocks_remaining < BlocksPerCta ? blocks_remaining : BlocksPerCta;
            for (std::size_t block = tid; block < blocks_this_cta; block += THREADS_PER_BLOCK)
            {
                const std::size_t global_block = cta_block_base + block;
                shared_x_scale[block] = __ldg(x_scales + global_block);
                shared_x_bias[block] = __ldg(x_biases + global_block);
                shared_y_scale[block] = __ldg(y_scales + global_block);
                shared_y_bias[block] = __ldg(y_biases + global_block);
            }
            __syncthreads();

            const std::size_t base_thread_offset = cta_elem_offset + tid * kVecPackWidth;
#pragma unroll
            for (int pack = 0; pack < kPacksPerThread; ++pack)
            {
                const std::size_t thread_elem_base =
                    base_thread_offset + static_cast<std::size_t>(pack) * kThreadPackStride;
                if (thread_elem_base >= n)
                {
                    break;
                }
                const bool has_full_pack = (thread_elem_base + kVecPackWidth) <= n;
                if (has_full_pack)
                {
                    const std::size_t vec_idx = thread_elem_base / kVecPackWidth;
                    const float4 x_vals = static_cast<float4>(x_elements[vec_idx]);
                    const float4 y_vals = static_cast<float4>(y_elements[vec_idx]);
                    const float x_components[4] = {x_vals.x, x_vals.y, x_vals.z, x_vals.w};
                    const float y_components[4] = {y_vals.x, y_vals.y, y_vals.z, y_vals.w};

#pragma unroll
                    for (int lane = 0; lane < 4; ++lane)
                    {
                        const std::size_t elem_idx = thread_elem_base + static_cast<std::size_t>(lane);
                        const std::size_t local_block = (elem_idx - cta_elem_offset) / BlockSize;
                        const float x_dec =
                            fmaf(shared_x_scale[local_block], x_components[lane], shared_x_bias[local_block]);
                        const float y_dec =
                            fmaf(shared_y_scale[local_block], y_components[lane], shared_y_bias[local_block]);
                        thread_sum = fmaf(x_dec, y_dec, thread_sum);
                    }
                }
                else
                {
#pragma unroll
                    for (int lane = 0; lane < 4; ++lane)
                    {
                        const std::size_t elem_idx = thread_elem_base + static_cast<std::size_t>(lane);
                        if (elem_idx >= n)
                        {
                            continue;
                        }
                        const std::size_t local_block = (elem_idx - cta_elem_offset) / BlockSize;
                        const float x = static_cast<float>(x_scalar[elem_idx]);
                        const float y = static_cast<float>(y_scalar[elem_idx]);
                        const float x_dec = fmaf(shared_x_scale[local_block], x, shared_x_bias[local_block]);
                        const float y_dec = fmaf(shared_y_scale[local_block], y, shared_y_bias[local_block]);
                        thread_sum = fmaf(x_dec, y_dec, thread_sum);
                    }
                }
            }

            __syncthreads();
            cta_elem_offset += grid_stride;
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
    __global__ void dotKernel2(std::size_t n,
                               const __nv_fp8x4_e4m3* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               const __nv_fp8x4_e4m3* __restrict__ y_elements,
                               const float* __restrict__ y_scales,
                               const float* __restrict__ y_biases,
                               float* __restrict__ result)
    {
        constexpr std::size_t ElementsPerCta = kElementsPerCtaVec;
        static_assert(ElementsPerCta % BlockSize == 0, "CTA must cover a whole-number of tensor blocks");
        constexpr std::size_t BlocksPerCta = ElementsPerCta / BlockSize;
        constexpr std::size_t WarpCount = THREADS_PER_BLOCK / WARP_SIZE;

        extern __shared__ float shared_mem[];
        float* warp_sums = shared_mem;
        float* shared_x_scale = warp_sums + WarpCount;
        float* shared_x_bias = shared_x_scale + BlocksPerCta;
        float* shared_y_scale = shared_x_bias + BlocksPerCta;
        float* shared_y_bias = shared_y_scale + BlocksPerCta;

        const std::size_t tid = threadIdx.x;
        const f8* x_scalar = reinterpret_cast<const f8*>(x_elements);
        const f8* y_scalar = reinterpret_cast<const f8*>(y_elements);

        float thread_sum = 0.0f;
        const std::size_t grid_stride = static_cast<std::size_t>(gridDim.x) * ElementsPerCta;
        std::size_t cta_elem_offset = static_cast<std::size_t>(blockIdx.x) * ElementsPerCta;
        const std::size_t total_blocks = (n + BlockSize - 1) / BlockSize;

        while (cta_elem_offset < n)
        {
            const std::size_t cta_block_base = cta_elem_offset / BlockSize;
            const std::size_t blocks_remaining = total_blocks > cta_block_base ? (total_blocks - cta_block_base) : 0;
            const std::size_t blocks_this_cta =
                blocks_remaining < BlocksPerCta ? blocks_remaining : BlocksPerCta;
            for (std::size_t block = tid; block < blocks_this_cta; block += THREADS_PER_BLOCK)
            {
                const std::size_t global_block = cta_block_base + block;
                shared_x_scale[block] = __ldg(x_scales + global_block);
                shared_x_bias[block] = __ldg(x_biases + global_block);
                shared_y_scale[block] = __ldg(y_scales + global_block);
                shared_y_bias[block] = __ldg(y_biases + global_block);
            }
            __syncthreads();

            const std::size_t base_thread_offset = cta_elem_offset + tid * kVecPackWidth;
#pragma unroll
            for (int pack = 0; pack < kPacksPerThread; ++pack)
            {
                const std::size_t thread_elem_base =
                    base_thread_offset + static_cast<std::size_t>(pack) * kThreadPackStride;
                if (thread_elem_base >= n)
                {
                    break;
                }
                const bool has_full_pack = (thread_elem_base + kVecPackWidth) <= n;
                if (has_full_pack)
                {
                    const std::size_t vec_idx = thread_elem_base / kVecPackWidth;
                    const float4 x_vals = static_cast<float4>(x_elements[vec_idx]);
                    const float4 y_vals = static_cast<float4>(y_elements[vec_idx]);
                    const float x_components[4] = {x_vals.x, x_vals.y, x_vals.z, x_vals.w};
                    const float y_components[4] = {y_vals.x, y_vals.y, y_vals.z, y_vals.w};

#pragma unroll
                    for (int lane = 0; lane < 4; ++lane)
                    {
                        const std::size_t elem_idx = thread_elem_base + static_cast<std::size_t>(lane);
                        const std::size_t local_block = (elem_idx - cta_elem_offset) / BlockSize;
                        const float x_dec =
                            __fmaf_rn(shared_x_scale[local_block], x_components[lane], shared_x_bias[local_block]);
                        const float y_dec =
                            __fmaf_rn(shared_y_scale[local_block], y_components[lane], shared_y_bias[local_block]);
                        thread_sum += x_dec * y_dec;
                    }
                }
                else
                {
#pragma unroll
                    for (int lane = 0; lane < 4; ++lane)
                    {
                        const std::size_t elem_idx = thread_elem_base + static_cast<std::size_t>(lane);
                        if (elem_idx >= n)
                        {
                            continue;
                        }
                        const std::size_t local_block = (elem_idx - cta_elem_offset) / BlockSize;
                        const float x = static_cast<float>(x_scalar[elem_idx]);
                        const float y = static_cast<float>(y_scalar[elem_idx]);
                        const float x_dec = __fmaf_rn(shared_x_scale[local_block], x, shared_x_bias[local_block]);
                        const float y_dec = __fmaf_rn(shared_y_scale[local_block], y, shared_y_bias[local_block]);
                        thread_sum += x_dec * y_dec;
                    }
                }
            }

            __syncthreads();
            cta_elem_offset += grid_stride;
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

        constexpr std::size_t elements_per_cta = kElementsPerCtaVec;
        static_assert(elements_per_cta % BlockSize == 0, "CTA size must be divisible by BlockSize");
        constexpr std::size_t blocks_per_cta = elements_per_cta / BlockSize;
        constexpr std::size_t warp_count = THREADS_PER_BLOCK / WARP_SIZE;
        const std::size_t num_ctas =
            (n + elements_per_cta - 1) / elements_per_cta;
        const std::size_t shared_kernel0 = THREADS_PER_BLOCK * sizeof(float);
        const std::size_t shared_kernel1 =
            (warp_count + 4 * blocks_per_cta) * sizeof(float);

        const __nv_fp8x4_e4m3* packed_x = detail::toPackedDevicePtr(x_elements);
        const __nv_fp8x4_e4m3* packed_y = detail::toPackedDevicePtr(y_elements);

        // vec::dotKernel0<BlockSize><<<num_ctas, THREADS_PER_BLOCK, shared_kernel0, stream>>>(n,
        vec::dotKernel2<BlockSize><<<num_ctas, THREADS_PER_BLOCK, shared_kernel1>>>(n,
                                                                                    packed_x, x_scales, x_biases,
                                                                                    packed_y, y_scales, y_biases, result);

        BFP_CUDA_CHECK(cudaGetLastError());
    }

#define INSTANTIATE_VECTORISE(BLOCK_SIZE) \
    template void launchDOTKernelVec<BLOCK_SIZE>(std::size_t, const Float8_E4M3*, const float*, const float*, const Float8_E4M3*, const float*, const float*, float*);

    INSTANTIATE_VECTORISE(2)
    INSTANTIATE_VECTORISE(4)
    INSTANTIATE_VECTORISE(8)
    INSTANTIATE_VECTORISE(16)
    INSTANTIATE_VECTORISE(32)
    INSTANTIATE_VECTORISE(64)
    INSTANTIATE_VECTORISE(128)
    INSTANTIATE_VECTORISE(256)

#undef INSTANTIATE_VECTORISE
}
