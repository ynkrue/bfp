#include "bfp/cu/kernel/FP8_CudaManualKernel_Optimized.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/utils.h"

namespace bfp::cu::kernel::opt
{
    using bfp::cu::THREADS_PER_BLOCK;
    using bfp::cu::ELEMENTS_PER_THREAD;
    using bfp::cu::WARP_SIZE;
    using detail::f8;

    namespace
    {
        __global__ void reducePartialSumsKernel(const float* __restrict__ partials,
                                                std::size_t count,
                                                float* __restrict__ result)
        {
            if (count == 0)
            {
                if (threadIdx.x == 0)
                {
                    result[0] = 0.0f;
                }
                return;
            }

            constexpr std::size_t WarpCount = THREADS_PER_BLOCK / WARP_SIZE;
            __shared__ float warp_sums[WarpCount];

            float thread_sum = 0.0f;
            for (std::size_t idx = threadIdx.x; idx < count; idx += blockDim.x)
            {
                thread_sum += partials[idx];
            }

            thread_sum = detail::warpReduceSum(thread_sum);
            if ((threadIdx.x & (WARP_SIZE - 1)) == 0)
            {
                warp_sums[threadIdx.x / WARP_SIZE] = thread_sum;
            }
            __syncthreads();

            float warp_val = (threadIdx.x < WarpCount) ? warp_sums[threadIdx.x] : 0.0f;
            warp_val = detail::warpReduceSum(warp_val);

            if (threadIdx.x == 0)
            {
                result[0] = warp_val;
            }
        }
    } // namespace

    template<int BlockSize>
    __global__ void dotKernel0(std::size_t n,
                               const __nv_fp8x4_e4m3* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               const __nv_fp8x4_e4m3* __restrict__ y_elements,
                               const float* __restrict__ y_scales,
                               const float* __restrict__ y_biases,
                               float* __restrict__ partial_vec)
    {
        constexpr std::size_t ElementsPerCta = THREADS_PER_BLOCK * 4;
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

        while (cta_elem_offset < n)
        {
            const std::size_t cta_block_base = cta_elem_offset / BlockSize;
            for (std::size_t block = tid; block < BlocksPerCta; block += THREADS_PER_BLOCK)
            {
                const std::size_t global_block = cta_block_base + block;
                shared_x_scale[block] = __ldg(x_scales + global_block);
                shared_x_bias[block] = __ldg(x_biases + global_block);
                shared_y_scale[block] = __ldg(y_scales + global_block);
                shared_y_bias[block] = __ldg(y_biases + global_block);
            }
            __syncthreads();

            const std::size_t thread_elem_base = cta_elem_offset + tid * 4;
            const bool has_full_pack = (thread_elem_base + 4) <= n;
            if (has_full_pack)
            {
                const std::size_t vec_idx = thread_elem_base / 4;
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
            else if (thread_elem_base < n)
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
        if (tid == 0) partial_vec[blockIdx.x] = warp_val;
    }

    template<int BlockSize>
    void launchDotKernelOpt(std::size_t n,
                            const Float8_E4M3* x_elements,
                            const float* x_scales,
                            const float* x_biases,
                            const Float8_E4M3* y_elements,
                            const float* y_scales,
                            const float* y_biases,
                            float* partial_vec)
    {
        if (n == 0)
            return;

        constexpr std::size_t elements_per_cta = THREADS_PER_BLOCK * 4;
        static_assert(elements_per_cta % BlockSize == 0, "CTA size must be divisible by BlockSize");
        constexpr std::size_t blocks_per_cta = elements_per_cta / BlockSize;
        constexpr std::size_t warp_count = THREADS_PER_BLOCK / WARP_SIZE;
        const std::size_t num_ctas =
            (n + elements_per_cta - 1) / elements_per_cta;
        const std::size_t shared_kernel =
            (warp_count + 4 * blocks_per_cta) * sizeof(float);

        const __nv_fp8x4_e4m3* packed_x = detail::toPackedDevicePtr(x_elements);
        const __nv_fp8x4_e4m3* packed_y = detail::toPackedDevicePtr(y_elements);

        opt::dotKernel0<BlockSize><<<num_ctas, THREADS_PER_BLOCK, shared_kernel>>>(n,
            packed_x, x_scales, x_biases,
            packed_y, y_scales, y_biases, partial_vec);

        reducePartialSumsKernel<<<1, THREADS_PER_BLOCK>>>(partial_vec, num_ctas, partial_vec);

        BFP_CUDA_CHECK(cudaGetLastError());
    }

    template void launchDotKernelOpt<2>(std::size_t,
                                        const Float8_E4M3*,
                                        const float*,
                                        const float*,
                                        const Float8_E4M3*,
                                        const float*,
                                        const float*,
                                        float*);
    template void launchDotKernelOpt<4>(std::size_t,
                                        const Float8_E4M3*,
                                        const float*,
                                        const float*,
                                        const Float8_E4M3*,
                                        const float*,
                                        const float*,
                                        float*);
    template void launchDotKernelOpt<8>(std::size_t,
                                        const Float8_E4M3*,
                                        const float*,
                                        const float*,
                                        const Float8_E4M3*,
                                        const float*,
                                        const float*,
                                        float*);
    template void launchDotKernelOpt<16>(std::size_t,
                                         const Float8_E4M3*,
                                         const float*,
                                         const float*,
                                         const Float8_E4M3*,
                                         const float*,
                                         const float*,
                                         float*);
    template void launchDotKernelOpt<32>(std::size_t,
                                         const Float8_E4M3*,
                                         const float*,
                                         const float*,
                                         const Float8_E4M3*,
                                         const float*,
                                         const float*,
                                         float*);
    template void launchDotKernelOpt<64>(std::size_t,
                                         const Float8_E4M3*,
                                         const float*,
                                         const float*,
                                         const Float8_E4M3*,
                                         const float*,
                                         const float*,
                                         float*);
    template void launchDotKernelOpt<128>(std::size_t,
                                          const Float8_E4M3*,
                                          const float*,
                                          const float*,
                                          const Float8_E4M3*,
                                          const float*,
                                          const float*,
                                          float*);
    template void launchDotKernelOpt<256>(std::size_t,
                                          const Float8_E4M3*,
                                          const float*,
                                          const float*,
                                          const Float8_E4M3*,
                                          const float*,
                                          const float*,
                                          float*);
}
