#include "bfp/cu/kernel/FP8_CudaKernel.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/utils.h"

namespace bfp::cu::kernel::l1
{
    using cu::THREADS_PER_BLOCK;
    using cu::WARP_SIZE;
    using kernel::detail::f8;
    using kernel::detail::toDevicePtr;

    template<int BlockSize>
    __global__ void scaleKernel(std::size_t tensorBlockCount,
                                std::size_t n,
                                float* __restrict__ x_scales,
                                float* __restrict__ x_biases,
                                const float* __restrict__ alpha)
    {
        const std::size_t threadId = threadIdx.x + blockIdx.x * blockDim.x;
        const std::size_t totalThreads = gridDim.x * blockDim.x;
        for (std::size_t i = threadId; i < tensorBlockCount; i += totalThreads)
        {
            if (i < tensorBlockCount)
            {
                x_scales[i] *= (*alpha);
                x_biases[i] *= (*alpha);
            }
        }
        __syncthreads();
    }

    template<int BlockSize>
    __global__ void axpyKernel(std::size_t tensorBlockCount,
                               std::size_t n,
                               const f8* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               f8* __restrict__ y_elements,
                               float* __restrict__ y_scales,
                               float* __restrict__ y_biases,
                               const float* __restrict__ alpha)
    {

        const std::size_t warpsPerCudaBlock = blockDim.x / WARP_SIZE;
        const std::size_t warpId = threadIdx.x / WARP_SIZE;
        const std::size_t lane = threadIdx.x & (WARP_SIZE - 1);
        const std::size_t warpStride = gridDim.x * warpsPerCudaBlock;

        for (std::size_t tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            if (tensorBlock < tensorBlockCount)
            {
                const std::size_t blockStart = tensorBlock * BlockSize;

                const float scale_x = x_scales[tensorBlock];
                const float bias_x = x_biases[tensorBlock];
                const float scale_y = y_scales[tensorBlock];
                const float bias_y = y_biases[tensorBlock];

                const float new_scale = (*alpha) * scale_x + scale_y;
                const float inv_scale = 1.f / new_scale;
                const float new_bias = bias_y + (*alpha) * bias_x;
                const float scale_x_alpha = scale_x * (*alpha);
                if (lane == 0)
                {
                    y_biases[tensorBlock] = new_bias;
                    y_scales[tensorBlock] = new_scale;
                }

                for (std::size_t local = lane; local < BlockSize; local += WARP_SIZE)
                {
                    const std::size_t idx = blockStart + local;
                    if (idx < n)
                    {
                        const float x_val = static_cast<float>(x_elements[idx]) * scale_x_alpha;
                        const float y_val = static_cast<float>(y_elements[idx]) * scale_y;
                        y_elements[idx] = static_cast<f8>((x_val + y_val) * inv_scale);
                    }
                }
            }
            __syncthreads();
        }
    }

    template<int BlockSize>
    __global__ void copyKernel(std::size_t tensorBlockCount,
                               std::size_t n,
                               const f8* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               f8* __restrict__ y_elements,
                               float* __restrict__ y_scales,
                               float* __restrict__ y_biases)
    {
        const std::size_t warpsPerCudaBlock = blockDim.x / WARP_SIZE;
        const std::size_t warpId = threadIdx.x / WARP_SIZE;
        const std::size_t lane = threadIdx.x & (WARP_SIZE - 1);
        const std::size_t warpStride = gridDim.x * warpsPerCudaBlock;

        for (std::size_t tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            if (tensorBlock < tensorBlockCount)
            {
                const std::size_t blockStart = tensorBlock * BlockSize;

                y_scales[tensorBlock] = x_scales[tensorBlock];
                y_biases[tensorBlock] = x_biases[tensorBlock];

                for (std::size_t local = lane; local < BlockSize; local += WARP_SIZE)
                {
                    const std::size_t idx = blockStart + local;
                    if (idx < n)
                    {
                        y_elements[idx] = x_elements[idx];
                    }
                }
            }
        }
        __syncthreads();
    }

    template<int BlockSize>
    __global__ void swapKernel(std::size_t tensorBlockCount,
                               std::size_t n,
                               f8* __restrict__ x_elements,
                               float* __restrict__ x_scales,
                               float* __restrict__ x_biases,
                               f8* __restrict__ y_elements,
                               float* __restrict__ y_scales,
                               float* __restrict__ y_biases)
    {

        const std::size_t warpsPerCudaBlock = blockDim.x / WARP_SIZE; // warps per CUDA thread block
        const std::size_t warpId = threadIdx.x / WARP_SIZE;           // warp slot inside this block
        const std::size_t lane = threadIdx.x & (WARP_SIZE - 1);       // lane within the warp
        const std::size_t warpStride = gridDim.x * warpsPerCudaBlock; // next tensor block handled by this warp        = total number of warps

        // Grid-stride loop so the warp can process multiple tensor blocks.
        for (std::size_t tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId; // tensorBlock = the "index" of my warp
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            if (tensorBlock < tensorBlockCount)
            {
                const std::size_t blockStart = tensorBlock * BlockSize;

                const float y_scale = y_scales[tensorBlock];
                const float y_bias = y_biases[tensorBlock];

                y_scales[tensorBlock] = x_scales[tensorBlock];
                y_biases[tensorBlock] = x_biases[tensorBlock];

                x_scales[tensorBlock] = y_scale;
                x_biases[tensorBlock] = y_bias;

                for (std::size_t local = lane; local < BlockSize; local += WARP_SIZE)

                {
                    const std::size_t idx = blockStart + local;
                    if (idx < n)
                    {
                        f8 temp = y_elements[idx];
                        y_elements[idx] = x_elements[idx];
                        x_elements[idx] = temp;
                    }
                }
            }
        }
        __syncthreads();
    }

    template<int BlockSize>
    void launchScaleKernel(std::size_t n,
                           float* x_scales,
                           float* x_biases,
                           const float* alpha)
    {
        if (n == 0)
            return;

        const std::size_t tensorBlocks = (n + BlockSize - 1) / BlockSize;
        const std::size_t warpsPerCudaBlock = THREADS_PER_BLOCK / WARP_SIZE;
        const std::size_t cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const std::size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        scaleKernel<BlockSize><<<cudaBlocks, THREADS_PER_BLOCK, sharedBytes>>>(
            tensorBlocks,
            n,
            x_scales,
            x_biases,
            alpha);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

    template<int BlockSize>
    void launchAxpyKernel(std::size_t n,
                          const Float8_E4M3* x_elements,
                          const float* x_scales,
                          const float* x_biases,
                          Float8_E4M3* y_elements,
                          float* y_scales,
                          float* y_biases,
                          const float* alpha)
    {
        if (n == 0)
            return;

        const std::size_t tensorBlocks = (n + BlockSize - 1) / BlockSize;
        const std::size_t warpsPerCudaBlock = THREADS_PER_BLOCK / WARP_SIZE;
        const std::size_t cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const std::size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        axpyKernel<BlockSize><<<cudaBlocks, THREADS_PER_BLOCK, sharedBytes>>>(
            tensorBlocks,
            n,
            toDevicePtr(x_elements),
            x_scales,
            x_biases,
            toDevicePtr(y_elements),
            y_scales,
            y_biases,
            alpha);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

    template<int BlockSize>
    void launchCopyKernel(std::size_t n,
                          const Float8_E4M3* x_elements,
                          const float* x_scales,
                          const float* x_biases,
                          Float8_E4M3* y_elements,
                          float* y_scales,
                          float* y_biases)
    {
        if (n == 0)
            return;

        const std::size_t tensorBlocks = (n + BlockSize - 1) / BlockSize;
        const std::size_t warpsPerCudaBlock = THREADS_PER_BLOCK / WARP_SIZE;
        const std::size_t cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const std::size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        copyKernel<BlockSize><<<cudaBlocks, THREADS_PER_BLOCK, sharedBytes>>>(
            tensorBlocks,
            n,
            toDevicePtr(x_elements),
            x_scales,
            x_biases,
            toDevicePtr(y_elements),
            y_scales,
            y_biases);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

    template<int BlockSize>
    void launchSwapKernel(std::size_t n,
                          Float8_E4M3* x_elements,
                          float* x_scales,
                          float* x_biases,
                          Float8_E4M3* y_elements,
                          float* y_scales,
                          float* y_biases)
    {
        if (n == 0)
            return;

        const std::size_t tensorBlocks = (n + BlockSize - 1) / BlockSize;
        const std::size_t warpsPerCudaBlock = THREADS_PER_BLOCK / WARP_SIZE;
        const std::size_t cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const std::size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        swapKernel<BlockSize><<<cudaBlocks, THREADS_PER_BLOCK, sharedBytes>>>(
            tensorBlocks,
            n,
            toDevicePtr(x_elements),
            x_scales,
            x_biases,
            toDevicePtr(y_elements),
            y_scales,
            y_biases);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

#define INSTANTIATE_L1(BLOCK_SIZE)                                                                                                                       \
    template void launchScaleKernel<BLOCK_SIZE>(std::size_t, float*, float*, const float*);                                                              \
    template void launchAxpyKernel<BLOCK_SIZE>(std::size_t, const Float8_E4M3*, const float*, const float*, Float8_E4M3*, float*, float*, const float*); \
    template void launchCopyKernel<BLOCK_SIZE>(std::size_t, const Float8_E4M3*, const float*, const float*, Float8_E4M3*, float*, float*);               \
    template void launchSwapKernel<BLOCK_SIZE>(std::size_t, Float8_E4M3*, float*, float*, Float8_E4M3*, float*, float*);

    INSTANTIATE_L1(2)
    INSTANTIATE_L1(4)
    INSTANTIATE_L1(8)
    INSTANTIATE_L1(16)
    INSTANTIATE_L1(32)
    INSTANTIATE_L1(64)
    INSTANTIATE_L1(128)
    INSTANTIATE_L1(256)

#undef INSTANTIATE_L1
} // namespace bfp::cu::kernel::l1

namespace bfp::cu::kernel::vec
{
    using cu::THREADS_PER_BLOCK;
    using cu::WARP_SIZE;
    using kernel::detail::f8;
    using kernel::detail::toDevicePtr;
    using kernel::detail::toPackedDevicePtr;

    __device__ inline float4 decode_fp8x4(const __nv_fp8x4_e4m3& pack, float scale, float bias)
    {
        const float4 raw = static_cast<float4>(pack);
        return make_float4(__fmaf_rn(raw.x, scale, bias),
                           __fmaf_rn(raw.y, scale, bias),
                           __fmaf_rn(raw.z, scale, bias),
                           __fmaf_rn(raw.w, scale, bias));
    }

    __device__ inline float4 decode_scale_fp8x4(const __nv_fp8x4_e4m3& pack, float scale)
    {
        const float4 raw = static_cast<float4>(pack);
        return make_float4(raw.x * scale,
                           raw.y * scale,
                           raw.z * scale,
                           raw.w * scale);
    }

    template<int BlockSize>
    __global__ void axpyKernelVec(std::size_t tensorBlockCount,
                                  std::size_t n,
                                  const f8* __restrict__ x_elements,
                                  const float* __restrict__ x_scales,
                                  const float* __restrict__ x_biases,
                                  f8* __restrict__ y_elements,
                                  float* __restrict__ y_scales,
                                  float* __restrict__ y_biases,
                                  const float* __restrict__ alpha)
    {
        const std::size_t warpsPerCudaBlock = blockDim.x / WARP_SIZE;
        const std::size_t warpId = threadIdx.x / WARP_SIZE;
        const std::size_t lane = threadIdx.x & (WARP_SIZE - 1);
        const std::size_t warpStride = gridDim.x * warpsPerCudaBlock;

        for (std::size_t tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            const std::size_t blockStart = tensorBlock * BlockSize;

            const float scale_x = x_scales[tensorBlock];
            const float bias_x = x_biases[tensorBlock];
            const float scale_y = y_scales[tensorBlock];
            const float bias_y = y_biases[tensorBlock];

            const float new_scale = (*alpha) * scale_x + scale_y;
            const float inv_scale = 1.f / new_scale;
            const float new_bias = bias_y + (*alpha) * bias_x;
            const float scale_x_alpha = scale_x * (*alpha);
            if (lane == 0)
            {
                y_biases[tensorBlock] = new_bias;
                y_scales[tensorBlock] = new_scale;
            }

            const __nv_fp8x4_e4m3* x_vec = reinterpret_cast<const __nv_fp8x4_e4m3*>(x_elements);
            const __nv_fp8x4_e4m3* y_vec = reinterpret_cast<const __nv_fp8x4_e4m3*>(y_elements);
            f8* y_scalar = y_elements;

            if constexpr (BlockSize % 4 == 0)
            {
                const std::size_t pack_count = BlockSize / 4;
                for (std::size_t localPack = lane; localPack < pack_count; localPack += WARP_SIZE)
                {
                    const std::size_t elem_base = blockStart + localPack * 4;
                    if (elem_base >= n)
                        continue;

                    const std::size_t vec_idx = elem_base / 4;
                    const float4 x_dec = decode_scale_fp8x4(x_vec[vec_idx], scale_x);
                    const float4 y_dec = decode_scale_fp8x4(y_vec[vec_idx], scale_y);

                    const float4 updated = make_float4(y_dec.x + (*alpha) * x_dec.x,
                                                       y_dec.y + (*alpha) * x_dec.y,
                                                       y_dec.z + (*alpha) * x_dec.z,
                                                       y_dec.w + (*alpha) * x_dec.w);
                    const float4 normalized = make_float4(updated.x * inv_scale,
                                                          updated.y * inv_scale,
                                                          updated.z * inv_scale,
                                                          updated.w * inv_scale);

                    if (elem_base + 0 < n)
                        y_scalar[elem_base + 0] = static_cast<f8>(normalized.x);
                    if (elem_base + 1 < n)
                        y_scalar[elem_base + 1] = static_cast<f8>(normalized.y);
                    if (elem_base + 2 < n)
                        y_scalar[elem_base + 2] = static_cast<f8>(normalized.z);
                    if (elem_base + 3 < n)
                        y_scalar[elem_base + 3] = static_cast<f8>(normalized.w);
                }
            }
            else
            {
                for (std::size_t local = lane; local < BlockSize; local += WARP_SIZE)
                {
                    const std::size_t idx = blockStart + local;
                    if (idx < n)
                    {
                        const float x_val = static_cast<float>(x_elements[idx]) * scale_x_alpha;
                        const float y_val = static_cast<float>(y_scalar[idx]) * scale_y;
                        y_scalar[idx] = static_cast<f8>((x_val + y_val) * inv_scale);
                    }
                }
            }
        }
        __syncthreads();
    }

    template<int BlockSize, int ElementsPerThread>
    void launchAxpyKernelVec(std::size_t n,
                             const Float8_E4M3* x_elements,
                             const float* x_scales,
                             const float* x_biases,
                             Float8_E4M3* y_elements,
                             float* y_scales,
                             float* y_biases,
                             const float* alpha)
    {
        (void)ElementsPerThread; // symmetry with GEMV signature
        if (n == 0)
            return;

        const std::size_t tensorBlocks = (n + BlockSize - 1) / BlockSize;
        const std::size_t warpsPerCudaBlock = THREADS_PER_BLOCK / WARP_SIZE;
        const std::size_t cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;

        axpyKernelVec<BlockSize><<<cudaBlocks, THREADS_PER_BLOCK>>>(
            tensorBlocks,
            n,
            toDevicePtr(x_elements),
            x_scales,
            x_biases,
            toDevicePtr(y_elements),
            y_scales,
            y_biases,
            alpha);

        BFP_CUDA_CHECK(cudaGetLastError());
    }

#define INSTANTIATE_VECTORIZED_AXPY(BLOCK_SIZE) \
    template void launchAxpyKernelVec<BLOCK_SIZE, bfp::cu::ElementsPerThreadConfig::vectorized_gemv>(std::size_t, const Float8_E4M3*, const float*, const float*, Float8_E4M3*, float*, float*, const float*);

    INSTANTIATE_VECTORIZED_AXPY(2)
    INSTANTIATE_VECTORIZED_AXPY(4)
    INSTANTIATE_VECTORIZED_AXPY(8)
    INSTANTIATE_VECTORIZED_AXPY(16)
    INSTANTIATE_VECTORIZED_AXPY(32)
    INSTANTIATE_VECTORIZED_AXPY(64)
    INSTANTIATE_VECTORIZED_AXPY(128)
    INSTANTIATE_VECTORIZED_AXPY(256)

#undef INSTANTIATE_VECTORIZED_AXPY
} // namespace bfp::cu::kernel::vec
