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
    __global__ void scaleKernel(int tensorBlockCount,
                                int,
                                float* __restrict__ x_scales,
                                float* __restrict__ x_biases,
                                const float* __restrict__ alpha)
    {
        const int threadId = threadIdx.x + blockIdx.x * blockDim.x;
        const int totalThreads = gridDim.x * blockDim.x;

        for (int i = threadId; i < tensorBlockCount; i += totalThreads)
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
    __global__ void axpyKernel(int tensorBlockCount,
                               int n,
                               const f8* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               f8* __restrict__ y_elements,
                               float* __restrict__ y_scales,
                               float* __restrict__ y_biases,
                               const float* __restrict__ alpha)
    {
        const int warpsPerCudaBlock = blockDim.x / WARP_SIZE;
        const int warpId = threadIdx.x / WARP_SIZE;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        const int warpStride = gridDim.x * warpsPerCudaBlock;

        for (int tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            if (tensorBlock < tensorBlockCount)
            {
                const int blockStart = tensorBlock * BlockSize;

                const float scale_x = x_scales[tensorBlock];
                const float bias_x = x_biases[tensorBlock];
                const float scale_y = y_scales[tensorBlock];
                const float bias_y = y_biases[tensorBlock];

                y_biases[tensorBlock] = bias_y + (*alpha) * bias_x;

                for (int local = lane; local < BlockSize; local += WARP_SIZE)
                {
                    const int idx = blockStart + local;
                    if (idx < n)
                    {
                        // Placeholder for requantization path.
                        (void)scale_x;
                        (void)scale_y;
                        (void)bias_y;
                        (void)y_elements;
                        (void)x_elements;
                    }
                }
            }
            __syncthreads();
        }
    }

    template<int BlockSize>
    __global__ void copyKernel(int tensorBlockCount,
                               int n,
                               const f8* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               f8* __restrict__ y_elements,
                               float* __restrict__ y_scales,
                               float* __restrict__ y_biases)
    {
        const int warpsPerCudaBlock = blockDim.x / WARP_SIZE;
        const int warpId = threadIdx.x / WARP_SIZE;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        const int warpStride = gridDim.x * warpsPerCudaBlock;

        for (int tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            if (tensorBlock < tensorBlockCount)
            {
                const int blockStart = tensorBlock * BlockSize;

                y_scales[tensorBlock] = x_scales[tensorBlock];
                y_biases[tensorBlock] = x_biases[tensorBlock];

                for (int local = lane; local < BlockSize; local += WARP_SIZE)
                {
                    const int idx = blockStart + local;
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
    __global__ void swapKernel(int tensorBlockCount,
                               int n,
                               f8* __restrict__ x_elements,
                               float* __restrict__ x_scales,
                               float* __restrict__ x_biases,
                               f8* __restrict__ y_elements,
                               float* __restrict__ y_scales,
                               float* __restrict__ y_biases)
    {
        const int warpsPerCudaBlock = blockDim.x / WARP_SIZE;
        const int warpId = threadIdx.x / WARP_SIZE;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        const int warpStride = gridDim.x * warpsPerCudaBlock;

        for (int tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            if (tensorBlock < tensorBlockCount)
            {
                const int blockStart = tensorBlock * BlockSize;

                const float y_scale = y_scales[tensorBlock];
                const float y_bias = y_biases[tensorBlock];

                y_scales[tensorBlock] = x_scales[tensorBlock];
                y_biases[tensorBlock] = x_biases[tensorBlock];

                x_scales[tensorBlock] = y_scale;
                x_biases[tensorBlock] = y_bias;

                for (int local = lane; local < BlockSize; local += WARP_SIZE)
                {
                    const int idx = blockStart + local;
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
    __global__ void dotKernel(int tensorBlockCount,
                              int n,
                              const f8* __restrict__ x_elements,
                              const float* __restrict__ x_scales,
                              const float* __restrict__ x_biases,
                              const f8* __restrict__ y_elements,
                              const float* __restrict__ y_scales,
                              const float* __restrict__ y_biases,
                              float* __restrict__ result)
    {
        const int warpsPerCudaBlock = blockDim.x / WARP_SIZE;
        const int warpId = threadIdx.x / WARP_SIZE;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        const int warpStride = gridDim.x * warpsPerCudaBlock;

        extern __shared__ float warpSums[];

        for (int tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            float partial = 0.f;

            if (tensorBlock < tensorBlockCount)
            {
                const int blockStart = tensorBlock * BlockSize;
                const float scale_x = x_scales[tensorBlock];
                const float bias_x = x_biases[tensorBlock];
                const float scale_y = y_scales[tensorBlock];
                const float bias_y = y_biases[tensorBlock];

                for (int local = lane; local < BlockSize; local += WARP_SIZE)
                {
                    const int idx = blockStart + local;
                    if (idx < n)
                    {
                        const float decoded_x = static_cast<float>(x_elements[idx]);
                        const float decoded_y = static_cast<float>(y_elements[idx]);
                        const float val_x = fmaf(decoded_x, scale_x, bias_x);
                        const float val_y = fmaf(decoded_y, scale_y, bias_y);
                        partial = fmaf(val_x, val_y, partial);
                    }
                }
            }

            partial = detail::warpReduceSum(partial);

            if (lane == 0)
            {
                warpSums[warpId] = (tensorBlock < tensorBlockCount) ? partial : 0.0f;
            }
            __syncthreads();

            if (threadIdx.x == 0)
            {
                const int blockBase = tensorBlock - warpId;
                int remaining = tensorBlockCount - blockBase;
                if (remaining < 0)
                    remaining = 0;
                const int activeWarps =
                    remaining < warpsPerCudaBlock ? remaining : warpsPerCudaBlock;

                float ctaSum = 0.0f;
                for (int w = 0; w < activeWarps; ++w)
                {
                    ctaSum += warpSums[w];
                }
                if (ctaSum != 0.0f)
                {
                    atomicAdd(result, ctaSum);
                }
            }
            __syncthreads();
        }
    }

    template<int BlockSize>
    void launchScaleKernel(int n,
                           float* x_scales,
                           float* x_biases,
                           const float* alpha,
                           cudaStream_t stream)
    {
        if (n == 0)
            return;

        const int tensorBlocks = (n + BlockSize - 1) / BlockSize;
        const int warpsPerCudaBlock = THREADS_PER_BLOCK / WARP_SIZE;
        const int cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        scaleKernel<BlockSize><<<cudaBlocks, THREADS_PER_BLOCK, sharedBytes, stream>>>(
            tensorBlocks,
            n,
            x_scales,
            x_biases,
            alpha);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

    template<int BlockSize>
    void launchAxpyKernel(int n,
                          const Float8_E4M3* x_elements,
                          const float* x_scales,
                          const float* x_biases,
                          Float8_E4M3* y_elements,
                          float* y_scales,
                          float* y_biases,
                          const float* alpha,
                          cudaStream_t stream)
    {
        if (n == 0)
            return;

        const int tensorBlocks = (n + BlockSize - 1) / BlockSize;
        const int warpsPerCudaBlock = THREADS_PER_BLOCK / WARP_SIZE;
        const int cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        axpyKernel<BlockSize><<<cudaBlocks, THREADS_PER_BLOCK, sharedBytes, stream>>>(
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
    void launchCopyKernel(int n,
                          const Float8_E4M3* x_elements,
                          const float* x_scales,
                          const float* x_biases,
                          Float8_E4M3* y_elements,
                          float* y_scales,
                          float* y_biases,
                          cudaStream_t stream)
    {
        if (n == 0)
            return;

        const int tensorBlocks = (n + BlockSize - 1) / BlockSize;
        const int warpsPerCudaBlock = THREADS_PER_BLOCK / WARP_SIZE;
        const int cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        copyKernel<BlockSize><<<cudaBlocks, THREADS_PER_BLOCK, sharedBytes, stream>>>(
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
    void launchSwapKernel(int n,
                          Float8_E4M3* x_elements,
                          float* x_scales,
                          float* x_biases,
                          Float8_E4M3* y_elements,
                          float* y_scales,
                          float* y_biases,
                          cudaStream_t stream)
    {
        if (n == 0)
            return;

        const int tensorBlocks = (n + BlockSize - 1) / BlockSize;
        const int warpsPerCudaBlock = THREADS_PER_BLOCK / WARP_SIZE;
        const int cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        swapKernel<BlockSize><<<cudaBlocks, THREADS_PER_BLOCK, sharedBytes, stream>>>(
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
    void launchDotKernel(int n,
                         const Float8_E4M3* x_elements,
                         const float* x_scales,
                         const float* x_biases,
                         const Float8_E4M3* y_elements,
                         const float* y_scales,
                         const float* y_biases,
                         float* result,
                         cudaStream_t stream)
    {
        if (n == 0)
            return;

        const int tensorBlocks = (n + BlockSize - 1) / BlockSize;
        const int warpsPerCudaBlock = THREADS_PER_BLOCK / WARP_SIZE;
        const int cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        dotKernel<BlockSize><<<cudaBlocks, THREADS_PER_BLOCK, sharedBytes, stream>>>(
            tensorBlocks,
            n,
            toDevicePtr(x_elements),
            x_scales,
            x_biases,
            toDevicePtr(y_elements),
            y_scales,
            y_biases,
            result);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

#define INSTANTIATE_L1(BLOCK_SIZE)                                                                \
    template void launchScaleKernel<BLOCK_SIZE>(int, float*, float*, const float*, cudaStream_t); \
    template void launchAxpyKernel<BLOCK_SIZE>(int, const Float8_E4M3*, const float*, const float*, Float8_E4M3*, float*, float*, const float*, cudaStream_t); \
    template void launchCopyKernel<BLOCK_SIZE>(int, const Float8_E4M3*, const float*, const float*, Float8_E4M3*, float*, float*, cudaStream_t); \
    template void launchSwapKernel<BLOCK_SIZE>(int, Float8_E4M3*, float*, float*, Float8_E4M3*, float*, float*, cudaStream_t); \
    template void launchDotKernel<BLOCK_SIZE>(int, const Float8_E4M3*, const float*, const float*, const Float8_E4M3*, const float*, const float*, float*, cudaStream_t);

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
