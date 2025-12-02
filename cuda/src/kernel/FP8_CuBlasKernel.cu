#include "bfp/cu/kernel/FP8_CuBlasKernel.h"
#include "bfp/utils.h"
#include "bfp/quantization/Quantizer.h"
#include <cuda_fp8.h>

#include <float.h>

namespace bfp::cu::kernel
{
    using bfp::quantization::QuantPolicy;

    __device__ __forceinline__ float warpReduceMax(float local, unsigned mask)
    {
        constexpr int warpSize = 32;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        {
            local = fmaxf(local, __shfl_down_sync(mask, local, offset));
        }

        return local;
    }

    struct FloatMinMax
    {
        float min = 0;
        float max = 0;
    };

    __device__ __forceinline__ FloatMinMax warpReduceMinMax(FloatMinMax local, unsigned mask)
    {
        constexpr int warpSize = 32;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        {
            local.min = fminf(local.min, __shfl_down_sync(mask, local.min, offset));
            local.max = fmaxf(local.max, __shfl_down_sync(mask, local.max, offset));
        }
        return local;
    }

    __device__ __forceinline__ float warpReduceSum(float local, unsigned mask)
    {
        constexpr int warpSize = 32;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        {
            local += __shfl_down_sync(mask, local, offset);
        }

        return local;
    }

    __device__ __forceinline__ float floorPow2(float v)
    {
        if (v <= 0.0f)
            return 0.0f;
        int exp = 0;
        float m = frexpf(v, &exp);
        return ldexpf(1.0f, exp - 1);
    }

    __global__ void quantizeMaxAbsKernel(int blockSize,
                                         std::size_t nBlocks,
                                         const float* __restrict__ input,
                                         float* __restrict__ outScales,
                                         f8* __restrict__ outElements)
    {
        const std::size_t warpId = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
        const std::size_t laneId = threadIdx.x % 32;

        if (warpId >= nBlocks)
            return;

        const int blockStart = warpId * blockSize;
        unsigned mask = (blockSize < 32) ? ((1U << blockSize) - 1) : 0xffffffff;

        float maxAbs = 0.0f;
        for (std::size_t i = laneId; i < blockSize; i += 32)
        {
            float tmp = input[blockStart + i];
            maxAbs = fmaxf(maxAbs, fabsf(tmp));
        }

        maxAbs = warpReduceMax(maxAbs, mask);

        float scale = 1.0f;
        float invScale = 1.0;

        if (laneId == 0)
        {
            scale = fmaxf(maxAbs, 1e-8f);
            invScale = 1.0 / scale;
            outScales[warpId] = scale;
        }

        invScale = __shfl_sync(mask, invScale, 0);

        for (std::size_t i = laneId; i < blockSize; i += 32)
        {
            float val = input[blockStart + i];
            float elem = nearbyintf(val * invScale);
            // TODO: clamp?
            outElements[blockStart + i] = static_cast<f8>(elem);
        }
    }

    __global__ void quantizeMaxAbsBiasKernel(int blockSize,
                                             std::size_t nBlocks,
                                             const float* __restrict__ input,
                                             float* __restrict__ outScales,
                                             float* __restrict__ outBiases,
                                             f8* __restrict__ outElements)
    {
        const std::size_t warpId = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
        const std::size_t laneId = threadIdx.x % 32;

        if (warpId >= nBlocks)
            return;

        const int blockStart = warpId * blockSize;
        unsigned mask = (blockSize < 32) ? ((1U << blockSize) - 1) : 0xffffffff;

        FloatMinMax minMax = {FLT_MAX, -FLT_MAX};
        for (std::size_t i = laneId; i < blockSize; i += 32)
        {
            float tmp = input[blockStart + i];
            minMax.max = fmaxf(minMax.max, tmp);
            minMax.min = fminf(minMax.min, tmp);
        }

        minMax = warpReduceMinMax(minMax, mask);

        float bias = 0.0f;

        float maxAbs = 0.0f;
        if (laneId == 0)
        {
            bias = 0.5f * (minMax.min + minMax.max);
        }
        bias = __shfl_sync(mask, bias, 0);
        for (std::size_t i = laneId; i < blockSize; i += 32)
        {
            maxAbs = fmaxf(maxAbs, fabsf(input[blockStart + i] - bias));
        }

        maxAbs = warpReduceMax(maxAbs, mask);

        float scale = 1.0f;
        float invScale = 1.0;

        if (laneId == 0)
        {
            scale = fmaxf(maxAbs, 1e-8f);
            invScale = 1.0 / scale;
            outScales[warpId] = scale;
            outBiases[warpId] = bias;
        }

        invScale = __shfl_sync(mask, invScale, 0);

        for (std::size_t i = laneId; i < blockSize; i += 32)
        {
            float val = input[blockStart + i];
            float elem = nearbyintf((val - bias) * invScale);
            // TODO: clamp?
            outElements[blockStart + i] = static_cast<f8>(elem);
        }
    }

    __global__ void quantizeL2NormKernel(int blockSize,
                                         std::size_t nBlocks,
                                         const float* __restrict__ input,
                                         float* __restrict__ outScales,
                                         f8* __restrict__ outElements)
    {
        const std::size_t warpId = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
        const std::size_t laneId = threadIdx.x % 32;

        if (warpId >= nBlocks)
            return;

        const int blockStart = warpId * blockSize;
        unsigned mask = (blockSize < 32) ? ((1U << blockSize) - 1) : 0xffffffff;

        float sum_sq = 0.0f;
        for (std::size_t i = laneId; i < blockSize; i += 32)
        {
            float tmp = input[blockStart + i];
            sum_sq += tmp * tmp;
        }

        sum_sq = warpReduceSum(sum_sq, mask);

        float scale = 1.0f;
        float invScale = 1.0f;

        if (laneId == 0)
        {
            float s = sqrtf(sum_sq / static_cast<float>(blockSize));
            scale = fmaxf(s, 1e-8f);
            invScale = 1.0f / scale;
            outScales[warpId] = scale;
        }

        invScale = __shfl_sync(mask, invScale, 0);

        for (std::size_t i = laneId; i < blockSize; i += 32)
        {
            float val = input[blockStart + i];
            float elem = nearbyintf(val * invScale);
            outElements[blockStart + i] = static_cast<f8>(elem);
        }
    }

    __global__ void quantizeL2NormBiasKernel(int blockSize,
                                             std::size_t nBlocks,
                                             const float* __restrict__ input,
                                             float* __restrict__ outScales,
                                             float* __restrict__ outBiases,
                                             f8* __restrict__ outElements)
    {
        const std::size_t warpId = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
        const std::size_t laneId = threadIdx.x % 32;

        if (warpId >= nBlocks)
            return;

        const std::size_t blockStart = warpId * blockSize;
        unsigned mask = (blockSize < 32) ? ((1U << blockSize) - 1) : 0xffffffff;

        FloatMinMax minMax = {FLT_MAX, -FLT_MAX};
        for (std::size_t i = laneId; i < blockSize; i += 32)
        {
            float tmp = input[blockStart + i];
            minMax.max = fmaxf(minMax.max, tmp);
            minMax.min = fminf(minMax.min, tmp);
        }

        minMax = warpReduceMinMax(minMax, mask);

        float bias = 0.0f;
        if (laneId == 0)
        {
            bias = 0.5f * (minMax.min + minMax.max);
        }
        bias = __shfl_sync(mask, bias, 0);

        float sum_sq = 0.0f;
        for (std::size_t i = laneId; i < blockSize; i += 32)
        {
            float centered = input[blockStart + i] - bias;
            sum_sq += centered * centered;
        }

        sum_sq = warpReduceSum(sum_sq, mask);

        float scale = 1.0f;
        float invScale = 1.0f;

        if (laneId == 0)
        {
            float s = sqrtf(sum_sq / static_cast<float>(blockSize));
            scale = fmaxf(s, 1e-8f);
            invScale = 1.0f / scale;
            outScales[warpId] = scale;
            outBiases[warpId] = bias;
        }

        invScale = __shfl_sync(mask, invScale, 0);

        for (std::size_t i = laneId; i < blockSize; i += 32)
        {
            float val = input[blockStart + i];
            float elem = nearbyintf((val - bias) * invScale);
            outElements[blockStart + i] = static_cast<f8>(elem);
        }
    }

    __global__ void quantizePow2MaxAbsKernel(int blockSize,
                                             std::size_t nBlocks,
                                             const float* __restrict__ input,
                                             float* __restrict__ outScales,
                                             f8* __restrict__ outElements)
    {
        const std::size_t warpId = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
        const std::size_t laneId = threadIdx.x % 32;

        if (warpId >= nBlocks)
            return;

        const std::size_t blockStart = warpId * blockSize;
        unsigned mask = (blockSize < 32) ? ((1U << blockSize) - 1) : 0xffffffff;

        float maxAbs = 0.0f;
        for (int i = laneId; i < blockSize; i += 32)
        {
            float tmp = input[blockStart + i];
            maxAbs = fmaxf(maxAbs, fabsf(tmp));
        }

        maxAbs = warpReduceMax(maxAbs, mask);

        float scale = 1.0f;
        float invScale = 1.0f;

        if (laneId == 0)
        {
            float s = floorPow2(maxAbs);
            scale = (s == 0.0f) ? 1.0f : (s / 128.0f);
            invScale = 1.0f / scale;
            outScales[warpId] = scale;
        }

        invScale = __shfl_sync(mask, invScale, 0);

        for (std::size_t i = laneId; i < blockSize; i += 32)
        {
            float val = input[blockStart + i];
            float elem = nearbyintf(val * invScale);
            outElements[blockStart + i] = static_cast<f8>(elem);
        }
    }

    __global__ void quantizePow2MaxAbsBiasKernel(int blockSize,
                                                 std::size_t nBlocks,
                                                 const float* __restrict__ input,
                                                 float* __restrict__ outScales,
                                                 float* __restrict__ outBiases,
                                                 f8* __restrict__ outElements)
    {
        const std::size_t warpId = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
        const std::size_t laneId = threadIdx.x % 32;

        if (warpId >= nBlocks)
            return;

        const int blockStart = warpId * blockSize;
        unsigned mask = (blockSize < 32) ? ((1U << blockSize) - 1) : 0xffffffff;

        FloatMinMax minMax = {FLT_MAX, -FLT_MAX};
        for (std::size_t i = laneId; i < blockSize; i += 32)
        {
            float tmp = input[blockStart + i];
            minMax.max = fmaxf(minMax.max, tmp);
            minMax.min = fminf(minMax.min, tmp);
        }

        minMax = warpReduceMinMax(minMax, mask);

        float bias = 0.0f;
        if (laneId == 0)
        {
            bias = 0.5f * (minMax.min + minMax.max);
        }
        bias = __shfl_sync(mask, bias, 0);

        float maxAbs = 0.0f;
        for (int i = laneId; i < blockSize; i += 32)
        {
            maxAbs = fmaxf(maxAbs, fabsf(input[blockStart + i] - bias));
        }

        maxAbs = warpReduceMax(maxAbs, mask);

        float scale = 1.0f;
        float invScale = 1.0f;

        if (laneId == 0)
        {
            float s = floorPow2(maxAbs);
            scale = (s == 0.0f) ? 1.0f : (s / 128.0f);
            invScale = 1.0f / scale;
            outScales[warpId] = scale;
            outBiases[warpId] = bias;
        }

        invScale = __shfl_sync(mask, invScale, 0);

        for (std::size_t i = laneId; i < blockSize; i += 32)
        {
            float val = input[blockStart + i];
            float elem = nearbyintf((val - bias) * invScale);
            outElements[blockStart + i] = static_cast<f8>(elem);
        }
    }

    // Device kernel that de-quantizes Float8 blocks into float output.
    __global__ void decodeKernel(int blockSize,
                                 std::size_t n,
                                 const f8* elements,
                                 const float* scales,
                                 const float* biases,
                                 float* out)
    {
        const std::size_t stride = blockDim.x * gridDim.x;

        for (std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride)
        {
            const std::size_t block = idx / blockSize;
            const float decoded = static_cast<f32>(elements[idx]);
            out[idx] = decoded * scales[block] + biases[block];
        }
    }

    // Device kernel that quantizes float input back to f8 blocks.
    __global__ void encodeKernel(int blockSize,
                                 std::size_t n,
                                 const float* in,
                                 const float* scales,
                                 const float* biases,
                                 f8* elements)
    {
        const std::size_t stride = blockDim.x * gridDim.x;

        for (std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride)
        {
            const std::size_t block = idx / blockSize;
            const float val = (in[idx] - biases[block]) / scales[block];
            elements[idx] = static_cast<f8>(val);
        }
    }

    // Host helper that configures and launches decodeKernel with basic range checks.
    void launchDecodeKernel(int blockSize,
                            std::size_t n,
                            const f8* elements,
                            const float* scales,
                            const float* biases,
                            float* out,
                            cudaStream_t stream)
    {
        if (n == 0)
            return;
        const int blocks = std::min((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, MAX_BLOCKS);
        decodeKernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(blockSize, n, elements, scales, biases, out);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

    // Host helper that configures and launches encodeKernel.
    void launchEncodeKernel(int blockSize,
                            std::size_t n,
                            const float* in,
                            const float* scales,
                            const float* biases,
                            f8* elements,
                            cudaStream_t stream)
    {
        if (n == 0)
            return;
        const int blocks = std::min((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, MAX_BLOCKS);
        encodeKernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(blockSize, n, in, scales, biases, elements);
        BFP_CUDA_CHECK(cudaGetLastError());
    }
}
