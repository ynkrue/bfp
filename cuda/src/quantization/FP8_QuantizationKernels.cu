#include "bfp/cu/quantization/FP8_QuantizationKernels.h"

#include "bfp/cu/Config.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/utils.h"

#include <cuda_fp8.h>     // FP8 types and conversion functions
#include <cuda_runtime.h> // Standard CUDA runtime

#include <algorithm>
#include <float.h>
#include <math.h>

namespace bfp::cu::quantization
{
    using kernel::detail::WarpMinMax;
    using kernel::detail::warpReduceMax;
    using kernel::detail::warpReduceMinMax;
    using kernel::detail::warpReduceSum;

    namespace
    {
        __device__ __forceinline__ float floorPow2(float v)
        {
            if (v <= 0.0f)
                return 0.0f;
            int exp = 0;
            frexpf(v, &exp);
            return ldexpf(1.0f, exp - 1);
        }

        template<int BlockSize>
        __global__ void quantizeMaxAbsKernel(std::size_t nBlocks,
                                             const float* __restrict__ input,
                                             float* __restrict__ outScales,
                                             f8* __restrict__ outElements)
        {
            const std::size_t warpId = (blockIdx.x * blockDim.x + threadIdx.x) / cu::WARP_SIZE;
            const std::size_t laneId = threadIdx.x % cu::WARP_SIZE;

            if (warpId >= nBlocks)
                return;

            const std::size_t blockStart = warpId * BlockSize;
            const unsigned mask = (BlockSize < cu::WARP_SIZE) ? ((1U << BlockSize) - 1) : 0xffffffff;

            float maxAbs = 0.0f;
            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                maxAbs = fmaxf(maxAbs, fabsf(input[blockStart + i]));
            }

            maxAbs = warpReduceMax(maxAbs, mask);

            float invScale = 1.0f;
            if (laneId == 0)
            {
                const float scale = fmaxf(maxAbs * (1.f / 16.f), 1e-8f);
                outScales[warpId] = scale;
                invScale = 1.0f / scale;
            }

            invScale = __shfl_sync(mask, invScale, 0);

            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                const float elem = nearbyintf(input[blockStart + i] * invScale);
                outElements[blockStart + i] = __nv_fp8_e4m3(elem);
            }
        }

        template<int BlockSize>
        __global__ void quantizeMaxAbsBiasKernel(std::size_t nBlocks,
                                                 const float* __restrict__ input,
                                                 float* __restrict__ outScales,
                                                 float* __restrict__ outBiases,
                                                 f8* __restrict__ outElements)
        {
            const std::size_t warpId = (blockIdx.x * blockDim.x + threadIdx.x) / cu::WARP_SIZE;
            const std::size_t laneId = threadIdx.x % cu::WARP_SIZE;

            if (warpId >= nBlocks)
                return;

            const std::size_t blockStart = warpId * BlockSize;
            const unsigned mask = (BlockSize < cu::WARP_SIZE) ? ((1U << BlockSize) - 1) : 0xffffffff;

            WarpMinMax minMax{FLT_MAX, -FLT_MAX};
            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                const float val = input[blockStart + i];
                minMax.max = fmaxf(minMax.max, val);
                minMax.min = fminf(minMax.min, val);
            }

            minMax = warpReduceMinMax(minMax, mask);

            float bias = 0.0f;
            if (laneId == 0)
            {
                bias = 0.5f * (minMax.min + minMax.max);
            }
            bias = __shfl_sync(mask, bias, 0);

            float maxAbs = 0.0f;
            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                maxAbs = fmaxf(maxAbs, fabsf(input[blockStart + i] - bias));
            }
            maxAbs = warpReduceMax(maxAbs, mask);

            float invScale = 1.0f;
            if (laneId == 0)
            {
                const float scale = maxAbs * (1.f / 8.f);
                outScales[warpId] = scale;
                outBiases[warpId] = bias;
                if (scale > 1e-6f)
                    invScale = 1.0f / scale;
            }
            invScale = __shfl_sync(mask, invScale, 0);

            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                const float elem = (input[blockStart + i] - bias) * invScale;
                outElements[blockStart + i] = __nv_fp8_e4m3(elem);
            }
        }

        template<int Br, int Bc>
        __global__ void quantizeMaxAbsBias2D(
            int rows,
            int cols,
            int blocksPerCol,
            const float* __restrict__ input,
            float* __restrict__ outScales,
            float* __restrict__ outBiases,
            f8* __restrict__ outElements)
        {
            constexpr int BlockSize = Br * Bc;
            constexpr int warpSize = 32;

            // --- identify warp and lane ---
            const int warpIdGlobal = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
            const int laneId = threadIdx.x % warpSize;

            const int blockId = warpIdGlobal;
            const int blockRow = blockId / blocksPerCol;
            const int blockCol = blockId % blocksPerCol;

            // Skip blocks outside matrix bounds
            if (blockRow * Br >= rows || blockCol * Bc >= cols)
                return;

            const unsigned mask = 0xffffffff; // all 32 lanes active for warp shuffle

            // ---------- min / max ----------
            WarpMinMax minMax{FLT_MAX, -FLT_MAX};

            for (int i = laneId; i < BlockSize; i += warpSize)
            {
                int localRow = i % Br;
                int localCol = i / Br;

                int r = blockRow * Br + localRow;
                int c = blockCol * Bc + localCol;

                if (r < rows && c < cols)
                {
                    int idx = r + c * rows; // input is column-major
                    float val = input[idx];
                    minMax.min = fminf(minMax.min, val);
                    minMax.max = fmaxf(minMax.max, val);
                }
            }

            minMax = warpReduceMinMax(minMax, mask);

            // ---------- bias ----------
            float bias = 0.0f;
            if (laneId == 0)
            {
                bias = 0.5f * (minMax.min + minMax.max);
                outBiases[blockId] = bias;
            }
            bias = __shfl_sync(mask, bias, 0);

            // ---------- max abs ----------
            float maxAbs = 0.0f;
            for (int i = laneId; i < BlockSize; i += warpSize)
            {
                int localRow = i % Br;
                int localCol = i / Br;

                int r = blockRow * Br + localRow;
                int c = blockCol * Bc + localCol;

                if (r < rows && c < cols)
                {
                    int idx = r + c * rows;
                    maxAbs = fmaxf(maxAbs, fabsf(input[idx] - bias));
                }
            }

            maxAbs = warpReduceMax(maxAbs, mask);

            // ---------- scale ----------

            float invScale = 1.f;
            if (laneId == 0)
            {
                float scale = fmaxf(maxAbs * (1.f / 8.f), 1e-8f);
                outScales[blockId] = scale;
                if (scale > 1e-6f)
                    invScale = 1.0f / scale;
            }
            invScale = __shfl_sync(mask, invScale, 0);

            // ---------- quantize to packed block layout ----------
            for (int i = laneId; i < BlockSize; i += warpSize)
            {
                int localRow = i % Br;
                int localCol = i / Br;

                int r = blockRow * Br + localRow;
                int c = blockCol * Bc + localCol;

                if (r < rows && c < cols)
                {
                    // Read column-major from input
                    float val = input[r + c * rows];

                    // Quantize
                    float q = nearbyintf((val - bias) * invScale);

                    // Write to packed block layout
                    outElements[blockId * BlockSize + i] = __nv_fp8_e4m3(q);
                }
            }
        }

        template<int BlockSize>
        __global__ void quantizeL2NormKernel(std::size_t nBlocks,
                                             const float* __restrict__ input,
                                             float* __restrict__ outScales,
                                             f8* __restrict__ outElements)
        {
            const std::size_t warpId = (blockIdx.x * blockDim.x + threadIdx.x) / cu::WARP_SIZE;
            const std::size_t laneId = threadIdx.x % cu::WARP_SIZE;

            if (warpId >= nBlocks)
                return;

            const std::size_t blockStart = warpId * BlockSize;
            const unsigned mask = (BlockSize < cu::WARP_SIZE) ? ((1U << BlockSize) - 1) : 0xffffffff;

            float sumSq = 0.0f;
            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                const float val = input[blockStart + i];
                sumSq += val * val;
            }

            sumSq = warpReduceSum(sumSq, mask);

            float invScale = 1.0f;
            if (laneId == 0)
            {
                const float s = sqrtf(sumSq / static_cast<float>(BlockSize));
                const float scale = fmaxf(s, 1e-8f);
                outScales[warpId] = scale;
                invScale = 1.0f / scale;
            }
            invScale = __shfl_sync(mask, invScale, 0);

            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                const float elem = nearbyintf(input[blockStart + i] * invScale);
                outElements[blockStart + i] = static_cast<f8>(elem);
            }
        }

        template<int BlockSize>
        __global__ void quantizeL2NormBiasKernel(std::size_t nBlocks,
                                                 const float* __restrict__ input,
                                                 float* __restrict__ outScales,
                                                 float* __restrict__ outBiases,
                                                 f8* __restrict__ outElements)
        {
            const std::size_t warpId = (blockIdx.x * blockDim.x + threadIdx.x) / cu::WARP_SIZE;
            const std::size_t laneId = threadIdx.x % cu::WARP_SIZE;

            if (warpId >= nBlocks)
                return;

            const std::size_t blockStart = warpId * BlockSize;
            const unsigned mask = (BlockSize < cu::WARP_SIZE) ? ((1U << BlockSize) - 1) : 0xffffffff;

            WarpMinMax minMax{FLT_MAX, -FLT_MAX};
            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                const float tmp = input[blockStart + i];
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

            float sumSq = 0.0f;
            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                const float centered = input[blockStart + i] - bias;
                sumSq += centered * centered;
            }
            sumSq = warpReduceSum(sumSq, mask);

            float invScale = 1.0f;
            if (laneId == 0)
            {
                const float s = sqrtf(sumSq / static_cast<float>(BlockSize));
                const float scale = fmaxf(s, 1e-6f);
                invScale = 1.0f / scale;
                outScales[warpId] = scale;
                outBiases[warpId] = bias;
            }
            invScale = __shfl_sync(mask, invScale, 0);

            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                const float elem = nearbyintf((input[blockStart + i] - bias) * invScale);
                outElements[blockStart + i] = static_cast<f8>(elem);
            }
        }

        template<int BlockSize>
        __global__ void quantizePow2MaxAbsKernel(std::size_t nBlocks,
                                                 const float* __restrict__ input,
                                                 float* __restrict__ outScales,
                                                 f8* __restrict__ outElements)
        {
            const std::size_t warpId = (blockIdx.x * blockDim.x + threadIdx.x) / cu::WARP_SIZE;
            const std::size_t laneId = threadIdx.x % cu::WARP_SIZE;

            if (warpId >= nBlocks)
                return;

            const std::size_t blockStart = warpId * BlockSize;
            const unsigned mask = (BlockSize < cu::WARP_SIZE) ? ((1U << BlockSize) - 1) : 0xffffffff;

            float maxAbs = 0.0f;
            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                maxAbs = fmaxf(maxAbs, fabsf(input[blockStart + i]));
            }
            maxAbs = warpReduceMax(maxAbs, mask);

            float invScale = 1.0f;
            if (laneId == 0)
            {
                const float s = floorPow2(maxAbs);
                const float scale = (s == 0.0f) ? 1.0f : (s / 128.0f);
                outScales[warpId] = scale;
                invScale = 1.0f / scale;
            }
            invScale = __shfl_sync(mask, invScale, 0);

            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                const float elem = nearbyintf(input[blockStart + i] * invScale);
                outElements[blockStart + i] = static_cast<f8>(elem);
            }
        }

        template<int BlockSize>
        __global__ void quantizePow2MaxAbsBiasKernel(std::size_t nBlocks,
                                                     const float* __restrict__ input,
                                                     float* __restrict__ outScales,
                                                     float* __restrict__ outBiases,
                                                     f8* __restrict__ outElements)
        {
            const std::size_t warpId = (blockIdx.x * blockDim.x + threadIdx.x) / cu::WARP_SIZE;
            const std::size_t laneId = threadIdx.x % cu::WARP_SIZE;

            if (warpId >= nBlocks)
                return;

            const std::size_t blockStart = warpId * BlockSize;
            const unsigned mask = (BlockSize < cu::WARP_SIZE) ? ((1U << BlockSize) - 1) : 0xffffffff;

            WarpMinMax minMax{FLT_MAX, -FLT_MAX};
            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                const float tmp = input[blockStart + i];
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
            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                maxAbs = fmaxf(maxAbs, fabsf(input[blockStart + i] - bias));
            }
            maxAbs = warpReduceMax(maxAbs, mask);

            float invScale = 1.0f;
            if (laneId == 0)
            {
                const float s = floorPow2(maxAbs);
                const float scale = (s == 0.0f) ? 1.0f : (s / 128.0f);
                outScales[warpId] = scale;
                outBiases[warpId] = bias;
                invScale = 1.0f / scale;
            }
            invScale = __shfl_sync(mask, invScale, 0);

            for (std::size_t i = laneId; i < BlockSize; i += cu::WARP_SIZE)
            {
                const float elem = nearbyintf((input[blockStart + i] - bias) * invScale);
                outElements[blockStart + i] = static_cast<f8>(elem);
            }
        }

        template<int BlockSize>
        __global__ void decodeKernel(std::size_t n,
                                     const f8* elements,
                                     const float* scales,
                                     const float* biases,
                                     float* out)
        {
            const std::size_t stride = blockDim.x * gridDim.x;

            for (std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride)
            {
                const std::size_t block = idx / BlockSize;
                const float decoded = static_cast<float>(elements[idx]);
                out[idx] = decoded * scales[block] + biases[block];
            }
        }

        template<int BlockSize>
        __global__ void encodeKernel(std::size_t n,
                                     const float* in,
                                     const float* scales,
                                     const float* biases,
                                     f8* elements)
        {
            const std::size_t stride = blockDim.x * gridDim.x;

            for (std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride)
            {
                const std::size_t block = idx / BlockSize;
                const float val = (in[idx] - biases[block]) / scales[block];
                elements[idx] = static_cast<f8>(val);
            }
        }
    } // namespace

    template<int BlockSize>
    void launchDecodeKernel(std::size_t n,
                            const f8* elements,
                            const float* scales,
                            const float* biases,
                            float* out)
    {
        if (n == 0)
            return;
        const std::size_t blocks = std::min((n + cu::THREADS_PER_BLOCK - 1) / cu::THREADS_PER_BLOCK, MAX_BLOCKS);
        decodeKernel<BlockSize><<<blocks, cu::THREADS_PER_BLOCK>>>(
            n, elements, scales, biases, out);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

    template<int BlockSize>
    void launchEncodeKernel(std::size_t n,
                            const float* in,
                            float* scales,
                            float* biases,
                            f8* elements)
    {
        if (n == 0)
            return;
        const std::size_t blocks = std::min((n + cu::THREADS_PER_BLOCK - 1) / cu::THREADS_PER_BLOCK, MAX_BLOCKS);
        const std::size_t nBlocks = (n + BlockSize - 1) / BlockSize; // ceil division
        quantizeMaxAbsBiasKernel<BlockSize><<<blocks, cu::THREADS_PER_BLOCK>>>(
            nBlocks, in, scales, biases, elements);
    }

    // BFP float 8 version
    template<int BlockSize>
    void launchEncodeKernel(std::size_t n,
                            const float* in,
                            float* scales,
                            float* biases,
                            bfp::Float8_E4M3* elements)
    {
        launchEncodeKernel<BlockSize>(n,
                                      in,
                                      scales,
                                      biases,
                                      reinterpret_cast<f8*>(elements));
    }

    template<int BlockSize>
    void launchEncode2D(
        std::size_t rows,
        std::size_t cols,
        const float* input,
        float* outScales,
        float* outBiases,
        bfp::Float8_E4M3* outElements)
    {
        if (rows == 0 || cols == 0)
            return;

        const int blocksPerRow = (rows + BlockSize - 1) / BlockSize;
        const int blocksPerCol = (cols + BlockSize - 1) / BlockSize;
        const int numBlocks = blocksPerRow * blocksPerCol;

        // One warp per tensor block
        constexpr int warpsPerBlock = 4; // tunable
        constexpr int threadsPerBlock = warpsPerBlock * 32;

        const int gridBlocks =
            (numBlocks + warpsPerBlock - 1) / warpsPerBlock;

        quantizeMaxAbsBias2D<BlockSize, BlockSize>
            <<<gridBlocks, threadsPerBlock>>>(
                rows,
                cols,
                blocksPerCol,
                input,
                outScales,
                outBiases,
                reinterpret_cast<f8*>(outElements));

        BFP_CUDA_CHECK(cudaGetLastError());
    }

#define INSTANTIATE_FP8_QUANT(BLOCK_SIZE)                                                                       \
    template void launchDecodeKernel<BLOCK_SIZE>(std::size_t, const f8*, const float*, const float*, float*);   \
    template void launchEncodeKernel<BLOCK_SIZE>(std::size_t, const float*, float*, float*, f8*);               \
    template void launchEncodeKernel<BLOCK_SIZE>(std::size_t, const float*, float*, float*, bfp::Float8_E4M3*); \
    template void launchEncode2D<BLOCK_SIZE>(std::size_t, std::size_t, const float*, float*, float*, bfp::Float8_E4M3*);

    INSTANTIATE_FP8_QUANT(2)
    INSTANTIATE_FP8_QUANT(4)
    INSTANTIATE_FP8_QUANT(8)
    INSTANTIATE_FP8_QUANT(16)
    INSTANTIATE_FP8_QUANT(32)
    INSTANTIATE_FP8_QUANT(64)
    INSTANTIATE_FP8_QUANT(128)
    INSTANTIATE_FP8_QUANT(256)

#undef INSTANTIATE_FP8_QUANT
}
