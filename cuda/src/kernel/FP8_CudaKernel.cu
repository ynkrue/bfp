#include "bfp/cu/kernel/FP8_CudaKernel.h"
#include "bfp/utils.h"

#include <algorithm>
#include <cuda_fp8.h>

namespace bfp::cu::kernel
{
    namespace
    {
        constexpr int kWarpSize = 32;
        constexpr int kTensorBlocksPerWarp = FP8_TENSOR_BLOCKS_PER_WARP;

        __inline__ __device__ double warpReduceSum(double val)
        {
            for (int offset = kWarpSize / 2; offset > 0; offset >>= 1)
            {
                val += __shfl_down_sync(0xffffffff, val, offset);
            }
            return val;
        }

        __device__ inline float4 loadFp8x4(const f8* ptr, int base)
        {
            __nv_fp8x4_e4m3 packed{};
            __nv_fp8x4_storage_t raw = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                raw |= static_cast<__nv_fp8x4_storage_t>(
                           reinterpret_cast<const unsigned char*>(ptr)[base + i])
                       << (8 * i);
            }
            packed.__x = raw;
            return static_cast<float4>(packed);
        }
    } // namespace

    __global__ void dotKernel(int blockSize,
                              int tensorBlockCount,
                              int n,
                              const f8* __restrict__ x_elements,
                              const float* __restrict__ x_scales,
                              const float* __restrict__ x_biases,
                              const f8* __restrict__ y_elements,
                              const float* __restrict__ y_scales,
                              const float* __restrict__ y_biases,
                              double* __restrict__ partials,
                              int partialCount)
    {
        const int warpsPerBlock = blockDim.x / kWarpSize;
        const int warpId = threadIdx.x / kWarpSize;
        const int lane = threadIdx.x & (kWarpSize - 1);
        const int warpTileBlocks = kTensorBlocksPerWarp;
        const int ctaTileBlocks = warpsPerBlock * warpTileBlocks;

        extern __shared__ unsigned char smem[];
        float* smScaleX = reinterpret_cast<float*>(smem);
        float* smBiasX = smScaleX + ctaTileBlocks;
        float* smScaleY = smBiasX + ctaTileBlocks;
        float* smBiasY = smScaleY + ctaTileBlocks;
        double* warpSums = reinterpret_cast<double*>(smBiasY + ctaTileBlocks);

        double blockTotal = 0.0;

        for (int tileBase = blockIdx.x * ctaTileBlocks;
             tileBase < tensorBlockCount;
             tileBase += gridDim.x * ctaTileBlocks)
        {
            for (int idx = threadIdx.x; idx < ctaTileBlocks; idx += blockDim.x)
            {
                const int globalBlock = tileBase + idx;
                float sx = 0.0f, bx = 0.0f, sy = 0.0f, by = 0.0f;
                if (globalBlock < tensorBlockCount)
                {
                    sx = x_scales[globalBlock];
                    bx = x_biases[globalBlock];
                    sy = y_scales[globalBlock];
                    by = y_biases[globalBlock];
                }
                smScaleX[idx] = sx;
                smBiasX[idx] = bx;
                smScaleY[idx] = sy;
                smBiasY[idx] = by;
            }
            __syncthreads();

            double warpAccum = 0.0;

            for (int local = 0; local < warpTileBlocks; ++local)
            {
                const int tileOffset = warpId * warpTileBlocks + local;
                const int tensorBlock = tileBase + tileOffset;
                if (tensorBlock >= tensorBlockCount) break;

                const float scale_x = smScaleX[tileOffset];
                const float bias_x = smBiasX[tileOffset];
                const float scale_y = smScaleY[tileOffset];
                const float bias_y = smBiasY[tileOffset];

                const int blockStart = tensorBlock * blockSize;
                const int blockEnd =
                    min(blockStart + blockSize, n);
                if (blockEnd <= blockStart) continue;

                const int blockElems = blockEnd - blockStart;
                const int vecCount = blockElems / 4;
                const int tail = blockElems - vecCount * 4;

                for (int vec = lane; vec < vecCount; vec += kWarpSize)
                {
                    const int elemBase = blockStart + vec * 4;
                    const float4 xVals = loadFp8x4(x_elements, elemBase);
                    const float4 yVals = loadFp8x4(y_elements, elemBase);

                    float vx = fmaf(xVals.x, scale_x, bias_x);
                    float vy = fmaf(yVals.x, scale_y, bias_y);
                    warpAccum += static_cast<double>(vx) * static_cast<double>(vy);

                    vx = fmaf(xVals.y, scale_x, bias_x);
                    vy = fmaf(yVals.y, scale_y, bias_y);
                    warpAccum += static_cast<double>(vx) * static_cast<double>(vy);

                    vx = fmaf(xVals.z, scale_x, bias_x);
                    vy = fmaf(yVals.z, scale_y, bias_y);
                    warpAccum += static_cast<double>(vx) * static_cast<double>(vy);

                    vx = fmaf(xVals.w, scale_x, bias_x);
                    vy = fmaf(yVals.w, scale_y, bias_y);
                    warpAccum += static_cast<double>(vx) * static_cast<double>(vy);
                }

                const int tailStart = blockStart + vecCount * 4;
                for (int t = lane; t < tail; t += kWarpSize)
                {
                    const int idx = tailStart + t;
                    if (idx >= blockEnd) break;
                    const float decoded_x = static_cast<f32>(x_elements[idx]);
                    const float decoded_y = static_cast<f32>(y_elements[idx]);
                    const float val_x = fmaf(decoded_x, scale_x, bias_x);
                    const float val_y = fmaf(decoded_y, scale_y, bias_y);
                    warpAccum += static_cast<double>(val_x) * static_cast<double>(val_y);
                }
            }

            const double warpSum = warpReduceSum(warpAccum);
            if (lane == 0)
            {
                warpSums[warpId] = warpSum;
            }
            __syncthreads();

            if (warpId == 0)
            {
                const int warpCount = warpsPerBlock;
                double tileSum = (lane < warpCount) ? warpSums[lane] : 0.0;
                tileSum = warpReduceSum(tileSum);
                if (lane == 0)
                {
                    blockTotal += tileSum;
                }
            }
            __syncthreads();
        }

        if (threadIdx.x == 0 && blockIdx.x < partialCount)
        {
            partials[blockIdx.x] = blockTotal;
        }
    }

    void launchDotKernel(int blockSize, int threadsPerBlock, int n,
                         const f8* x_elements,
                         const float* x_scales,
                         const float* x_biases,
                         const f8* y_elements,
                         const float* y_scales,
                         const float* y_biases,
                         double* partials,
                         int partialCount,
                         cudaStream_t stream)
    {
        if (n == 0 || partialCount == 0) return;

        const int tensorBlocks = (n + blockSize - 1) / blockSize;
        if (tensorBlocks == 0) return;

        const int warpsPerCudaBlock = threadsPerBlock / kWarpSize;
        const int ctaTileBlocks = warpsPerCudaBlock * kTensorBlocksPerWarp;
        const size_t sharedBytes =
            ctaTileBlocks * 4 * sizeof(float) + warpsPerCudaBlock * sizeof(double);

        dotKernel<<<partialCount, threadsPerBlock, sharedBytes, stream>>>(
            blockSize,
            tensorBlocks,
            n,
            x_elements, x_scales, x_biases,
            y_elements, y_scales, y_biases,
            partials,
            partialCount);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

    __global__ void reducePartialsKernel(const double* __restrict__ partials,
                                         int count,
                                         double* __restrict__ result)
    {
        const int lane = threadIdx.x & (kWarpSize - 1);
        const int warpId = threadIdx.x / kWarpSize;
        double sum = 0.0;

        for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
             idx < count;
             idx += blockDim.x * gridDim.x)
        {
            sum += partials[idx];
        }

        sum = warpReduceSum(sum);

        extern __shared__ double warpSums[];
        if (lane == 0)
        {
            warpSums[warpId] = sum;
        }
        __syncthreads();

        if (warpId == 0)
        {
            const int warpCount = blockDim.x / kWarpSize;
            double blockSum = (lane < warpCount) ? warpSums[lane] : 0.0;
            blockSum = warpReduceSum(blockSum);
            if (lane == 0)
            {
                atomicAdd(result, blockSum);
            }
        }
    }

    void reduceDotPartials(const double* partials,
                           int count,
                           double* result,
                           cudaStream_t stream)
    {
        if (count == 0) return;
        const int threads = 256;
        int blocks = (count + threads - 1) / threads;
        blocks = blocks == 0 ? 1 : std::min(blocks, 1024);
        const size_t sharedBytes = (threads / kWarpSize) * sizeof(double);
        reducePartialsKernel<<<blocks, threads, sharedBytes, stream>>>(
            partials, count, result);
        BFP_CUDA_CHECK(cudaGetLastError());
    }
}
