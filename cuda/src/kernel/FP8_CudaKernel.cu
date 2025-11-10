#include "bfp/cu/kernel/FP8_CudaKernel.h"
#include "bfp/utils.h"

namespace bfp::cu::kernel::detail
{
    __inline__ __device__ float warpReduceSum(float val)
    {
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        return val;
    }

    __global__ void dotKernel(int blockSize, int n,
                              const Float8_E4M3* __restrict__ x_elements,
                              const float* __restrict__ x_scales,
                              const float* __restrict__ x_biases,
                              const Float8_E4M3* __restrict__ y_elements,
                              const float* __restrict__ y_scales,
                              const float* __restrict__ y_biases,
                              float* __restrict__ result)
    {
        // TODO optimizations:
        //      - vectorized loads / shared-memory-staging
        //      - remove atomic add
        //      - use native __nv__fp8__e4m3 layout
        //      - find optimal thread_per_block

        const int tensorBlock = blockIdx.x;
        const int blockStart = tensorBlock * blockSize;

        if (blockStart >= n) return;

        // One scale/bias pair per tensor block, cached in registers.
        const float scale_x = x_scales[tensorBlock];
        const float bias_x = x_biases[tensorBlock];
        const float scale_y = y_scales[tensorBlock];
        const float bias_y = y_biases[tensorBlock];

        float partial = 0.f;

        // Strided loop lets a fixed threads per block cover any BlockSize.
        for (int local = threadIdx.x; local < blockSize; local += blockDim.x)
        {
            const int idx = blockStart + local;
            if (idx < n)
            {
                const float val_x = static_cast<float>(x_elements[idx]) * scale_x + bias_x;
                const float val_y = static_cast<float>(y_elements[idx]) * scale_y + bias_y;
                partial = __fmaf_rn(val_x, val_y, partial);
            }
        }

        // reduce over local warp
        partial = warpReduceSum(partial); // each warp now holds its sum
        extern __shared__ float sharedSums[];
        if ((threadIdx.x & 31) == 0) // one write per warp (lane 0)
        {
            sharedSums[threadIdx.x >> 5] = partial;
        }
        __syncthreads();

        // reduce over all warps of block
        const int warpCount = blockDim.x / 32;
        if (threadIdx.x < warpCount) // only warp 0 sums
        {
            float sum = sharedSums[threadIdx.x];
            sum = warpReduceSum(sum);

            // TODO: find more efficient alternative to atomic add
            if (threadIdx.x == 0) // one write per block
            {
                atomicAdd(result, sum);
            }
        }
    }

    void launchDotKernel(int blockSize, int threadsPerBlock, int n,
                         const Float8_E4M3* x_elements,
                         const float* x_scales,
                         const float* x_biases,
                         const Float8_E4M3* y_elements,
                         const float* y_scales,
                         const float* y_biases,
                         float* result,
                         cudaStream_t stream)
    {
        if (n == 0) return;

        const int tensorBlocks = (n + blockSize - 1) / blockSize;
        const int sharedBytes = (threadsPerBlock / 32) * sizeof(float);

        dotKernel<<<tensorBlocks, threadsPerBlock, sharedBytes, stream>>>(
            blockSize, n,
            x_elements, x_scales, x_biases,
            y_elements, y_scales, y_biases,
            result);
        BFP_CUDA_CHECK(cudaGetLastError());
    }
}
