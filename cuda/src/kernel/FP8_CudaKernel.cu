#include "bfp/cu/kernel/FP8_CudaKernel.h"
#include "bfp/utils.h"

namespace bfp::cu::kernel::detail
{
    /**
     * @brief Sums the values held by all lanes of the current warp.
     *
     * Uses shuffle intrinsics so the reduction stays entirely in registers
     * (no shared-memory traffic and no extra synchronisation beyond the warp).
     */
    __inline__ __device__ float warpReduceSum(float val)
    {
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        return val;
    }

    /**
     * @brief Fused FP8 decode + dot product.
     *
     * Parallel strategy:
     *   - Each warp owns one tensor block (block of FP8 values with a single scale/bias pair).
     *   - Within the warp, every lane strides through the block so 32 threads can cover any BlockSize.
     *   - After accumulating its partial dot, the warp reduces via shuffles (register-only reduction).
     *   - Warps deposit their partials into shared memory; CTA thread 0 sums them and does a single
     *     atomic add to the global result.
     *   - A grid-stride loop lets each warp process multiple tensor blocks so all SMs stay busy even
     *     when the total number of blocks is small.
     */
    __global__ void dotKernel(int blockSize,
                              int tensorBlockCount,
                              int n,
                              const Float8_E4M3* __restrict__ x_elements,
                              const float* __restrict__ x_scales,
                              const float* __restrict__ x_biases,
                              const Float8_E4M3* __restrict__ y_elements,
                              const float* __restrict__ y_scales,
                              const float* __restrict__ y_biases,
                              float* __restrict__ result)
    {
        const int warpsPerCTA = blockDim.x / 32;   // how many warps live in this CTA
        const int warpId = threadIdx.x / 32;       // warp index within CTA
        const int lane = threadIdx.x & 31;         // lane index within warp
        const int warpStride = gridDim.x * warpsPerCTA; // how far to jump to reach the next block for this warp

        extern __shared__ float warpSums[]; // CTA buffer: one slot per warp

        // Each warp loops over its tensor blocks in a grid-stride pattern.
        for (int tensorBlock = blockIdx.x * warpsPerCTA + warpId;
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            float partial = 0.f;
            const bool warpActive = tensorBlock < tensorBlockCount;

            if (warpActive)
            {
                const int blockStart = tensorBlock * blockSize;
                // Load block metadata once per warp; reused by all lanes.
                const float scale_x = x_scales[tensorBlock];
                const float bias_x = x_biases[tensorBlock];
                const float scale_y = y_scales[tensorBlock];
                const float bias_y = y_biases[tensorBlock];

                for (int local = lane; local < blockSize; local += 32)
                {
                    const int idx = blockStart + local;
                    if (idx < n)
                    {
                        const float val_x = static_cast<float>(x_elements[idx]) * scale_x + bias_x;
                        const float val_y = static_cast<float>(y_elements[idx]) * scale_y + bias_y;
                        partial = __fmaf_rn(val_x, val_y, partial);
                    }
                }
            }

        partial = warpReduceSum(partial); // warp-level reduction stays in registers

            if (lane == 0)
            {
                warpSums[warpId] = warpActive ? partial : 0.0f;
            }
            __syncthreads();

            if (threadIdx.x == 0)
            {
                const int blockBase = tensorBlock - warpId;
                int remaining = tensorBlockCount - blockBase;
                if (remaining < 0) remaining = 0;
                const int activeWarps =
                    remaining < warpsPerCTA ? remaining : warpsPerCTA;

                float ctaSum = 0.0f;
                for (int w = 0; w < activeWarps; ++w)
                {
                    ctaSum += warpSums[w];
                }
                if (ctaSum != 0.0f)
                {
                    // One atomic add per CTA iteration keeps contention low.
                    atomicAdd(result, ctaSum);
                }
            }
            __syncthreads(); // ensure warpSums is safe for next iteration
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
        const int warpsPerCTA = threadsPerBlock / 32;
        const int gridSize = (tensorBlocks + warpsPerCTA - 1) / warpsPerCTA;
        const size_t sharedBytes = warpsPerCTA * sizeof(float);

        dotKernel<<<gridSize, threadsPerBlock, sharedBytes, stream>>>(
            blockSize,
            tensorBlocks,
            n,
            x_elements, x_scales, x_biases,
            y_elements, y_scales, y_biases,
            result);
        BFP_CUDA_CHECK(cudaGetLastError());
    }
}
