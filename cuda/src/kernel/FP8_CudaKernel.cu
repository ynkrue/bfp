#include "bfp/cu/kernel/FP8_CudaKernel.h"
#include "bfp/utils.h"
#include "bfp/cu/scalar/Float8_E4M3_Utils.cuh"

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
     * Parallel layout (bullet style):
     *   • CUDA thread block contains several warps; each warp processes exactly one tensor block at a time.
     *   • Tensor block = BlockSize FP8 elements that share one scale/bias pair.
     *   • Within a warp, lanes stride by 32 so all elements of the tensor block are decoded in parallel.
     *   • Warp performs a register-only reduction (shuffle) and writes one float into shared memory.
     *   • CTA thread 0 sums warp contributions once per loop iteration and issues a single atomicAdd.
     *   • Grid-stride loop (tensorBlock += warpStride) keeps every warp busy even if tensorBlockCount is small.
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
        const int warpsPerCudaBlock = blockDim.x / 32;         // warps per CUDA thread block
        const int warpId = threadIdx.x / 32;                   // warp slot inside this block
        const int lane = threadIdx.x & 31;                     // lane within the warp
        const int warpStride = gridDim.x * warpsPerCudaBlock;  // next tensor block handled by this warp

        extern __shared__ float warpSums[]; // block-local buffer: one slot per warp

        // Grid-stride loop so the warp can process multiple tensor blocks.
        for (int tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            float partial = 0.f;

            if (tensorBlock < tensorBlockCount)
            {
                const int blockStart = tensorBlock * blockSize;
                // Per-block metadata; shared by all lanes in this warp.
                const float scale_x = x_scales[tensorBlock];
                const float bias_x = x_biases[tensorBlock];
                const float scale_y = y_scales[tensorBlock];
                const float bias_y = y_biases[tensorBlock];

                for (int local = lane; local < blockSize; local += 32)
                {
                    const int idx = blockStart + local;
                    if (idx < n)
                    {
                        const uint8_t raw_x = x_elements[idx].value;
                        const uint8_t raw_y = y_elements[idx].value;
                        const float decoded_x = bfp::cu::detail::fp8_to_fp32_device(raw_x);
                        const float decoded_y = bfp::cu::detail::fp8_to_fp32_device(raw_y);
                        const float val_x = fmaf(decoded_x, scale_x, bias_x);
                        const float val_y = fmaf(decoded_y, scale_y, bias_y);
                        partial = __fmaf_rn(val_x, val_y, partial);
                    }
                }
            }

            // Warp-level reduction (all lanes participate)
            partial = warpReduceSum(partial);

            if (lane == 0)
            {
                warpSums[warpId] = (tensorBlock < tensorBlockCount) ? partial : 0.0f;
            }
            __syncthreads();

            if (threadIdx.x == 0)
            {
                // blockBase = first tensor block handled by this CUDA block in this iteration.
                const int blockBase = tensorBlock - warpId;
                int remaining = tensorBlockCount - blockBase;
                if (remaining < 0) remaining = 0;
                const int activeWarps =
                    remaining < warpsPerCudaBlock ? remaining : warpsPerCudaBlock;

                float ctaSum = 0.0f;
                for (int w = 0; w < activeWarps; ++w)
                {
                    ctaSum += warpSums[w];
                }
                if (ctaSum != 0.0f)
                {
                    // One atomic add per CUDA block iteration keeps contention low.
                    atomicAdd(result, ctaSum);
                }
            }
            __syncthreads(); // shared buffer reused next loop iteration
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
        const int warpsPerCudaBlock = threadsPerBlock / 32;
        const int cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        dotKernel<<<cudaBlocks, threadsPerBlock, sharedBytes, stream>>>(
            blockSize,
            tensorBlocks,
            n,
            x_elements, x_scales, x_biases,
            y_elements, y_scales, y_biases,
            result);
        BFP_CUDA_CHECK(cudaGetLastError());
    }
}
