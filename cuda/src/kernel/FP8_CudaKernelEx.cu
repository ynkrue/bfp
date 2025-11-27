#include "bfp/cu/kernel/FP8_CudaKernel.h"
#include "bfp/utils.h"
#include "bfp/cu/scalar/Float8_E4M3_Utils.cuh"
#include <cassert>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#define DEVICE_CACHELINE_SIZE 128
#define WARP_SIZE 32
#define BLOCK_DIM_X 256

namespace bfp::cu::kernelEx::detail
{
    /**
     * @brief Sums the values held by all lanes of the current warp.
     *
     * Uses shuffle intrinsics so the reduction stays entirely in registers
     * (no shared-memory traffic and no extra synchronisation beyond the warp).
     */
    __inline__ __device__ __half warpReduceSum(__half val)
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
        //TODO: Q @Yannick: werum isch das so strukturiert?
        const int warpsPerCudaBlock = blockDim.x / 32;         // warps per CUDA thread block
        const int warpId = threadIdx.x / 32;                   // warp slot inside this block
        const int lane = threadIdx.x & 31;                     // lane within the warp
        const int warpStride = gridDim.x * warpsPerCudaBlock;  // next tensor block handled by this warp        = total number of warps

        const uint16_t* packed_x_elements = reinterpret_cast<const uint16_t*>(x_elements);
        const uint16_t* packed_y_elements = reinterpret_cast<const uint16_t*>(y_elements);

        extern __shared__ __half warpSums[]; // block-local buffer: one slot per warp

        // Grid-stride loop so the warp can process multiple tensor blocks.
        for (int tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;         //tensorBlock = the "index" of my warp
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            __half partial = 0.f;

            if (tensorBlock < tensorBlockCount)
            {
                const int blockStart = tensorBlock * blockSize;
                // Per-block metadata; shared by all lanes in this warp.
                const __half scale_x = __float2half(x_scales[tensorBlock]);
                const __half bias_x = __float2half(x_biases[tensorBlock]);
                const __half scale_y = __float2half(y_scales[tensorBlock]);
                const __half bias_y = __float2half(y_biases[tensorBlock]);

                for (int local = 2*lane; local < blockSize; local += 64)    //changes here
                {
                    const int idx = blockStart + local;
                    if (idx < n-1)
                    {
                        const uint16_t raw_x = packed_x_elements[idx/2];
                        const uint16_t raw_y = packed_y_elements[idx/2];

                        const __half2 decoded_x =  __nv_cvt_fp8x2_to_halfraw2(raw_x, __NV_E4M3);
                        const __half2 decoded_y =  __nv_cvt_fp8x2_to_halfraw2(raw_y, __NV_E4M3);
                        const __half val_x1 = __hfma(decoded_x.x, scale_x, bias_x);        //geht nicht weil scale_x, bias_x float sind
                        const __half val_y1 = __hfma(decoded_y.x, scale_y, bias_y);
                        const __half val_x2 = __hfma(decoded_x.y, scale_x, bias_x);
                        const __half val_y2 = __hfma(decoded_y.y, scale_y, bias_y);
                        partial = __hfma(val_x1, val_y1, partial);
                        partial = __hfma(val_x2, val_y2, partial);
                    }
                }
            }

            // Warp-level reduction (all lanes participate)
            partial = warpReduceSum(partial);

            if (lane == 0)
            {
                warpSums[warpId] = (tensorBlock < tensorBlockCount) ? partial : __float2half(0.0f);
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

                __half ctaSum = 0.0f;
                for (int w = 0; w < activeWarps; ++w)
                {
                    ctaSum += warpSums[w];
                }
                if (ctaSum != __float2half(0.0f))
                {
                    // One atomic add per CUDA block iteration keeps contention low.
                    atomicAdd(result, __half2float(ctaSum));
                }
            }
            __syncthreads(); // shared buffer reused next loop iteration
        }
    }

    //TODO is this even correct?
    void launchGemvKernel(int blockSize, int threadsPerBlock, int n, int m,
                           const Float8_E4M3* x_elements,
                           const float* x_scales,
                           const float* x_biases,
                           const Float8_E4M3* A_elements,
                           const float* A_scales,
                           const float* A_biases,
                           const Float8_E4M3* y_elements,
                           const float* y_scales,
                           const float* y_biases,
                           float* result,
                           cudaStream_t stream)
    {
        // TODO: Not implemented yet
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
