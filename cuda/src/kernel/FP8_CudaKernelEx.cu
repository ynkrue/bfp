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

        const uint32_t* packed_x_elements = reinterpret_cast<const uint32_t*>(x_elements);
        const uint32_t* packed_y_elements = reinterpret_cast<const uint32_t*>(y_elements);

        extern __shared__ __half warpSums[]; // block-local buffer: one slot per warp

        // Grid-stride loop so the warp can process multiple tensor blocks.
        for (int tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;         //tensorBlock = the "index" of my warp
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            __half2 partial2 =  __float2half2_rn(0.0f);

            if (tensorBlock < tensorBlockCount)
            {
                const int blockStart = tensorBlock * blockSize;
                // Per-block metadata; shared by all lanes in this warp.
                const __half2 scale_x2 = __float2half2_rn(x_scales[tensorBlock]);
                const __half2 bias_x2 = __float2half2_rn(x_biases[tensorBlock]);
                const __half2 scale_y2 = __float2half2_rn(y_scales[tensorBlock]);
                const __half2 bias_y2 = __float2half2_rn(y_biases[tensorBlock]);

                for (int local = lane; 4*local < blockSize; local += 32)    //changes here
                {
                    const int idx = blockStart/4 + local;   //changes here
                    if (idx*4 < n)
                    {
                        const uint32_t raw_x_32 = packed_x_elements[idx/2];
                        const uint32_t raw_y_32 = packed_y_elements[idx/2];

                        const uint16_t raw_x_1 = (uint16_t)(raw_x_32);       // Bytes 0-1
                        const uint16_t raw_x_2 = (uint16_t)(raw_x_32 >> 16); // Bytes 2-3
                        const uint16_t raw_y_1 = (uint16_t)(raw_y_32);       // Bytes 0-1
                        const uint16_t raw_y_2 = (uint16_t)(raw_y_32 >> 16); // Bytes 2-3

                        const __half2 decoded_x1 =  __nv_cvt_fp8x2_to_halfraw2(raw_x_1, __NV_E4M3);
                        const __half2 decoded_x2 =  __nv_cvt_fp8x2_to_halfraw2(raw_x_2, __NV_E4M3);
                        const __half2 decoded_y1 =  __nv_cvt_fp8x2_to_halfraw2(raw_y_1, __NV_E4M3);
                        const __half2 decoded_y2 =  __nv_cvt_fp8x2_to_halfraw2(raw_y_2, __NV_E4M3);

                        const __half2 val_x1 = __hfma2(decoded_x1, scale_x2, bias_x2);        //geht nicht weil scale_x, bias_x float sind
                        const __half2 val_y1 = __hfma2(decoded_y1, scale_y2, bias_y2);
                        const __half2 val_x2 = __hfma2(decoded_x2, scale_x2, bias_x2);
                        const __half2 val_y2 = __hfma2(decoded_y2, scale_y2, bias_y2);

                        partial2 = __hfma2(val_x1, val_y1, partial2);
                        partial2 = __hfma2(val_x2, val_y2, partial2);
                    }
                }
            }
            
            __half partial = __hadd(partial2.x, partial2.y);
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
