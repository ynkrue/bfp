#include "bfp/cu/kernel/FP8_CudaManualKernel_Tiled.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/utils.h"

namespace bfp::cu::kernel::tiled
{

    /**
     * @brief Manual naive block vector dot product.
     *
     * Reduction optimization as in the recitation session.
     * Parallel layout:
     *  CUDA thread block handles multiple tensor blocks,
     *  depending on the blocksize.
     *  Reduce dot product of the cuda thread block in shared memory.
     *  Process multiple elements for each thread.
     */
    __global__ void dotKernel0(int blockSize,
                              int n,
                              const f8* __restrict__ x_elements,
                              const float* __restrict__ x_scales,
                              const float* __restrict__ x_biases,
                              const f8* __restrict__ y_elements,
                              const float* __restrict__ y_scales,
                              const float* __restrict__ y_biases,
                              float* __restrict__ cta_sums)
    {
        extern __shared__ float cta_sum[];

        int tid = threadIdx.x;
        int i = blockIdx.x * blockDim.x * ITEMS_PER_THREAD + threadIdx.x;

        cta_sum[tid] = 0;
        
        #pragma unroll
        for (unsigned int j = 0; j < ITEMS_PER_THREAD; ++j) {
            int idx = i + j * blockDim.x;
            if (idx < n) {
                int tb_id = idx / blockSize;
                    float x = static_cast<float>(x_elements[idx]);
                    float y = static_cast<float>(y_elements[idx]);
                    cta_sum[tid] += (x_scales[tb_id] * x + x_biases[tb_id]) * (y_scales[tb_id] * y + y_biases[tb_id]);
            }
        }
        
        __syncthreads();

        // Do reduction in shared memory
        // The stride double each iteration (1,2,4,8,...)
        for (unsigned int s=blockDim.x/2; s > 0; s >>= 1) {
            if (tid < s) {
                cta_sum[tid] += cta_sum[tid + s];
            }
            __syncthreads();
        }

        // if (tid == 0) cta_sums[blockIdx.x] = cta_sum[0];
        if (tid == 0) atomicAdd(cta_sums, cta_sum[0]);
    }

    // warp reduction
    __global__ void dotKernel1(int blockSize,
                              int n,
                              const f8* __restrict__ x_elements,
                              const float* __restrict__ x_scales,
                              const float* __restrict__ x_biases,
                              const f8* __restrict__ y_elements,
                              const float* __restrict__ y_scales,
                              const float* __restrict__ y_biases,
                              float* __restrict__ cta_sums)
    {
        extern __shared__ float cta_sum[];

        int tid = threadIdx.x;
        int i = blockIdx.x * blockDim.x * ITEMS_PER_THREAD + threadIdx.x;

        cta_sum[tid] = 0;
        
        #pragma unroll
        for (unsigned int j = 0; j < ITEMS_PER_THREAD; ++j) {
            int idx = i + j * blockDim.x;
            if (idx < n) {
                int tb_id = idx / blockSize;
                    float x = static_cast<float>(x_elements[idx]);
                    float y = static_cast<float>(y_elements[idx]);
                    cta_sum[tid] += (x_scales[tb_id] * x + x_biases[tb_id]) * (y_scales[tb_id] * y + y_biases[tb_id]);
            }
        }
        
        __syncthreads();

        // Do reduction in shared memory
        // The stride double each iteration (1,2,4,8,...)
        for (unsigned int s=blockDim.x/2; s > 32; s >>= 1) {
            if (tid < s) {
                cta_sum[tid] += cta_sum[tid + s];
            }
            __syncthreads();
        }

        if (tid < 32) detail::warpReduceShared(cta_sum, tid);

        // if (tid == 0) cta_sums[blockIdx.x] = cta_sum[0];
        if (tid == 0) atomicAdd(cta_sums, cta_sum[0]);
    }

    // warp reduction in register
    __global__ void dotKernel2(int blockSize,
                              int n,
                              const f8* __restrict__ x_elements,
                              const float* __restrict__ x_scales,
                              const float* __restrict__ x_biases,
                              const f8* __restrict__ y_elements,
                              const float* __restrict__ y_scales,
                              const float* __restrict__ y_biases,
                              float* __restrict__ cta_sums)
    {
        extern __shared__ float cta_sum[];

        int tid = threadIdx.x;
        int i = blockIdx.x * blockDim.x * ITEMS_PER_THREAD + threadIdx.x;

        cta_sum[tid] = 0;
        
        #pragma unroll
        for (unsigned int j = 0; j < ITEMS_PER_THREAD; ++j) {
            int idx = i + j * blockDim.x;
            if (idx < n) {
                int tb_id = idx / blockSize;
                    float x = static_cast<float>(x_elements[idx]);
                    float y = static_cast<float>(y_elements[idx]);
                    cta_sum[tid] += (x_scales[tb_id] * x + x_biases[tb_id]) * (y_scales[tb_id] * y + y_biases[tb_id]);
            }
        }
        
        __syncthreads();

        // Do reduction in shared memory
        // The stride double each iteration (1,2,4,8,...)
        for (unsigned int s=blockDim.x/2; s > 32; s >>= 1) {
            if (tid < s) {
                cta_sum[tid] += cta_sum[tid + s];
            }
            __syncthreads();
        }

        if (tid < 32) detail::warpReduceRegister(cta_sum, tid);

        // if (tid == 0) cta_sums[blockIdx.x] = cta_sum[0];
        if (tid == 0) atomicAdd(cta_sums, cta_sum[0]);
    }

    void launchDotKernel(int blockSize, int n,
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
        
        // define gpu layout
        
        const int num_ctas = (n + THREADS_PER_BLOCK * ITEMS_PER_THREAD - 1) / (THREADS_PER_BLOCK * ITEMS_PER_THREAD); // number of cuda thread blocks
        const int shared_bytes = THREADS_PER_BLOCK * sizeof(float);

        // per cuda thread block recuction
        // float* cta_sums;
        // BFP_CUDA_CHECK(cudaMalloc(&cta_sums, num_ctas * sizeof(float)));

        dotKernel2<<<num_ctas, THREADS_PER_BLOCK, shared_bytes, stream>>>(
            blockSize,
            n,
            detail::toDevicePtr(x_elements), x_scales, x_biases,
            detail::toDevicePtr(y_elements), y_scales, y_biases,
            result);
            // cta_sums);
        // reduce<<<>>>();
        BFP_CUDA_CHECK(cudaGetLastError());
    }
}
