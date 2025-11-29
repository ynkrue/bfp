#include "bfp/cu/kernel/FP8_CudaManualKernel.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/utils.h"

namespace bfp::cu::kernel::manual
{
   
    /**
     * @brief Manual naive block vector dot product.
     *
     * Reduction optimization as in the recitation session.
     * Parallel layout:
     *  CUDA thread block contains multiple tensor blocks,
     *  depending on the blocksize.
     *  Reduce dot product of the cuda thread block in shared memory,
     *  accumulate all blocks using atomic add.
     */
    __global__ void dotKernel0(int blockSize,
                              int n,
                              const f8* __restrict__ x_elements,
                              const float* __restrict__ x_scales,
                              const float* __restrict__ x_biases,
                              const f8* __restrict__ y_elements,
                              const float* __restrict__ y_scales,
                              const float* __restrict__ y_biases,
                              float* __restrict__ ctb_sums)
    {
        extern __shared__ float ctb_sum[];

        int tid = threadIdx.x;
        int global_tid = blockIdx.x * blockDim.x + threadIdx.x;

        if (global_tid >= n) {
            ctb_sum[tid] = 0;
        } else {
            int tb_id = global_tid / blockSize;
            float x = static_cast<float>(x_elements[global_tid]);
            float y = static_cast<float>(y_elements[global_tid]);
            ctb_sum[tid] = (x_scales[tb_id] * x + x_biases[tb_id]) * (y_scales[tb_id] * y + y_biases[tb_id]);
        }
        __syncthreads();

        // Do reduction in shared memory
        // The stride double each iteration (1,2,4,8,...)
        for (unsigned int s=1; s < blockDim.x; s *= 2) {
            // Check if this thread should be active in this iteration
            if (tid % (2*s) == 0) {
                ctb_sum[tid] += ctb_sum[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) ctb_sums[blockIdx.x] = ctb_sum[0];
    }

    // reduce warp divergence
    __global__ void dotKernel1(int blockSize,
                              int n,
                              const f8* __restrict__ x_elements,
                              const float* __restrict__ x_scales,
                              const float* __restrict__ x_biases,
                              const f8* __restrict__ y_elements,
                              const float* __restrict__ y_scales,
                              const float* __restrict__ y_biases,
                              float* __restrict__ ctb_sums)
    {
        extern __shared__ float ctb_sum[];

        int tid = threadIdx.x;
        int global_tid = blockIdx.x * blockDim.x + threadIdx.x;

        if (global_tid >= n) {
            ctb_sum[tid] = 0;
        } else {
            int tb_id = global_tid / blockSize;
            float x = static_cast<float>(x_elements[global_tid]);
            float y = static_cast<float>(y_elements[global_tid]);
            ctb_sum[tid] = (x_scales[tb_id] * x + x_biases[tb_id]) * (y_scales[tb_id] * y + y_biases[tb_id]);
        }
        __syncthreads();

        // Do reduction in shared memory
        // The stride double each iteration (1,2,4,8,...)
        for (unsigned int s=1; s < blockDim.x; s *= 2) {
            int index = 2 * s * tid;
            if (index < blockDim.x) {
                ctb_sum[index] += ctb_sum[index + s];
            }
            __syncthreads();
        }

        if (tid == 0) ctb_sums[blockIdx.x] = ctb_sum[0];
    }

    // reduce bank conflicts
    __global__ void dotKernel2(int blockSize,
                              int n,
                              const f8* __restrict__ x_elements,
                              const float* __restrict__ x_scales,
                              const float* __restrict__ x_biases,
                              const f8* __restrict__ y_elements,
                              const float* __restrict__ y_scales,
                              const float* __restrict__ y_biases,
                              float* __restrict__ ctb_sums)
    {
        extern __shared__ float ctb_sum[];

        int tid = threadIdx.x;
        int global_tid = blockIdx.x * blockDim.x + threadIdx.x;

        if (global_tid >= n) {
            ctb_sum[tid] = 0;
        } else {
            int tb_id = global_tid / blockSize;
            float x = static_cast<float>(x_elements[global_tid]);
            float y = static_cast<float>(y_elements[global_tid]);
            ctb_sum[tid] = (x_scales[tb_id] * x + x_biases[tb_id]) * (y_scales[tb_id] * y + y_biases[tb_id]);
        }
        __syncthreads();

        // Do reduction in shared memory
        // The stride double each iteration (1,2,4,8,...)
        for (unsigned int s=blockDim.x/2; s > 0; s >>= 1) {
            if (tid < s) {
                ctb_sum[tid] += ctb_sum[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) ctb_sums[blockIdx.x] = ctb_sum[0];
    }

    // reduce idle threads
    __global__ void dotKernel3(int blockSize,
                              int n,
                              const f8* __restrict__ x_elements,
                              const float* __restrict__ x_scales,
                              const float* __restrict__ x_biases,
                              const f8* __restrict__ y_elements,
                              const float* __restrict__ y_scales,
                              const float* __restrict__ y_biases,
                              float* __restrict__ ctb_sums)
    {
        extern __shared__ float ctb_sum[];

        int tid = threadIdx.x;
        int global_tid = blockIdx.x * blockDim.x + threadIdx.x;

        if (global_tid >= n) {
            ctb_sum[tid] = 0;
        } else if (global_tid + blockDim.x < n) {
            int tb1_id = global_tid / blockSize;
            int tb2_id = (global_tid+blockDim.x) / blockSize;
            
            float x1 = static_cast<float>(x_elements[global_tid]);
            float y1 = static_cast<float>(y_elements[global_tid]);
            
            float x2 = static_cast<float>(x_elements[global_tid+blockDim.x]);
            float y2 = static_cast<float>(y_elements[global_tid+blockDim.x]);
            
            ctb_sum[tid] = (x_scales[tb1_id] * x1 + x_biases[tb1_id]) * (y_scales[tb1_id] * y1 + y_biases[tb1_id])
                            + (x_scales[tb2_id] * x2 + x_biases[tb2_id]) * (y_scales[tb2_id] * y2 + y_biases[tb2_id]);
        } else {
            int tb_id = global_tid / blockSize;
            
            float x = static_cast<float>(x_elements[global_tid]);
            float y = static_cast<float>(y_elements[global_tid]);
            
            ctb_sum[tid] = (x_scales[tb_id] * x + x_biases[tb_id]) * (y_scales[tb_id] * y + y_biases[tb_id]);
        }
        __syncthreads();

        // Do reduction in shared memory
        // The stride double each iteration (1,2,4,8,...)
        for (unsigned int s=blockDim.x/2; s > 0; s >>= 1) {
            if (tid < s) {
                ctb_sum[tid] += ctb_sum[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) ctb_sums[blockIdx.x] = ctb_sum[0];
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
        
        const int num_ctb = (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK; // number of cuda thread blocks
        const int shared_bytes = THREADS_PER_BLOCK * sizeof(float);

        // per cuda thread block recuction
        float* ctb_sums;
        BFP_CUDA_CHECK(cudaMalloc(&ctb_sums, num_ctb * sizeof(float)));

        dotKernel0<<<num_ctb, THREADS_PER_BLOCK, shared_bytes, stream>>>(
            blockSize,
            n,
            detail::toDevicePtr(x_elements), x_scales, x_biases,
            detail::toDevicePtr(y_elements), y_scales, y_biases,
            ctb_sums);
        // reduce<<<>>>();
        BFP_CUDA_CHECK(cudaGetLastError());
    }
}
