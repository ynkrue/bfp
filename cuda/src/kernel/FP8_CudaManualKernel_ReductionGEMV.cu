#include "bfp/cu/kernel/FP8_CudaManualKernel.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/utils.h"

namespace bfp::cu::kernel::manual
{
    using bfp::cu::THREADS_PER_BLOCK;

    // ========================================================= GEMV =========================================================

    __device__ void warpReduce(volatile float* sdata, int tid)
    {
        float v = sdata[tid] + sdata[tid + 32];
        v = __reduce_and_sync(0xFFFFFFFF, v);
        sdata[tid] = v;
    }


    __global__ void RowReductionKernel(std::size_t m, std::size_t n,
                                       const float* A,
                                       float* result)
    {
        //TODO what if n is odd and what if block_dim_n is odd
        //TODO and do we reach any limits of size?
        //TODO even, what if it is not a power of two?

        extern __shared__ float sdata[];  //each column is a different block, so each column 
        const int row = blockIdx.y;
        const int tid = threadIdx.x;

        if(tid >= n) return;    //??
        if(row >= m) return;    //??    should both not happen ever

        sdata[tid] = A[tid * m + row]; //load element of the column into shared memory
        sdata[tid+(n/2)] = A[(tid + (n/2)) * m + row];   //TODO maybe protect with if

        __syncthreads();

        for(unsigned int s = n/2; s > 32; s >>= 1)
        {
            if(tid < s)
            {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if(tid < 32) warpReduce(sdata, tid);

        if(tid == 0)
        {
            result[row] = sdata[0];
        }
    }


    /**
     * @brief Manual naive matrix-vector multiplication y = Ax.
     *
     * Parallel layout:
     *  CUDA thread block contains exactly one 2d-Tensor block and a limited number of threads,
     *  which work off the complete Block.
     */
    template<int BlockSize>
    __global__ void GEMVKernelManual(std::size_t m, std::size_t n,
                                     const float* alpha,
                                     const f8* A_elements,
                                     const float* A_scales,
                                     const float* A_biases, int lda,
                                     const f8* x_elements,
                                     const float* x_scales,
                                     const float* x_biases,
                                     const float* beta,
                                     float* partial_results)
    {
        const std::size_t blocks_dim_m = m / BlockSize;
        const std::size_t blocks_dim_n = n / BlockSize;

        // Calculate Tensor Block Index. If Tensor bocks are not the same as GPU Blocks, this calucaltion is more complicated

        /* Tensor Blocks in Row Major */
        const std::size_t A_tblock_index = blockIdx.x * gridDim.y + blockIdx.y;

        /* Tensor Blocks in Col Major */
        // const unsigend A_tblock_index = blockIdx.y * gridDim.x + blockIdx.x;

        const std::size_t col_tblock = blockIdx.x; // The collum of tensor block in A the collum which is being worked at is is, also the index of the tensorblock in x

	    const std::size_t x_start = blockIdx.y * blockDim.y;
	    const std::size_t global_row = blockIdx.y * blockDim.y + threadIdx.y;

        const std::size_t A_tblock_base = A_tblock_index * BlockSize * BlockSize; // index of element[0][0] of TensorBlock inside all of A

        /* read tensor block scale and bias for A and x */
        const float scaleA = A_scales[A_tblock_index];
        const float biasA = A_biases[A_tblock_index];

        const float scalex = static_cast<float>(x_scales[col_tblock]);
        const float biasx = static_cast<float>(x_biases[col_tblock]);

        float sum = 0.f;
        // Assume collum major inside tensor blocks.
        for (std::size_t col = 0; col < BlockSize; ++col)
        {
            const float aVal = static_cast<float>(A_elements[A_tblock_base + col * BlockSize + threadIdx.y]) * scaleA + biasA;
            const float xVal = static_cast<float>(x_elements[x_start + col]) * scalex + biasx; 
            sum += aVal * xVal;
        }
        // Add atimicly over different blocks
        partial_results[global_row + m * col_tblock] = sum;
    }

    template<int BlockSize>
    void launchGEMVKernelManual_Reduction(bfp::kernel::KernelMatOp trans,
                                std::size_t m, std::size_t n,
                                const float* alpha,
                                const Float8_E4M3* A_elements,
                                const float* A_scales,
                                const float* A_biases, int lda,
                                const Float8_E4M3* x_elements,
                                const float* x_scales,
                                const float* x_biases, int incx,
                                const float* beta,
                                Float8_E4M3* y_elements,
                                float* y_scales,
                                float* y_biases, int incy,
                                cudaStream_t stream)
    {

      // Just ignore too small blocksizes
        if constexpr (BlockSize >= 32)
        {
            const std::size_t blocks_dim_m = m / BlockSize;
            const std::size_t blocks_dim_n = n / BlockSize;

            // Split work like that: create a grid that exactly matches the tensor blocks
            // Inside each tensor block work on all elements in one dimension at the same time

            // Eg: for a 1024x1024 Matrix with 128x128 Tensor Blocks,
            // create a grid out of 8x8 gpu-blocks, and inside each block work with 128 threads

            dim3 blockDim(1, BlockSize);
            dim3 gridDim(blocks_dim_n, blocks_dim_m);

            float* partial_results = nullptr;
            cudaMalloc(&partial_results, m * blocks_dim_n * sizeof(float));     // allocate vector to hold result y
            //cudaMemset(partial_results, 0, m * blocks_dim_n * sizeof(float));

            // TODO: initalise result to y, if alpha is not 0
            BFP_CUDA_CHECK(cudaGetLastError());

            GEMVKernelManual<BlockSize><<<gridDim, blockDim>>>(
                m, n,
                alpha,
                detail::toDevicePtr(A_elements), A_scales, A_biases, lda,
                detail::toDevicePtr(x_elements), x_scales, x_biases,
                beta, partial_results);

            //We need blocks_dim_n/2 threads to reduce each row

            BFP_CUDA_CHECK(cudaGetLastError());

            dim3 blockDim2(blocks_dim_n / 2, 1);
            dim3 gridDim2(1, m);

            const unsigned int shared_bytes = n/2 * sizeof(float);  //TODO muss sizeof(float) sein?

            BFP_CUDA_CHECK(cudaGetLastError());

            float* result = nullptr;
            cudaMalloc(&result, n * sizeof(float)); // allocate vector to hold result y
	        cudaMemset(result, 0, n * sizeof(float));

            BFP_CUDA_CHECK(cudaGetLastError());

            RowReductionKernel<<<gridDim2, blockDim2, shared_bytes, stream>>>(
                m, blocks_dim_n,
                partial_results,
                result
            );
        
            BFP_CUDA_CHECK(cudaGetLastError());

            // TODO: also use alpha and beta
            // TODO: requantisation of result

            bfp::cu::quantization::launchEncodeKernel<BlockSize>(m, result,
                                                                y_scales,
                                                                y_biases,
                                                                detail::toDevicePtr(y_elements),
                                                                stream);

	        cudaFree(result);
	    
            BFP_CUDA_CHECK(cudaGetLastError());
        } else {
            assert(false && "BlockSize too small for GEMVKernelManual_Reduction");
        }
    }


    // template GEMV
    template void launchGEMVKernelManual_Reduction<2>(bfp::kernel::KernelMatOp,
                                            std::size_t, std::size_t,
                                            const float*,
                                            const Float8_E4M3*,
                                            const float*,
                                            const float*,
                                            int,
                                            const Float8_E4M3*,
                                            const float*,
                                            const float*,
                                            int,
                                            const float*,
                                            Float8_E4M3*,
                                            float*,
                                            float*,
                                            int,
                                            cudaStream_t);
    template void launchGEMVKernelManual_Reduction<4>(bfp::kernel::KernelMatOp,
                                            std::size_t, std::size_t,
                                            const float*,
                                            const Float8_E4M3*,
                                            const float*,
                                            const float*,
                                            int,
                                            const Float8_E4M3*,
                                            const float*,
                                            const float*,
                                            int,
                                            const float*,
                                            Float8_E4M3*,
                                            float*,
                                            float*,
                                            int,
                                            cudaStream_t);
    template void launchGEMVKernelManual_Reduction<8>(bfp::kernel::KernelMatOp,
                                            std::size_t, std::size_t,
                                            const float*,
                                            const Float8_E4M3*,
                                            const float*,
                                            const float*,
                                            int,
                                            const Float8_E4M3*,
                                            const float*,
                                            const float*,
                                            int,
                                            const float*,
                                            Float8_E4M3*,
                                            float*,
                                            float*,
                                            int,
                                            cudaStream_t);
    template void launchGEMVKernelManual_Reduction<16>(bfp::kernel::KernelMatOp,
                                             std::size_t, std::size_t,
                                             const float*,
                                             const Float8_E4M3*,
                                             const float*,
                                             const float*,
                                             int,
                                             const Float8_E4M3*,
                                             const float*,
                                             const float*,
                                             int,
                                             const float*,
                                             Float8_E4M3*,
                                             float*,
                                             float*,
                                             int,
                                             cudaStream_t);
    template void launchGEMVKernelManual_Reduction<32>(bfp::kernel::KernelMatOp,
                                             std::size_t, std::size_t,
                                             const float*,
                                             const Float8_E4M3*,
                                             const float*,
                                             const float*,
                                             int,
                                             const Float8_E4M3*,
                                             const float*,
                                             const float*,
                                             int,
                                             const float*,
                                             Float8_E4M3*,
                                             float*,
                                             float*,
                                             int,
                                             cudaStream_t);
    template void launchGEMVKernelManual_Reduction<64>(bfp::kernel::KernelMatOp,
                                             std::size_t, std::size_t,
                                             const float*,
                                             const Float8_E4M3*,
                                             const float*,
                                             const float*,
                                             int,
                                             const Float8_E4M3*,
                                             const float*,
                                             const float*,
                                             int,
                                             const float*,
                                             Float8_E4M3*,
                                             float*,
                                             float*,
                                             int,
                                             cudaStream_t);
    template void launchGEMVKernelManual_Reduction<128>(bfp::kernel::KernelMatOp,
                                              std::size_t, std::size_t,
                                              const float*,
                                              const Float8_E4M3*,
                                              const float*,
                                              const float*,
                                              int,
                                              const Float8_E4M3*,
                                              const float*,
                                              const float*,
                                              int,
                                              const float*,
                                              Float8_E4M3*,
                                              float*,
                                              float*,
                                              int,
                                              cudaStream_t);
    template void launchGEMVKernelManual_Reduction<256>(bfp::kernel::KernelMatOp,
                                              std::size_t, std::size_t,
                                              const float*,
                                              const Float8_E4M3*,
                                              const float*,
                                              const float*,
                                              int,
                                              const Float8_E4M3*,
                                              const float*,
                                              const float*,
                                              int,
                                              const float*,
                                              Float8_E4M3*,
                                              float*,
                                              float*,
                                              int,
                                              cudaStream_t);
}
