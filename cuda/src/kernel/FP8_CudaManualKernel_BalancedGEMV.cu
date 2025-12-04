#include "bfp/cu/kernel/FP8_CudaManualKernel.h"
#include "bfp/cu/kernel/FP8_CudaManualKernel_BalancedGEMV.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/cu/quantization/FP8_QuantizationKernels.h"
#include "bfp/utils.h"
#include <iostream>

namespace bfp::cu::kernel::manual
{
    using bfp::cu::THREADS_PER_BLOCK;

    // ========================================================= GEMV =========================================================


    // template<int BlockSize>
    // __global__ void GEMVKernelManualWorking(std::size_t m, std::size_t n,
    //                                         const float* alpha,
    //                                         const f8* A_elements,
    //                                         const float* A_scales,
    //                                         const float* A_biases, int lda,
    //                                         const f8* x_elements,
    //                                         const float* x_scales,
    //                                         const float* x_biases,
    //                                         const float* beta,
    //                                         float* result)
    // {
    //     const std::size_t blocks_dim_m = m / BlockSize;
    //     const std::size_t blocks_dim_n = n / BlockSize;

    //     // Calculate Tensor Block Index. If Tensor bocks are not the same as GPU Blocks, this calucaltion is more complicated

    //     /* Tensor Blocks in Row Major */
    //     const std::size_t A_tblock_index = blockIdx.x * gridDim.y + blockIdx.y;

    //     /* Tensor Blocks in Col Major */
    //     // const unsigend A_tblock_index = blockIdx.y * gridDim.x + blockIdx.x;

    //     const std::size_t col_tblock = blockIdx.x; // The collum of tensor block in A the collum which is being worked at is is, also the index of the tensorblock in x

	// const std::size_t x_start = blockIdx.y * blockDim.y;
	// const std::size_t global_row = blockIdx.y * blockDim.y + threadIdx.y;

    //     const std::size_t A_tblock_base = A_tblock_index * BlockSize * BlockSize; // index of element[0][0] of TensorBlock inside all of A

    //     /* read tensor block scale and bias for A and x */
    //     const float scaleA = A_scales[A_tblock_index];
    //     const float biasA = A_biases[A_tblock_index];

    //     const float scalex = static_cast<float>(x_scales[col_tblock]);
    //     const float biasx = static_cast<float>(x_biases[col_tblock]);

    //     float sum = 0.f;
    //     // Assume collum major inside tensor blocks.
    //     for (std::size_t col = 0; col < BlockSize; ++col)
    //     {
    //         const float aVal = static_cast<float>(A_elements[A_tblock_base + col * BlockSize + threadIdx.y]) * scaleA + biasA;
    //         const float xVal = static_cast<float>(x_elements[x_start + col]) * scalex + biasx; 
    //         sum += aVal * xVal;
    //     }
    //     // Add atimicly over different blocks
    //     atomicAdd(&result[global_row], sum); 
    // }



    /**
     * @brief Manual naive matrix-vector multiplication y = Ax.
     *
     * Parallel layout:
     *  CUDA thread block contains exactly one 2d-Tensor block and a limited number of threads,
     *  which work off the complete Block.
     */
    template<int BlockSize, int ElementsPerThread = 32>  //TODO wichtig, this template stuff is sketchy!
    __global__ void GEMVKernelManualBalanced_case2(std::size_t m, std::size_t n,
                                                   const float* alpha,
                                                   const f8* A_elements,
                                                   const float* A_scales,
                                                   const float* A_biases, int lda,
                                                   const f8* x_elements,
                                                   const float* x_scales,
                                                   const float* x_biases,
                                                   const float* beta,
                                                   float* result)
    {

        //assume that ElementsPerThread is smaller than BlockSize (one thread does multiple tensor blocks)
        constexpr int tBlocks_per_thread = ElementsPerThread / BlockSize;

        const std::size_t blocks_dim_m = m / BlockSize;
        const std::size_t blocks_dim_n = n / BlockSize;

        // Calculate Tensor Block Index. If Tensor bocks are not the same as GPU Blocks, this calucaltion is more complicated

        for(int tblock = 0; tblock < tBlocks_per_thread; ++tblock) {

            /* Tensor Blocks in Row Major */
            const std::size_t A_tblock_index = blockIdx.x * tBlocks_per_thread * gridDim.y + tblock * gridDim.y + blockIdx.y;

            /* Tensor Blocks in Col Major */
            // const unsigend A_tblock_index = blockIdx.y * gridDim.x + blockIdx.x;

            const std::size_t col_tblock = blockIdx.x * tBlocks_per_thread + tblock; // The collum of tensor block in A the collum which is being worked at is is, also the index of the tensorblock in x

            const std::size_t A_tblock_base = A_tblock_index * BlockSize * BlockSize; // index of element[0][0] of TensorBlock inside all of A

            /* read tensor block scale and bias for A and x */
            const float scaleA = A_scales[A_tblock_index];
            const float biasA = A_biases[A_tblock_index];

            const float scalex = static_cast<float>(x_scales[col_tblock]);
            const float biasx = static_cast<float>(x_biases[col_tblock]);

            float sum = 0.f;

            const std::size_t vec_base = col_tblock * BlockSize;

            // Assume column major inside tensor blocks.
            for (std::size_t col = 0; col < BlockSize; ++col)
            {
                const float aVal = static_cast<float>(A_elements[A_tblock_base + col * BlockSize + threadIdx.y]) * scaleA + biasA;
                // x vector block starts at col_tblock * BlockSize
                const float xVal = static_cast<float>(x_elements[vec_base + col]) * scalex + biasx;
                sum += aVal * xVal;
            }
            // Add atimicly  into the correct output positions for this row-block
            const std::size_t res_base = blockIdx.y * gridDim.y;
            atomicAdd(&result[res_base + threadIdx.y], sum);

        }
    }


    /**
     * @brief Manual naive matrix-vector multiplication y = Ax.
     *
     * Parallel layout:
     *  CUDA thread block contains exactly one 2d-Tensor block and a limited number of threads,
     *  which work off the complete Block.
     */
    template<int BlockSize, int ElementsPerThread>
    __global__ void GEMVKernelManualBalanced_case1(std::size_t m, std::size_t n,
                                                   const float* alpha,
                                                   const f8* A_elements,
                                                   const float* A_scales,
                                                   const float* A_biases, int lda,
                                                   const f8* x_elements,
                                                   const float* x_scales,
                                                   const float* x_biases,
                                                   const float* beta,
                                                   float* result)
    {

        //assume that ElementsPerThread is smaller than BlockSize
        constexpr int cuBlocks_per_tBlock = BlockSize / ElementsPerThread;

        // Calculate Tensor Block Index. If Tensor bocks are not the same as GPU Blocks, this calucaltion is more complicated
        
        /* Tensor Blocks in Row Major */
        const std::size_t A_tblock_index = (blockIdx.x / cuBlocks_per_tBlock) * gridDim.y + blockIdx.y;

        /* Tensor Blocks in Col Major */
        // const std::size_t A_tblock_index = bc * gridDim.y + br;

        const std::size_t col_tblock = blockIdx.x / cuBlocks_per_tBlock; // The column of tensor block in A, also the index of the tensorblock in x

        // Assuming column major storage of A. Each block is stored contiguously, then next block.
        const std::size_t A_cuBlock_base = A_tblock_index * BlockSize * BlockSize; // index of element[0][0] of What this cuda block will process

        /* read tensor block scale and bias for A and x */
        const float scaleA = A_scales[A_tblock_index];
        const float biasA = A_biases[A_tblock_index];

        const float scalex = static_cast<float>(x_scales[col_tblock]);
        const float biasx = static_cast<float>(x_biases[col_tblock]);

        const std::size_t vec_base = col_tblock * BlockSize;

        float sum = 0.f;
        // Assume column major inside tensor blocks.
        for (std::size_t col = 0; col < ElementsPerThread; ++col)
        {
            const float aVal = static_cast<float>(A_elements[A_cuBlock_base + col * BlockSize + threadIdx.y]) * scaleA + biasA;
            const float xVal = static_cast<float>(x_elements[vec_base + col]) * scalex + biasx;
            sum += aVal * xVal;
        }
        const std::size_t res_base = blockIdx.y * gridDim.y;
        // Add atomically into the correct output positions for this row-block
        atomicAdd(&result[res_base + threadIdx.y], sum);
    }

    template<int BlockSize, int ElementsPerThread>
    void launchGEMVKernelManualBalanced(bfp::kernel::KernelMatOp trans,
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
        if constexpr (BlockSize >= 16)
        {

            //TODO: use y

            const std::size_t grid_dim_y = m / BlockSize;
            const std::size_t grid_dim_x = n / ElementsPerThread;

            // x dimension: blocks along n (columns)
            // y dimension: blocks along m (rows)

            // Split work like that: create a grid that exactly matches the tensor blocks in 
            // one dimension and divides the matrix into size / ElementsPerThread blocks in the other dimension.
            // Inside each cuda block work on all elements in one dimension at the same time

            // Elements per thread must be a multiple of BlockSize, so a thread works on 
            // one, a half, a quarter, ..., two, four, eight, ... TensorBlocks

            // Eg: for a 1024x1024 Matrix with 128x128 Tensor Blocks and ElementsPerThread = 64
            // create a grid of 8x16 gpu-blocks, and inside each block work with 128 threads

            //threads go along the rows of the matrix

            dim3 blockDim(1, BlockSize);
            dim3 gridDim(grid_dim_x, grid_dim_y);


            // cudaMallocAsync(&y_biases, m / BlockSize * sizeof(float), stream);
            // cudaMallocAsync(&y_scales, m / BlockSize * sizeof(float), stream);
            // cudaMallocAsync(&y_elements, m * sizeof(Float8_E4M3), stream);

            // cudaMemsetAsync(y_biases, 1, m / BlockSize * sizeof(float), stream);
            // cudaMemsetAsync(y_scales, 0, m / BlockSize * sizeof(float), stream);
            // cudaMemsetAsync(y_elements, 0, m * sizeof(Float8_E4M3), stream);

            

            float* result = nullptr;
            // allocate vector to hold result y (length = m, number of rows) on the given stream
            cudaMallocAsync(&result, m * sizeof(float), stream);
            // initialize to zero so atomicAdds accumulate from 0
            cudaMemsetAsync(result, 0, m * sizeof(float), stream);

            //Multiple threads per block
            if(ElementsPerThread <= BlockSize) {
                std::cout << "Launching GEMV kernel case 1" << std::endl;
                assert(BlockSize % ElementsPerThread == 0 && "BlockSize must be multiple of ElementsPerThread");
                GEMVKernelManualBalanced_case1<BlockSize, ElementsPerThread><<<gridDim, blockDim, 0, stream>>> (
                m, n,
                alpha,
                detail::toDevicePtr(A_elements), A_scales, A_biases, lda,
                detail::toDevicePtr(x_elements), x_scales, x_biases,
                beta, result);
            } else {
                std::cout << "Launching GEMV kernel case 2" << std::endl;
                assert(ElementsPerThread % BlockSize == 0 && "ElementsPerThread must be a multiple of BlockSize");
                GEMVKernelManualBalanced_case2<BlockSize, ElementsPerThread><<<gridDim, blockDim, 0, stream>>> (
                m, n,
                alpha,
                detail::toDevicePtr(A_elements), A_scales, A_biases, lda,
                detail::toDevicePtr(x_elements), x_scales, x_biases,
                beta, result);
            }
            std::cout << "GEMV kernel done" << std::endl;

            BFP_CUDA_CHECK(cudaGetLastError());

            // debug: copy result asynchronously and synchronize on the provided stream
            float* h_result = (float*)malloc(m * sizeof(float));
            cudaMemcpyAsync(h_result, result, m * sizeof(float), cudaMemcpyDeviceToHost, stream);
            BFP_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::cout << "fp32 gemv result[0] is " << h_result[0] << std::endl;

            bfp::cu::quantization::launchEncodeKernel<BlockSize>(m, result,
                                                                y_scales,
                                                                y_biases,
                                                                detail::toDevicePtr(y_elements),
                                                                stream);

            // free the temporary result buffer on the provided stream and check for errors
            cudaFreeAsync(result, stream);

            BFP_CUDA_CHECK(cudaGetLastError());
            // TODO: also use alpha and beta
            // TODO: requantisation of result

        } else {
            std::cerr << "BlockSize too small for GEMV kernel!" << std::endl;
        }
    }

    // template GEMV
    template void launchGEMVKernelManualBalanced<2>(bfp::kernel::KernelMatOp,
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
    template void launchGEMVKernelManualBalanced<4>(bfp::kernel::KernelMatOp,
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
    template void launchGEMVKernelManualBalanced<8>(bfp::kernel::KernelMatOp,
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
    template void launchGEMVKernelManualBalanced<16>(bfp::kernel::KernelMatOp,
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
    template void launchGEMVKernelManualBalanced<32>(bfp::kernel::KernelMatOp,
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
    template void launchGEMVKernelManualBalanced<64>(bfp::kernel::KernelMatOp,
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
    template void launchGEMVKernelManualBalanced<128>(bfp::kernel::KernelMatOp,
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
    template void launchGEMVKernelManualBalanced<256>(bfp::kernel::KernelMatOp,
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
