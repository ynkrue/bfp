#include "bfp/cu/kernel/FP8_CudaManualKernel_Vectorized.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/cu/quantization/FP8_QuantizationKernels.h"
#include "bfp/utils.h"

namespace bfp::cu::kernel::vec
{
    // ========================================================= GEMV =========================================================

    /**
     * @brief Manual naive matrix-vector multiplication y = Ax.
     *
     * Parallel layout:
     *  CUDA thread block contains exactly one 2d-Tensor block and a limited number of threads,
     *  which work off the complete Block.
     */

    // small helpers
    __device__ inline float4 float4_fma_with_constants(const float4& a, const float s, const float b)
    {
        return make_float4(
            fmaf(a.x, s, b),
            fmaf(a.y, s, b),
            fmaf(a.z, s, b),
            fmaf(a.w, s, b));
    }

    __device__ inline void float4_fma_accumulate(const float4& a, const float s, float4& sum)
    {
        sum.x = fmaf(a.x, s, sum.x);
        sum.y = fmaf(a.y, s, sum.y);
        sum.z = fmaf(a.z, s, sum.z);
        sum.w = fmaf(a.w, s, sum.w);
    }

    /**
     * @brief Manual naive matrix-vector multiplication y = Ax.
     *
     * Parallel layout:
     *  CUDA thread block contains exactly one 2d-Tensor block and a limited number of threads,
     *  which work off the complete Block.
     */
    template<int BlockSize, int ElementsPerThread>
    __global__ void GEMVKernelManualVectorized_case1(std::size_t m, std::size_t n,
                                                     const float* alpha,
                                                     const __nv_fp8x4_e4m3* A_elements,
                                                     const float* A_scales,
                                                     const float* A_biases, int lda,
                                                     const __nv_fp8x4_e4m3* x_elements,
                                                     const float* x_scales,
                                                     const float* x_biases,
                                                     const float* beta,
                                                     float* result)
    {

        // assume that ElementsPerThread is smaller than BlockSize
        constexpr int cuBlocks_per_tBlock = BlockSize / ElementsPerThread;

        // Calculate Tensor Block Index. If Tensor bocks are not the same as GPU Blocks, this calucaltion is more complicated

        /* Tensor Blocks in Row Major */
        const std::size_t A_tblock_index = (blockIdx.x / cuBlocks_per_tBlock) * gridDim.y + blockIdx.y;

        /* Tensor Blocks in Col Major */
        // const std::size_t A_tblock_index = bc * gridDim.y + br;

        const std::size_t col_tblock = blockIdx.x / cuBlocks_per_tBlock; // The column of tensor block in A, also the index of the tensorblock in x

        // Assuming column major storage of A. Each block is stored contiguously, then next block. Divided by 4 as having packed data
        const std::size_t A_cuBlock_base = A_tblock_index * (BlockSize / 4) * BlockSize; // index of element[0][0] of What this cuda block will process

        /* read tensor block scale and bias for A and x */
        const float scaleA = A_scales[A_tblock_index];
        const float biasA = A_biases[A_tblock_index];

        const float scalex = static_cast<float>(x_scales[col_tblock]);
        const float biasx = static_cast<float>(x_biases[col_tblock]);

        const std::size_t vec_base = col_tblock * (BlockSize / 4);

        float4 sum = float4(0.f, 0.f, 0.f, 0.f);
        // Assume column major inside tensor blocks.
        for (std::size_t col = 0; col < ElementsPerThread; col += 4)
        {
            const float4 col0A = static_cast<float4>(A_elements[A_cuBlock_base + (col + 0) * BlockSize + threadIdx.y]);
            const float4 col1A = static_cast<float4>(A_elements[A_cuBlock_base + (col + 1) * BlockSize + threadIdx.y]);
            const float4 col2A = static_cast<float4>(A_elements[A_cuBlock_base + (col + 2) * BlockSize + threadIdx.y]);
            const float4 col3A = static_cast<float4>(A_elements[A_cuBlock_base + (col + 3) * BlockSize + threadIdx.y]);

            // scale and bias the values of A
            const float4 val_col0A = float4_fma_with_constants(col0A, scaleA, biasA);
            const float4 val_col1A = float4_fma_with_constants(col1A, scaleA, biasA);
            const float4 val_col2A = float4_fma_with_constants(col2A, scaleA, biasA);
            const float4 val_col3A = float4_fma_with_constants(col3A, scaleA, biasA);

            const float4 x_raw = static_cast<float4>(x_elements[vec_base + (col / 4)]);
            const float4 x_val = float4_fma_with_constants(x_raw, scalex, biasx);

            // Accumulate sum over 4 cols
            float4_fma_accumulate(val_col0A, x_val.x, sum);
            float4_fma_accumulate(val_col1A, x_val.y, sum);
            float4_fma_accumulate(val_col2A, x_val.z, sum);
            float4_fma_accumulate(val_col3A, x_val.w, sum);
        }
        const std::size_t res_base = (blockIdx.y * blockDim.y + threadIdx.y) * 4;
        // Add atomically into the correct output positions for this row-block
        atomicAdd(&result[res_base + 0], sum.x);
        atomicAdd(&result[res_base + 1], sum.y);
        atomicAdd(&result[res_base + 2], sum.z);
        atomicAdd(&result[res_base + 3], sum.w);
    }

    template<int BlockSize, int ElementsPerThread>
    void launchGEMVKernelVectorized(bfp::kernel::KernelMatOp trans,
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
                                    float* y_biases, int incy)
    {

        // Just ignore too small blocksizes
        if constexpr (BlockSize >= 32)
        {

            // TODO: use y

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

            // threads go along the rows of the matrix

            dim3 blockDim(1, BlockSize / 4);
            dim3 gridDim(grid_dim_x, grid_dim_y);
            // NOTE: stream-aware allocation kept as comment so future work can switch back without retyping everything.
            // cudaMallocAsync(&y_biases, m / BlockSize * sizeof(float), stream);
            // cudaMallocAsync(&y_scales, m / BlockSize * sizeof(float), stream);
            // cudaMallocAsync(&y_elements, m * sizeof(Float8_E4M3), stream);
            //
            // cudaMemsetAsync(y_biases, 1, m / BlockSize * sizeof(float), stream);
            // cudaMemsetAsync(y_scales, 0, m / BlockSize * sizeof(float), stream);
            // cudaMemsetAsync(y_elements, 0, m * sizeof(Float8_E4M3), stream);
            float* result = nullptr;
            // allocate vector to hold result y (length = m, number of rows)
            BFP_CUDA_CHECK(cudaMalloc(&result, m * sizeof(float)));
            // initialize to zero so atomicAdds accumulate from 0
            BFP_CUDA_CHECK(cudaMemset(result, 0, m * sizeof(float)));

            // Multiple threads per block
            if constexpr (ElementsPerThread <= BlockSize)
            {
                const __nv_fp8x4_e4m3* packed_x = detail::toPackedDevicePtr(x_elements);
                const __nv_fp8x4_e4m3* packed_A = detail::toPackedDevicePtr(A_elements);

                static_assert(BlockSize % ElementsPerThread == 0, "BlockSize must be multiple of ElementsPerThread");
                GEMVKernelManualVectorized_case1<BlockSize, ElementsPerThread><<<gridDim, blockDim>>>(
                    m, n,
                    alpha,
                    packed_A, A_scales, A_biases, lda,
                    packed_x, x_scales, x_biases,
                    beta, result);
            }

            BFP_CUDA_CHECK(cudaGetLastError());

#if 0
            // Debug helper so we can quickly inspect the intermediate result without re-writing host-side dumps.
            float* h_result = static_cast<float*>(malloc(m * sizeof(float)));
            cudaMemcpy(h_result, result, m * sizeof(float), cudaMemcpyDeviceToHost);
            free(h_result);
#endif

            bfp::cu::quantization::launchEncodeKernel<BlockSize>(m, result,
                                                                 y_scales,
                                                                 y_biases,
                                                                 detail::toDevicePtr(y_elements));

            BFP_CUDA_CHECK(cudaFree(result));

            BFP_CUDA_CHECK(cudaGetLastError());
            // TODO: also use alpha and beta
            // TODO: requantisation of result
        }
        else
        {
            assert(false && "BlockSize too small for GEMV kernel!");
        }
    }

#define INSTANTIATE_VECTORIZE(BLOCK_SIZE, EPT) \
    template void launchGEMVKernelVectorized<BLOCK_SIZE, EPT>(bfp::kernel::KernelMatOp, std::size_t, std::size_t, const float*, const Float8_E4M3*, const float*, const float*, int, const Float8_E4M3*, const float*, const float*, int, const float*, Float8_E4M3*, float*, float*, int);

    INSTANTIATE_VECTORIZE(2, 16)
    INSTANTIATE_VECTORIZE(4, 16)
    INSTANTIATE_VECTORIZE(8, 16)
    INSTANTIATE_VECTORIZE(16, 16)
    INSTANTIATE_VECTORIZE(32, 16)
    INSTANTIATE_VECTORIZE(64, 16)
    INSTANTIATE_VECTORIZE(128, 16)
    INSTANTIATE_VECTORIZE(256, 16)

#undef INSTANTIATE_BALANCE
}
