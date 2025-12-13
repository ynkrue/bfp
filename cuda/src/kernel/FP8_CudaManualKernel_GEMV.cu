#include "bfp/cu/kernel/FP8_CudaManualKernel.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/cu/quantization/FP8_QuantizationKernels.h"
#include "bfp/utils.h"

// Baseline manual GEMV:
// - One tensor block per CTA; threads walk rows within the block.
// - Accumulation is FP32 with atomic adds into the output vector.
// - No alpha/beta handling yet; requantisation is a simple encode step.
// - Tail handling relies on BlockSize divisibility (guarded by BlockSize >= 32).

namespace bfp::cu::kernel::manual
{
    // ========================================================= GEMV =========================================================

    /**
     * @brief Manual matrix-vector multiplication y = Ax (baseline mapping).
     *
     * Parallel layout:
     *  A CUDA thread block handles a single tensor block (BlockSize x BlockSize).
     *  Threads march the block’s rows; accumulation uses atomic adds into the
     *  output vector. This is the naïve baseline before balanced/vectorized
     *  variants.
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
                                     float* result)
    {
        const std::size_t blocks_dim_m = m / BlockSize;

        // Tensor blocks in row-major order
        const std::size_t A_tblock_index = blockIdx.x * gridDim.y + blockIdx.y;
        const std::size_t col_tblock = blockIdx.x; // column of tensor block (matches x block)

        const std::size_t x_start = blockIdx.y * blockDim.y;
        const std::size_t global_row = blockIdx.y * blockDim.y + threadIdx.y;

        const std::size_t A_tblock_base = A_tblock_index * BlockSize * BlockSize;

        // read tensor block scale and bias for A and x
        const float scaleA = A_scales[A_tblock_index];
        const float biasA = A_biases[A_tblock_index];

        const float scalex = static_cast<float>(x_scales[col_tblock]);
        const float biasx = static_cast<float>(x_biases[col_tblock]);

        float sum = 0.f;
        // Column-major inside tensor blocks.
        for (std::size_t col = 0; col < BlockSize; ++col)
        {
            const float aVal = static_cast<float>(A_elements[A_tblock_base + col * BlockSize + threadIdx.y]) * scaleA + biasA;
            const float xVal = static_cast<float>(x_elements[x_start + col]) * scalex + biasx;
            sum += aVal * xVal;
        }
        // Accumulate across blocks affecting the same output row
        atomicAdd(&result[global_row], sum);
    }

    template<int BlockSize>
    void launchGEMVKernelManual(bfp::kernel::KernelMatOp trans,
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
        (void)trans;
        (void)incx;
        (void)incy;
        (void)alpha;
        (void)beta;

        if constexpr (BlockSize >= 32)
        {
            const std::size_t blocks_dim_m = m / BlockSize;
            const std::size_t blocks_dim_n = n / BlockSize;

            dim3 blockDim(1, BlockSize);
            dim3 gridDim(blocks_dim_n, blocks_dim_m);

            float* result = nullptr;
            BFP_CUDA_CHECK(cudaMalloc(&result, m * sizeof(float)));
            BFP_CUDA_CHECK(cudaMemset(result, 0, m * sizeof(float)));

            GEMVKernelManual<BlockSize><<<gridDim, blockDim>>>(
                m, n,
                alpha,
                detail::toDevicePtr(A_elements), A_scales, A_biases, lda,
                detail::toDevicePtr(x_elements), x_scales, x_biases,
                beta, result);

            // TODO: Also apply alpha/beta semantics and optional requantisation of result.
            bfp::cu::quantization::launchEncodeKernel<BlockSize>(
                m, result,
                y_scales,
                y_biases,
                detail::toDevicePtr(y_elements));

            BFP_CUDA_CHECK(cudaFree(result));
            BFP_CUDA_CHECK(cudaGetLastError());
        }
    }

    // ====================================================== TEMPLATE ======================================================
#define INSTANTIATE_MANUAL_GEMV(BLOCK_SIZE)                                                                                                             \
    template void launchGEMVKernelManual<BLOCK_SIZE>(bfp::kernel::KernelMatOp, std::size_t, std::size_t, const float*, const Float8_E4M3*, const float*, const float*, int, const Float8_E4M3*, const float*, const float*, int, const float*, Float8_E4M3*, float*, float*, int);

    INSTANTIATE_MANUAL_GEMV(2)
    INSTANTIATE_MANUAL_GEMV(4)
    INSTANTIATE_MANUAL_GEMV(8)
    INSTANTIATE_MANUAL_GEMV(16)
    INSTANTIATE_MANUAL_GEMV(32)
    INSTANTIATE_MANUAL_GEMV(64)
    INSTANTIATE_MANUAL_GEMV(128)
    INSTANTIATE_MANUAL_GEMV(256)

#undef INSTANTIATE_MANUAL_GEMV
} // namespace bfp::cu::kernel::manual
