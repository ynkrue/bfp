#include "bfp/cu/kernel/FP8_CudaManualKernel.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/utils.h"

namespace bfp::cu::kernel::manual
{
    using bfp::cu::THREADS_PER_BLOCK;

    /**
     * @brief Manual naive block vector dot product.
     *
     * Reduction optimization as in the recitation session.
     * Parallel layout:
     *  Uses a single thread for each dot element. GPU Blocks of BLOCK-Size are created,
     *  but without taking tensor block size into account.
     */

    template<int BlockSize>
    __global__ void dotKernel0(std::size_t n,
                               const f8* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               const f8* __restrict__ y_elements,
                               const float* __restrict__ y_scales,
                               const float* __restrict__ y_biases,
                               float* __restrict__ result)
    {
        extern __shared__ float cta_sum[];

        std::size_t tid = threadIdx.x;
        std::size_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;

        if (global_tid >= n)
        {
            cta_sum[tid] = 0;
        }
        else
        {
            std::size_t tb_id = global_tid / BlockSize;
            float x = static_cast<float>(x_elements[global_tid]);
            float y = static_cast<float>(y_elements[global_tid]);
            cta_sum[tid] = (x_scales[tb_id] * x + x_biases[tb_id]) * (y_scales[tb_id] * y + y_biases[tb_id]);

        }
        __syncthreads();

        // Do reduction in shared memory
        // The stride double each iteration (1,2,4,8,...)
        for (std::size_t s = 1; s < blockDim.x; s *= 2)
        {
            // Check if this thread should be active in this iteration
            if (tid % (2*s) == 0) {
                cta_sum[tid] += cta_sum[tid + s];
            }
            __syncthreads();
        }

        // if (tid == 0) result[blockIdx.x] = cta_sum[0];
        if (tid == 0) atomicAdd(result, cta_sum[0]);
    }

    // reduce warp divergence
    template<int BlockSize>
    __global__ void dotKernel1(std::size_t n,
                               const f8* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               const f8* __restrict__ y_elements,
                               const float* __restrict__ y_scales,
                               const float* __restrict__ y_biases,
                               float* __restrict__ result)
    {
        extern __shared__ float cta_sum[];

        std::size_t tid = threadIdx.x;
        std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;

        if (i >= n) {
            cta_sum[tid] = 0;
        } else {
            std::size_t tb_id = i / BlockSize;
            float x = static_cast<float>(x_elements[i]);
            float y = static_cast<float>(y_elements[i]);
            cta_sum[tid] = (x_scales[tb_id] * x + x_biases[tb_id]) * (y_scales[tb_id] * y + y_biases[tb_id]);
        }
        __syncthreads();

        // Do reduction in shared memory
        // The stride double each iteration (1,2,4,8,...)
        for (std::size_t s=1; s < blockDim.x; s *= 2) {
            std::size_t index = 2 * s * tid;
            if (index < blockDim.x) {
                cta_sum[index] += cta_sum[index + s];
            }
            __syncthreads();
        }

        // if (tid == 0) result[blockIdx.x] = cta_sum[0];
        if (tid == 0) atomicAdd(result, cta_sum[0]);
    }

    // reduce bank conflicts
    template<int BlockSize>
    __global__ void dotKernel2(std::size_t n,
                               const f8* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               const f8* __restrict__ y_elements,
                               const float* __restrict__ y_scales,
                               const float* __restrict__ y_biases,
                               float* __restrict__ result)
    {
        extern __shared__ float cta_sum[];

        std::size_t tid = threadIdx.x;
        std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;

        if (i >= n) {
            cta_sum[tid] = 0;
        } else {
            std::size_t tb_id = i / BlockSize;
            float x = static_cast<float>(x_elements[i]);
            float y = static_cast<float>(y_elements[i]);
            cta_sum[tid] = (x_scales[tb_id] * x + x_biases[tb_id]) * (y_scales[tb_id] * y + y_biases[tb_id]);
        }
        __syncthreads();

        // Do reduction in shared memory
        // The stride double each iteration (1,2,4,8,...)
        for (std::size_t s=blockDim.x/2; s > 0; s >>= 1) {
            if (tid < s) {
                cta_sum[tid] += cta_sum[tid + s];
            }
            __syncthreads();
        }

        // if (tid == 0) result[blockIdx.x] = cta_sum[0];
        if (tid == 0) atomicAdd(result, cta_sum[0]);
    }

    template<int BlockSize>
    void launchDotKernelManual(std::size_t n,
                               const Float8_E4M3* x_elements,
                               const float* x_scales,
                               const float* x_biases,
                               const Float8_E4M3* y_elements,
                               const float* y_scales,
                               const float* y_biases,
                               float* result,
                               cudaStream_t stream)
    {
        if (n == 0)
            return;

        // define gpu layout
        const std::size_t num_ctas = (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK; // number of cuda thread blocks
        const std::size_t shared_bytes = THREADS_PER_BLOCK * sizeof(float);


        // per cuda thread block recuction
        // float* result;
        // BFP_CUDA_CHECK(cudaMalloc(&result, num_ctas * sizeof(float)));

        dotKernel2<BlockSize><<<num_ctas, THREADS_PER_BLOCK, shared_bytes, stream>>>(
            n,
            detail::toDevicePtr(x_elements), x_scales, x_biases,
            detail::toDevicePtr(y_elements), y_scales, y_biases,
            result);
        // reduce<<<>>>();
        BFP_CUDA_CHECK(cudaGetLastError());
    }

    // ========================================================= GEMV =========================================================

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
                                     float* result)
    {
        const std::size_t blocks_dim_m = m / BlockSize;
        const std::size_t blocks_dim_n = n / BlockSize;

        // Calculate Tensor Block Index. If Tensor bocks are not the same as GPU Blocks, this calucaltion is more complicated

        /* Tensor Blocks in Row Major */
        const std::size_t A_tblock_index = blockIdx.x * gridDim.y + blockIdx.y;

        /* Tensor Blocks in Col Major */
        // const unsigend A_tblock_index = blockIdx.y * gridDim.x + blockIdx.x;

        const std::size_t col_tblock = blockIdx.x; // The collum of tensor block in A the collum which is being worked at is is, also the index of the tensorblock in x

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
            const float xVal = static_cast<float>(x_elements[threadIdx.y]) * scalex + biasx;    //TODO ich glaube da hets en fehler
            sum += aVal * xVal;
        }
        // Add atimicly over different blocks
        atomicAdd(&result[threadIdx.y], sum);   //todo ich glaube da hets en fehler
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

            float* result;
            cudaMalloc(&result, n * sizeof(float)); // allocate vector to hold result y

	    cudaMemset(result, 0, n * sizeof(float));

            // TODO: initalise result to y, if alpha is not 0

            GEMVKernelManual<BlockSize><<<gridDim, blockDim>>>(
                m, n,
                alpha,
                detail::toDevicePtr(A_elements), A_scales, A_biases, lda,
                detail::toDevicePtr(x_elements), x_scales, x_biases,
                beta, result);

            // TODO: also use alpha and beta
            // TODO: requantisation of result
	    bfp::cu::quantization::launchEncodeKernel<BlockSize>(n,
                            result,
                            x_scales,
                            x_biases,
                            x_elements,
                            stream);
	    cudaFree(result);

            bfp::cu::quantization::launchEncodeKernel<BlockSize>(m, result,
                                                                y_scales,
                                                                y_biases,
                                                                reinterpret_cast<__nv_fp8_e4m3*>(y_elements),
                                                                stream);

            BFP_CUDA_CHECK(cudaGetLastError());
        }
    }

    // Instatiate some sizes to be used from gcc
    // template DOT
    template void launchDotKernelManual<2>(std::size_t,
                                           const Float8_E4M3*,
                                           const float*,
                                           const float*,
                                           const Float8_E4M3*,
                                           const float*,
                                           const float*,
                                           float*,
                                           cudaStream_t);
    template void launchDotKernelManual<4>(std::size_t,
                                           const Float8_E4M3*,
                                           const float*,
                                           const float*,
                                           const Float8_E4M3*,
                                           const float*,
                                           const float*,
                                           float*,
                                           cudaStream_t);
    template void launchDotKernelManual<8>(std::size_t,
                                           const Float8_E4M3*,
                                           const float*,
                                           const float*,
                                           const Float8_E4M3*,
                                           const float*,
                                           const float*,
                                           float*,
                                           cudaStream_t);
    template void launchDotKernelManual<16>(std::size_t,
                                            const Float8_E4M3*,
                                            const float*,
                                            const float*,
                                            const Float8_E4M3*,
                                            const float*,
                                            const float*,
                                            float*,
                                            cudaStream_t);
    template void launchDotKernelManual<32>(std::size_t,
                                            const Float8_E4M3*,
                                            const float*,
                                            const float*,
                                            const Float8_E4M3*,
                                            const float*,
                                            const float*,
                                            float*,
                                            cudaStream_t);
    template void launchDotKernelManual<64>(std::size_t,
                                            const Float8_E4M3*,
                                            const float*,
                                            const float*,
                                            const Float8_E4M3*,
                                            const float*,
                                            const float*,
                                            float*,
                                            cudaStream_t);
    template void launchDotKernelManual<128>(std::size_t,
                                             const Float8_E4M3*,
                                             const float*,
                                             const float*,
                                             const Float8_E4M3*,
                                             const float*,
                                             const float*,
                                             float*,
                                             cudaStream_t);
    template void launchDotKernelManual<256>(std::size_t,
                                             const Float8_E4M3*,
                                             const float*,
                                             const float*,
                                             const Float8_E4M3*,
                                             const float*,
                                             const float*,
                                             float*,
                                             cudaStream_t);
    
    // template GEMV
    template void launchGEMVKernelManual<2>(bfp::kernel::KernelMatOp,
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
    template void launchGEMVKernelManual<4>(bfp::kernel::KernelMatOp,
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
    template void launchGEMVKernelManual<8>(bfp::kernel::KernelMatOp,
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
    template void launchGEMVKernelManual<16>(bfp::kernel::KernelMatOp,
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
    template void launchGEMVKernelManual<32>(bfp::kernel::KernelMatOp,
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
    template void launchGEMVKernelManual<64>(bfp::kernel::KernelMatOp,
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
    template void launchGEMVKernelManual<128>(bfp::kernel::KernelMatOp,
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
    template void launchGEMVKernelManual<256>(bfp::kernel::KernelMatOp,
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
