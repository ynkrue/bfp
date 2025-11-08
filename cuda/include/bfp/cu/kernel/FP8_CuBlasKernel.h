#pragma once

#include "bfp/kernel/KernelBase.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cassert> // For assert()
#include <algorithm>

#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/Memory.h"
#include "bfp/utils.h"

/* ==========================================================================
 * Warning !!!
 * ==========================================================================
 * All functions in here are very inefficient
 * Encode is also not correctly implemented...
 */

namespace bfp::cu::kernel
{
    using bfp::kernel::KernelMatOp;

    namespace detail
    {
        /**
         * @brief Launches the device kernel that de-quantizes Float8 blocks into a float buffer.
         * The block size is provided dynamically so the same kernel body works for any template instantiation.
         */
        void launchDecodeKernel(int blockSize,
                                int gridSize,
                                int blockSizeThreads,
                                int n,
                                const Float8_E4M3* elements,
                                const float* scales,
                                const float* biases,
                                float* out,
                                cudaStream_t stream);

        /**
         * @brief Launches the device kernel that quantizes float data back into Float8 blocks.
         */
        void launchEncodeKernel(int blockSize,
                                int gridSize,
                                int blockSizeThreads,
                                int n,
                                const float* in,
                                const float* scales,
                                const float* biases,
                                Float8_E4M3* elements,
                                cudaStream_t stream);
    }

    template<int BlockSize>
    class CuBlasKernelFloat8 : public bfp::kernel::KernelBaseBlock<BlockSize, Float8_E4M3, float, float>
    {
    public:
        virtual ~CuBlasKernelFloat8() {}

        void setContext(cublasHandle_t handle, cudaStream_t stream) {
            handle_ = handle;
            stream_ = stream;
        }
    private:
        static constexpr int THREADS_PER_BLOCK = 256;
        static constexpr int MAX_BLOCKS = 65535;

        /**
         * @brief Decode a block-quantized vector to plain float values on the device.
         */
        void decode(int n,
                    const Float8_E4M3* elements,
                    const float* scales,
                    const float* biases,
                    float* out) const
        {
            if (n == 0) return;
            const int blocks = std::min((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, MAX_BLOCKS);
            detail::launchDecodeKernel(BlockSize,
                                       blocks,
                                       THREADS_PER_BLOCK,
                                       n,
                                       elements,
                                       scales,
                                       biases,
                                       out,
                                       stream_);
        }

        /**
         * @brief Encode / re-quantize float values to Float8 blocks on the device.
         */
        void encode(int n,
                    const float* in,
                    const float* scales,
                    const float* biases,
                    Float8_E4M3* elements) const
        {
            if (n == 0) return;
            const int blocks = std::min((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, MAX_BLOCKS);
            detail::launchEncodeKernel(BlockSize,
                                       blocks,
                                       THREADS_PER_BLOCK,
                                       n,
                                       in,
                                       scales,
                                       biases,
                                       elements,
                                       stream_);
        }

        cublasHandle_t handle_{nullptr};
        cudaStream_t stream_{};
    
    public:
        // ----------------------
        // Level 1: Vector ops
        // ----------------------
        virtual void scale(int n,
                           const float*  alpha,
                           Float8_E4M3*  x_elements,
                           float*  x_scales,
                           float*  x_biases,
                           int incx) override
        {
            // float tmp[n]; // stack array
            // decode(n, x_elements, x_scales, x_biases, tmp);
            // cblas_sscal(n, *alpha, tmp, incx);
            // encode(n, tmp, x_scales, x_biases, x_elements);
        }

        virtual void axpy(int n,
                          const float*  alpha,
                          const Float8_E4M3*  x_elements,
                          const float*  x_scales,
                          const float*  x_biases, int incx,
                          Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            // float tmp_x[n], tmp_y[n];
            // decode(n, x_elements, x_scales, x_biases, tmp_x);
            // decode(n, y_elements, y_scales, y_biases, tmp_y);

            // cblas_saxpy(n, *alpha, tmp_x, incx, tmp_y, incy);

            // encode(n, tmp_y, y_scales, y_biases, y_elements);
        }

        virtual void copy(int n,
                          const Float8_E4M3*  x_elements,
                          const float*  x_scales,
                          const float*  x_biases, int incx,
                          Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            // TODO: Not implmeneted yet
            // cblas_scopy(n, x_elements, incx, y_elements, incy);
            // cblas_scopy(n, x_scales, incx, y_scales, incy);
            // cblas_scopy(n, x_biases, incx, y_biases, incy);
        }

        virtual void swap(int n,
                          Float8_E4M3*  x_elements,
                          float*  x_scales,
                          float*  x_biases, int incx,
                          Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            // float tmp_x[n], tmp_y[n];
            // decode(n, x_elements, x_scales, x_biases, tmp_x);
            // decode(n, y_elements, y_scales, y_biases, tmp_y);

            // cblas_sswap(n, tmp_x, incx, tmp_y, incy);

            // encode(n, tmp_x, x_scales, x_biases, x_elements);
            // encode(n, tmp_y, y_scales, y_biases, y_elements);
        }

        virtual void dot(int n,
                         const Float8_E4M3*  x_elements,
                         const float*  x_scales,
                         const float*  x_biases, int incx,
                         const Float8_E4M3*  y_elements,
                         const float*  y_scales,
                         const float*  y_biases, int incy,
                         float*  result) override
        {
            assert(handle_ && "cuBLAS handle must be set before calling dot()");
            
            float* tmp_x;
            BFP_CUDA_CHECK(cudaMalloc(&tmp_x, n * sizeof(float)));
            float* tmp_y;
            BFP_CUDA_CHECK(cudaMalloc(&tmp_y, n * sizeof(float)));

            decode(n, x_elements, x_scales, x_biases, tmp_x);
            decode(n, y_elements, y_scales, y_biases, tmp_y);

            BFP_CUBLAS_CHECK(cublasSdot(handle_, n, tmp_x, incx, tmp_y, incy, result));

            cudaFree(tmp_x);
            cudaFree(tmp_y);
        }

        // ----------------------
        // GEMM
        // ----------------------
        virtual void gemm(KernelMatOp transa, KernelMatOp transb,
                          int m, int n, int k,
                          const float*  alpha,
                          const Float8_E4M3*  A_elements,
                          const float*  A_scales,
                          const float*  A_biases, int lda,
                          const Float8_E4M3*  B_elements,
                          const float*  B_scales,
                          const float*  B_biases, int ldb,
                          const float*  beta,
                          Float8_E4M3*  C_elements,
                          float*  C_scales,
                          float*  C_biases, int ldc) override
        {
            // float tmp_A[m * k], tmp_B[k * n], tmp_C[m * n];
            // decode(m * k, A_elements, A_scales, A_biases, tmp_A);
            // decode(k * n, B_elements, B_scales, B_biases, tmp_B);
            // decode(m * n, C_elements, C_scales, C_biases, tmp_C);

            // cblas_sgemm(kCBlasOrder,
            //             toCblasTranspose(transa),
            //             toCblasTranspose(transb),
            //             m, n, k,
            //             *alpha,
            //             tmp_A, lda,
            //             tmp_B, ldb,
            //             *beta,
            //             tmp_C, ldc);

            // encode(m * n, tmp_C, C_scales, C_biases, C_elements);
        }

        // ----------------------
        // GEMV
        // ----------------------
        virtual void gemv(KernelMatOp trans,
                          int m, int n,
                          const float*  alpha,
                          const Float8_E4M3*  A_elements,
                          const float*  A_scales,
                          const float*  A_biases, int lda,
                          const Float8_E4M3*  x_elements,
                          const float*  x_scales,
                          const float*  x_biases, int incx,
                          const float*  beta,
                          Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            // float tmp_A[m * n], tmp_x[n], tmp_y[m];
            // decode(m * n, A_elements, A_scales, A_biases, tmp_A);
            // decode(n, x_elements, x_scales, x_biases, tmp_x);
            // decode(m, y_elements, y_scales, y_biases, tmp_y);

            // cblas_sgemv(kCBlasOrder,
            //             toCblasTranspose(trans),
            //             m, n,
            //             *alpha,
            //             tmp_A, lda,
            //             tmp_x, incx,
            //             *beta,
            //             tmp_y, incy);

            // encode(m, tmp_y, y_scales, y_biases, y_elements);
        }

    };
}
