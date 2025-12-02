#pragma once

#include "bfp/kernel/KernelBase.h"
#include "bfp/scalar/Float8_E4M3.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cassert> // For assert()
#include <algorithm>

#include "bfp/Memory.h"
#include "bfp/utils.h"
#include "bfp/cu/cuda_utils.cuh"

/* ==========================================================================
 * Warning !!!
 * ==========================================================================
 * All functions in here are very inefficient
 * Encode is also not correctly implemented...
 */

namespace bfp::cu::kernel
{
    using f8 = __nv_fp8_e4m3;
    using f16 = __half;
    using f32 = float;
    using bfp::kernel::KernelMatOp;

    inline cublasOperation_t toCublasTranspose(KernelMatOp op)
    {
        switch (op)
        {
        case KernelMatOp::N:
            return CUBLAS_OP_N;
        case KernelMatOp::T:
            return CUBLAS_OP_T;
        case KernelMatOp::C:
            return CUBLAS_OP_C;
        case KernelMatOp::CONJG:
        default:
            assert(false && "Unsupported KernelMatOp::CONJG or invalid value.");
            return CUBLAS_OP_N;
        }
    }

    inline constexpr int THREADS_PER_BLOCK = 256;
    inline constexpr int MAX_BLOCKS = 65535;

    /**
        * @brief Launches the device kernel that de-quantizes Float8 blocks into a float buffer.
        * Handles launch configuration internally for reuse by every caller.
        */
    void launchDecodeKernel(int blockSize,
                            std::size_t n,
                            const f8* elements,
                            const float* scales,
                            const float* biases,
                            float* out,
                            cudaStream_t stream);

    /**
        * @brief Launches the device kernel that quantizes float data back into Float8 blocks.
        * 
        * This function uses the MaxAbs quantization kernel which computes scale factors
        * from the input data and quantizes elements accordingly.
        */
    void launchEncodeKernel(int blockSize,
                            std::size_t n,
                            const float* in,
                            const float* scales,
                            const float* biases,
                            f8* elements,
                            cudaStream_t stream);


    template<int BlockSize>
    class CuBlasKernelFloat8 : public bfp::kernel::KernelBaseBlock<BlockSize, bfp::Float8_E4M3, float, float>
    {
    public:
        virtual ~CuBlasKernelFloat8() {}

        void setContext(cublasHandle_t handle, cudaStream_t stream) {
            handle_ = handle;
            stream_ = stream;
        }
        
    private:
        cublasHandle_t handle_{nullptr};
        cudaStream_t stream_{};
    
    public:
        // ----------------------
        // Level 1: Vector ops
        // ----------------------
        virtual void scale(std::size_t n,
                           const float*  alpha,
                           bfp::Float8_E4M3*  x_elements,
                           float*  x_scales,
                           float*  x_biases,
                           int incx) override
        {
            if (n == 0) return;
            assert(handle_ && "cuBLAS handle must be set before calling scale()");

            float* tmp = nullptr;
            BFP_CUDA_CHECK(cudaMalloc(&tmp, n * sizeof(float)));

            launchDecodeKernel(BlockSize,
                                       n,
                                       detail::toDevicePtr(x_elements),
                                       x_scales,
                                       x_biases,
                                       tmp,
                                       stream_);
            BFP_CUBLAS_CHECK(cublasSscal(handle_, n, alpha, tmp, incx));
            launchEncodeKernel(BlockSize,
                                       n,
                                       tmp,
                                       x_scales,
                                       x_biases,
                                       detail::toDevicePtr(x_elements),
                                       stream_);

            cudaFree(tmp);
        }

        virtual void axpy(std::size_t n,
                          const float*  alpha,
                          const bfp::Float8_E4M3*  x_elements,
                          const float*  x_scales,
                          const float*  x_biases, int incx,
                          bfp::Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            if (n == 0) return;
            assert(handle_ && "cuBLAS handle must be set before calling axpy()");

            float *tmp_x = nullptr, *tmp_y = nullptr;
            BFP_CUDA_CHECK(cudaMalloc(&tmp_x, n * sizeof(float)));
            BFP_CUDA_CHECK(cudaMalloc(&tmp_y, n * sizeof(float)));

            launchDecodeKernel(BlockSize,
                                       n,
                                       detail::toDevicePtr(x_elements),
                                       x_scales,
                                       x_biases,
                                       tmp_x,
                                       stream_);
            launchDecodeKernel(BlockSize,
                                       n,
                                       detail::toDevicePtr(y_elements),
                                       y_scales,
                                       y_biases,
                                       tmp_y,
                                       stream_);

            BFP_CUBLAS_CHECK(cublasSaxpy(handle_, n, alpha, tmp_x, incx, tmp_y, incy));

            launchEncodeKernel(BlockSize,
                                       n,
                                       tmp_y,
                                       y_scales,
                                       y_biases,
                                       detail::toDevicePtr(y_elements),
                                       stream_);

            cudaFree(tmp_x);
            cudaFree(tmp_y);
        }

        virtual void copy(std::size_t n,
                          const bfp::Float8_E4M3*  x_elements,
                          const float*  x_scales,
                          const float*  x_biases, int incx,
                          bfp::Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            // TODO: Implement copy kernel similar to CPU path if needed.
            (void)n;
            (void)x_elements;
            (void)x_scales;
            (void)x_biases;
            (void)incx;
            (void)y_elements;
            (void)y_scales;
            (void)y_biases;
            (void)incy;
        }

        virtual void swap(std::size_t n,
                          bfp::Float8_E4M3*  x_elements,
                          float*  x_scales,
                          float*  x_biases, int incx,
                          bfp::Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            if (n == 0) return;
            assert(handle_ && "cuBLAS handle must be set before calling swap()");

            float *tmp_x = nullptr, *tmp_y = nullptr;
            BFP_CUDA_CHECK(cudaMalloc(&tmp_x, n * sizeof(float)));
            BFP_CUDA_CHECK(cudaMalloc(&tmp_y, n * sizeof(float)));

            launchDecodeKernel(BlockSize,
                                       n,
                                       detail::toDevicePtr(x_elements),
                                       x_scales,
                                       x_biases,
                                       tmp_x,
                                       stream_);
            launchDecodeKernel(BlockSize,
                                       n,
                                       detail::toDevicePtr(y_elements),
                                       y_scales,
                                       y_biases,
                                       tmp_y,
                                       stream_);

            BFP_CUBLAS_CHECK(cublasSswap(handle_, n, tmp_x, incx, tmp_y, incy));

            launchEncodeKernel(BlockSize,
                                       n,
                                       tmp_x,
                                       x_scales,
                                       x_biases,
                                       detail::toDevicePtr(x_elements),
                                       stream_);
            launchEncodeKernel(BlockSize,
                                       n,
                                       tmp_y,
                                       y_scales,
                                       y_biases,
                                       detail::toDevicePtr(y_elements),
                                       stream_);

            cudaFree(tmp_x);
            cudaFree(tmp_y);
        }

        virtual void dot(std::size_t n,
                         const bfp::Float8_E4M3*  x_elements,
                         const float*  x_scales,
                         const float*  x_biases, int incx,
                         const bfp::Float8_E4M3*  y_elements,
                         const float*  y_scales,
                         const float*  y_biases, int incy,
                         float*  result) override
        {
            assert(handle_ && "cuBLAS handle must be set before calling dot()");
            
            float* tmp_x;
            BFP_CUDA_CHECK(cudaMalloc(&tmp_x, n * sizeof(float)));
            float* tmp_y;
            BFP_CUDA_CHECK(cudaMalloc(&tmp_y, n * sizeof(float)));

            launchDecodeKernel(BlockSize,
                                       n,
                                       detail::toDevicePtr(x_elements),
                                       x_scales,
                                       x_biases,
                                       tmp_x,
                                       stream_);
            launchDecodeKernel(BlockSize,
                                       n,
                                       detail::toDevicePtr(y_elements),
                                       y_scales,
                                       y_biases,
                                       tmp_y,
                                       stream_);

            BFP_CUBLAS_CHECK(cublasSdot(handle_, n, tmp_x, incx, tmp_y, incy, result));

            cudaFree(tmp_x);
            cudaFree(tmp_y);
        }

        // ----------------------
        // GEMM
        // ----------------------
        virtual void gemm(KernelMatOp transa, KernelMatOp transb,
                          std::size_t m, std::size_t n, std::size_t k,
                          const float*  alpha,
                          const bfp::Float8_E4M3*  A_elements,
                          const float*  A_scales,
                          const float*  A_biases, int lda,
                          const bfp::Float8_E4M3*  B_elements,
                          const float*  B_scales,
                          const float*  B_biases, int ldb,
                          const float*  beta,
                          bfp::Float8_E4M3*  C_elements,
                          float*  C_scales,
                          float*  C_biases, int ldc) override
        {
            // float tmp_A[m * k], tmp_B[k * n], tmp_C[m * n];
            if (m == 0 || n == 0 || k == 0) return;
            assert(handle_ && "cuBLAS handle must be set before calling gemm()");

            float *tmp_A = nullptr, *tmp_B = nullptr, *tmp_C = nullptr;
            const int sizeA = m * k;
            const int sizeB = k * n;
            const int sizeC = m * n;

            BFP_CUDA_CHECK(cudaMalloc(&tmp_A, sizeA * sizeof(float)));
            BFP_CUDA_CHECK(cudaMalloc(&tmp_B, sizeB * sizeof(float)));
            BFP_CUDA_CHECK(cudaMalloc(&tmp_C, sizeC * sizeof(float)));

            launchDecodeKernel(BlockSize,
                                       sizeA,
                                       detail::toDevicePtr(A_elements),
                                       A_scales,
                                       A_biases,
                                       tmp_A,
                                       stream_);
            launchDecodeKernel(BlockSize,
                                       sizeB,
                                       detail::toDevicePtr(B_elements),
                                       B_scales,
                                       B_biases,
                                       tmp_B,
                                       stream_);
            launchDecodeKernel(BlockSize,
                                       sizeC,
                                       detail::toDevicePtr(C_elements),
                                       C_scales,
                                       C_biases,
                                       tmp_C,
                                       stream_);

            const cublasOperation_t opA = toCublasTranspose(transa);
            const cublasOperation_t opB = toCublasTranspose(transb);

            BFP_CUBLAS_CHECK(cublasSgemm(handle_,
                                         opA,
                                         opB,
                                         m, n, k,
                                         alpha,
                                         tmp_A, lda,
                                         tmp_B, ldb,
                                         beta,
                                         tmp_C, ldc));

            launchEncodeKernel(BlockSize,
                                       sizeC,
                                       tmp_C,
                                       C_scales,
                                       C_biases,
                                       detail::toDevicePtr(C_elements),
                                       stream_);

            cudaFree(tmp_A);
            cudaFree(tmp_B);
            cudaFree(tmp_C);
        }

        // ----------------------
        // GEMV
        // ----------------------
        virtual void gemv(KernelMatOp trans,
                          std::size_t m, std::size_t n,
                          const float*  alpha,
                          const bfp::Float8_E4M3*  A_elements,
                          const float*  A_scales,
                          const float*  A_biases, int lda,
                          const bfp::Float8_E4M3*  x_elements,
                          const float*  x_scales,
                          const float*  x_biases, int incx,
                          const float*  beta,
                          bfp::Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            // float tmp_A[m * n], tmp_x[n], tmp_y[m];
            if (m == 0 || n == 0) return;
            assert(handle_ && "cuBLAS handle must be set before calling gemv()");

            float *tmp_A = nullptr, *tmp_x = nullptr, *tmp_y = nullptr;
            const int sizeA = m * n;

            BFP_CUDA_CHECK(cudaMalloc(&tmp_A, sizeA * sizeof(float)));
            BFP_CUDA_CHECK(cudaMalloc(&tmp_x, n * sizeof(float)));
            BFP_CUDA_CHECK(cudaMalloc(&tmp_y, m * sizeof(float)));

            launchDecodeKernel(BlockSize,
                                       sizeA,
                                       detail::toDevicePtr(A_elements),
                                       A_scales,
                                       A_biases,
                                       tmp_A,
                                       stream_);
            launchDecodeKernel(BlockSize,
                                       n,
                                       detail::toDevicePtr(x_elements),
                                       x_scales,
                                       x_biases,
                                       tmp_x,
                                       stream_);
            launchDecodeKernel(BlockSize,
                                       m,
                                       detail::toDevicePtr(y_elements),
                                       y_scales,
                                       y_biases,
                                       tmp_y,
                                       stream_);

            const cublasOperation_t op = toCublasTranspose(trans);

            BFP_CUBLAS_CHECK(cublasSgemv(handle_,
                                         op,
                                         m, n,
                                         alpha,
                                         tmp_A, lda,
                                         tmp_x, incx,
                                         beta,
                                         tmp_y, incy));

            launchEncodeKernel(BlockSize,
                                       m,
                                       tmp_y,
                                       y_scales,
                                       y_biases,
                                       detail::toDevicePtr(y_elements),
                                       stream_);

            cudaFree(tmp_A);
            cudaFree(tmp_x);
            cudaFree(tmp_y);
        }

        // 2D helpers (not currently implemented for this kernel)
        virtual void scale2D(std::size_t m, std::size_t n,
                             const float* alpha,
                             bfp::Float8_E4M3* x_elements,
                             float* x_scales,
                             float* x_biases,
                             int ldx) override
        {
            (void)m; (void)n; (void)alpha; (void)x_elements;
            (void)x_scales; (void)x_biases; (void)ldx;
            BFP_UNREACHABLE();
        }

        virtual void axpy2D(std::size_t m, std::size_t n,
                            const float* alpha,
                            const bfp::Float8_E4M3* x_elements,
                            const float* x_scales,
                            const float* x_biases, int lda,
                            bfp::Float8_E4M3* y_elements,
                            float* y_scales,
                            float* y_biases, int ldy) override
        {
            (void)m; (void)n; (void)alpha; (void)x_elements; (void)x_scales;
            (void)x_biases; (void)lda; (void)y_elements; (void)y_scales;
            (void)y_biases; (void)ldy;
            BFP_UNREACHABLE();
        }

        virtual void copy2D(std::size_t m, std::size_t n,
                            const bfp::Float8_E4M3* x_elements,
                            const float* x_scales,
                            const float* x_biases, int lda,
                            bfp::Float8_E4M3* y_elements,
                            float* y_scales,
                            float* y_biases, int ldy) override
        {
            (void)m; (void)n; (void)x_elements; (void)x_scales;
            (void)x_biases; (void)lda; (void)y_elements; (void)y_scales;
            (void)y_biases; (void)ldy;
            BFP_UNREACHABLE();
        }

        virtual void swap2D(std::size_t m, std::size_t n,
                            bfp::Float8_E4M3* x_elements,
                            float* x_scales,
                            float* x_biases, int lda,
                            bfp::Float8_E4M3* y_elements,
                            float* y_scales,
                            float* y_biases, int ldy) override
        {
            (void)m; (void)n; (void)x_elements; (void)x_scales;
            (void)x_biases; (void)lda; (void)y_elements; (void)y_scales;
            (void)y_biases; (void)ldy;
            BFP_UNREACHABLE();
        }
    };
}
