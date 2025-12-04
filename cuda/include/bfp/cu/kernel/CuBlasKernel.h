#pragma once

#include "bfp/kernel/KernelBase.h"

#include <cublas_v2.h>
#include <cassert>

#include "bfp/utils.h"

namespace bfp::cu::kernel
{
    using bfp::kernel::KernelBase;
    using bfp::kernel::KernelMatOp;

    inline cublasOperation_t toCuBlasTranspose(KernelMatOp op)
    {
        switch (op)
        {
        case KernelMatOp::N:
            return CUBLAS_OP_N;
        case KernelMatOp::T:
            return CUBLAS_OP_T;
        case KernelMatOp::C:
            return CUBLAS_OP_C;
        default:
            assert(false && "Unsupported KernelMatOp value for cuBLAS transpose");
            return CUBLAS_OP_N;
        }
    }

    // --- Base Template Declaration ---
    template<typename S>
    class CuBlasKernel;

    // --- Specialization for <float> ---
    template<>
    class CuBlasKernel<float> : public kernel::KernelBase<float>
    {
    public:
        CuBlasKernel() = default;
        ~CuBlasKernel()
        {
            if (handle_)
            {
                cublasDestroy(handle_);
            }
        }
        void setContext(cublasHandle_t handle, cudaStream_t stream = nullptr)
        {
            handle_ = handle;
            stream_ = stream;
            if (handle_ != nullptr)
            {
                BFP_CUBLAS_CHECK(cublasSetStream(handle_, stream_));
            }
        }

        virtual void scale(std::size_t n,
                           const float* alpha,
                           float* x, int incx) override
        {
            assert(handle_ && "cuBLAS handle must be set before calling scale()");
            BFP_CUBLAS_CHECK(cublasSscal(handle_, n, alpha, x, incx));
        }

        virtual void axpy(std::size_t n,
                          const float* alpha,
                          const float* x, int incx,
                          float* y, int incy) override
        {
            assert(handle_ && "cuBLAS handle must be set before calling axpy()");
            BFP_CUBLAS_CHECK(cublasSaxpy(handle_, n, alpha, x, incx, y, incy));
        }

        virtual void copy(std::size_t n,
                          const float* x, int incx,
                          float* y, int incy) override
        {
            assert(handle_ && "cuBLAS handle must be set before calling copy()");
            BFP_CUBLAS_CHECK(cublasScopy(handle_, n, x, incx, y, incy));
        }

        virtual void swap(std::size_t n,
                          float* x, int incx,
                          float* y, int incy) override
        {
            assert(handle_ && "cuBLAS handle must be set before calling swap()");
            BFP_CUBLAS_CHECK(cublasSswap(handle_, n, x, incx, y, incy));
        }

        virtual void dot(std::size_t n,
                         const float* x, int incx,
                         const float* y, int incy,
                         float* result) override
        {
            assert(handle_ && "cuBLAS handle must be set before calling dot()");
            BFP_CUBLAS_CHECK(cublasSdot(handle_, n, x, incx, y, incy, result));
        }

        virtual void gemm(KernelMatOp transa, KernelMatOp transb,
                          std::size_t m, std::size_t n, std::size_t k,
                          const float* alpha,
                          const float* A, int lda,
                          const float* B, int ldb,
                          const float* beta,
                          float* C, int ldc) override
        {
            assert(handle_ && "cuBLAS handle must be set before calling gemm()");
            BFP_CUBLAS_CHECK(
                cublasSgemm(handle_,
                            toCuBlasTranspose(transa),
                            toCuBlasTranspose(transb),
                            m, n, k,
                            alpha,
                            A, lda,
                            B, ldb,
                            beta,
                            C, ldc));
        }

        virtual void gemv(KernelMatOp trans,
                          std::size_t m, std::size_t n,
                          const float* alpha,
                          const float* A, int lda,
                          const float* x, int incx,
                          const float* beta,
                          float* y, int incy) override
        {
            assert(handle_ && "cuBLAS handle must be set before calling gemv()");
            BFP_CUBLAS_CHECK(
                cublasSgemv(handle_,
                            toCuBlasTranspose(trans),
                            m, n,
                            alpha,
                            A, lda,
                            x, incx,
                            beta,
                            y, incy));
        }

    private:
        cublasHandle_t handle_{nullptr};
        cudaStream_t stream_{nullptr};
    };
}
