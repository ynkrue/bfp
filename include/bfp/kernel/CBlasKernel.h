#pragma once

#include "bfp/kernel/KernelBase.h"

#include <cblas.h>
#include <cassert> // For assert()
#include <complex> // For std::complex

namespace bfp::kernel
{
    /**
     * @brief Helper to map the abstract KernelMatOp to the CBLAS enum.
     *
     * The enum values in KernelBase are based on cuBLAS (N=0, T=1, C=2),
     * but the standard CBLAS enums (CblasNoTrans, CblasTrans) have
     * different integer values.
     */
    inline CBLAS_TRANSPOSE toCblasTranspose(KernelMatOp op)
    {
        switch (op)
        {
        case KernelMatOp::N:
            return CblasNoTrans;
        case KernelMatOp::T:
            return CblasTrans;
        case KernelMatOp::C: // HERMITAN
            return CblasConjTrans;
        case KernelMatOp::CONJG:
        default:
            // CONJG is noted as "not supported" in the base class.
            assert(false && "Unsupported KernelMatOp::CONJG or invalid value.");
            return CblasNoTrans;
        }
    }

    // --- Base Template Declaration ---
    template<typename S>
    class CBlasKernel;

    // Assume Row-Major layout for all specializations
    static constexpr CBLAS_ORDER kCBlasOrder = CblasColMajor;

    // --- Specialization for <float> ---
    template<>
    class CBlasKernel<float> : public KernelBase<float>
    {
    public:
        virtual ~CBlasKernel() {}

        virtual void scale(std::size_t n,
                           const float* alpha,
                           float* x, int incx) override
        {
            cblas_sscal(n, *alpha, x, incx);
        }

        virtual void axpy(std::size_t n,
                          const float* alpha,
                          const float* x, int incx,
                          float* y, int incy) override
        {
            cblas_saxpy(n, *alpha, x, incx, y, incy);
        }

        virtual void copy(std::size_t n,
                          const float* x, int incx,
                          float* y, int incy) override
        {
            cblas_scopy(n, x, incx, y, incy);
        }

        virtual void swap(std::size_t n,
                          float* x, int incx,
                          float* y, int incy) override
        {
            cblas_sswap(n, x, incx, y, incy);
        }

        virtual void dot(std::size_t n,
                         const float* x, int incx,
                         const float* y, int incy,
                         float* result) override
        {
            *result = cblas_sdot(n, x, incx, y, incy);
        }

        virtual void gemm(
            KernelMatOp transa, KernelMatOp transb,
            std::size_t m, std::size_t n, std::size_t k,
            const float* alpha,
            const float* A, int lda,
            const float* B, int ldb,
            const float* beta,
            float* C, int ldc) override
        {
            cblas_sgemm(kCBlasOrder,
                        toCblasTranspose(transa),
                        toCblasTranspose(transb),
                        m, n, k,
                        *alpha,
                        A, lda,
                        B, ldb,
                        *beta,
                        C, ldc);
        }

        virtual void gemv(
            KernelMatOp trans,
            std::size_t m, std::size_t n,
            const float* alpha,
            const float* A, int lda,
            const float* x, int incx,
            const float* beta,
            float* y, int incy) override
        {
            cblas_sgemv(kCBlasOrder,
                        toCblasTranspose(trans),
                        m, n,
                        *alpha,
                        A, lda,
                        x, incx,
                        *beta,
                        y, incy);
        }
    };

    // --- Specialization for <double> ---
    template<>
    class CBlasKernel<double> : public KernelBase<double>
    {
    public:
        virtual ~CBlasKernel() {}

        virtual void scale(std::size_t n,
                           const double* alpha,
                           double* x, int incx) override
        {
            cblas_dscal(n, *alpha, x, incx);
        }

        virtual void axpy(std::size_t n,
                          const double* alpha,
                          const double* x, int incx,
                          double* y, int incy) override
        {
            cblas_daxpy(n, *alpha, x, incx, y, incy);
        }

        virtual void copy(std::size_t n,
                          const double* x, int incx,
                          double* y, int incy) override
        {
            cblas_dcopy(n, x, incx, y, incy);
        }

        virtual void swap(std::size_t n,
                          double* x, int incx,
                          double* y, int incy) override
        {
            cblas_dswap(n, x, incx, y, incy);
        }

        virtual void dot(std::size_t n,
                         const double* x, int incx,
                         const double* y, int incy,
                         double* result) override
        {
            *result = cblas_ddot(n, x, incx, y, incy);
        }

        virtual void gemm(
            KernelMatOp transa, KernelMatOp transb,
            std::size_t m, std::size_t n, std::size_t k,
            const double* alpha,
            const double* A, int lda,
            const double* B, int ldb,
            const double* beta,
            double* C, int ldc) override
        {
            cblas_dgemm(kCBlasOrder,
                        toCblasTranspose(transa),
                        toCblasTranspose(transb),
                        m, n, k,
                        *alpha,
                        A, lda,
                        B, ldb,
                        *beta,
                        C, ldc);
        }

        virtual void gemv(
            KernelMatOp trans,
            std::size_t m, std::size_t n,
            const double* alpha,
            const double* A, int lda,
            const double* x, int incx,
            const double* beta,
            double* y, int incy) override
        {
            cblas_dgemv(kCBlasOrder,
                        toCblasTranspose(trans),
                        m, n,
                        *alpha,
                        A, lda,
                        x, incx,
                        *beta,
                        y, incy);
        }
    };

    // --- Specialization for <std::complex<float>> ---
    template<>
    class CBlasKernel<std::complex<float>> : public KernelBase<std::complex<float>>
    {
    public:
        virtual ~CBlasKernel() {}

        virtual void scale(std::size_t n,
                           const std::complex<float>* alpha,
                           std::complex<float>* x, int incx) override
        {
            // CBLAS complex functions take void* for complex scalar args
            cblas_cscal(n, reinterpret_cast<const void*>(alpha),
                        reinterpret_cast<void*>(x), incx);
        }

        virtual void axpy(std::size_t n,
                          const std::complex<float>* alpha,
                          const std::complex<float>* x, int incx,
                          std::complex<float>* y, int incy) override
        {
            cblas_caxpy(n, reinterpret_cast<const void*>(alpha),
                        reinterpret_cast<const void*>(x), incx,
                        reinterpret_cast<void*>(y), incy);
        }

        virtual void copy(std::size_t n,
                          const std::complex<float>* x, int incx,
                          std::complex<float>* y, int incy) override
        {
            cblas_ccopy(n, reinterpret_cast<const void*>(x), incx,
                        reinterpret_cast<void*>(y), incy);
        }

        virtual void swap(std::size_t n,
                          std::complex<float>* x, int incx,
                          std::complex<float>* y, int incy) override
        {
            cblas_cswap(n, reinterpret_cast<void*>(x), incx,
                        reinterpret_cast<void*>(y), incy);
        }

        virtual void dot(std::size_t n,
                         const std::complex<float>* x, int incx,
                         const std::complex<float>* y, int incy,
                         std::complex<float>* result) override
        {
            // Use cdotu (unconjugated dot product, x^T * y) as implied by base class
            cblas_cdotu_sub(n, reinterpret_cast<const void*>(x), incx,
                            reinterpret_cast<const void*>(y), incy,
                            reinterpret_cast<void*>(result));
        }

        virtual void gemm(
            KernelMatOp transa, KernelMatOp transb,
            std::size_t m, std::size_t n, std::size_t k,
            const std::complex<float>* alpha,
            const std::complex<float>* A, int lda,
            const std::complex<float>* B, int ldb,
            const std::complex<float>* beta,
            std::complex<float>* C, int ldc) override
        {
            cblas_cgemm(kCBlasOrder,
                        toCblasTranspose(transa),
                        toCblasTranspose(transb),
                        m, n, k,
                        reinterpret_cast<const void*>(alpha),
                        reinterpret_cast<const void*>(A), lda,
                        reinterpret_cast<const void*>(B), ldb,
                        reinterpret_cast<const void*>(beta),
                        reinterpret_cast<void*>(C), ldc);
        }

        virtual void gemv(
            KernelMatOp trans,
            std::size_t m, std::size_t n,
            const std::complex<float>* alpha,
            const std::complex<float>* A, int lda,
            const std::complex<float>* x, int incx,
            const std::complex<float>* beta,
            std::complex<float>* y, int incy) override
        {
            cblas_cgemv(kCBlasOrder,
                        toCblasTranspose(trans),
                        m, n,
                        reinterpret_cast<const void*>(alpha),
                        reinterpret_cast<const void*>(A), lda,
                        reinterpret_cast<const void*>(x), incx,
                        reinterpret_cast<const void*>(beta),
                        reinterpret_cast<void*>(y), incy);
        }
    };

    // --- Specialization for <std::complex<double>> ---
    template<>
    class CBlasKernel<std::complex<double>> : public KernelBase<std::complex<double>>
    {
    public:
        virtual ~CBlasKernel() {}

        virtual void scale(std::size_t n,
                           const std::complex<double>* alpha,
                           std::complex<double>* x, int incx) override
        {
            cblas_zscal(n, reinterpret_cast<const void*>(alpha),
                        reinterpret_cast<void*>(x), incx);
        }

        virtual void axpy(std::size_t n,
                          const std::complex<double>* alpha,
                          const std::complex<double>* x, int incx,
                          std::complex<double>* y, int incy) override
        {
            cblas_zaxpy(n, reinterpret_cast<const void*>(alpha),
                        reinterpret_cast<const void*>(x), incx,
                        reinterpret_cast<void*>(y), incy);
        }

        virtual void copy(std::size_t n,
                          const std::complex<double>* x, int incx,
                          std::complex<double>* y, int incy) override
        {
            cblas_zcopy(n, reinterpret_cast<const void*>(x), incx,
                        reinterpret_cast<void*>(y), incy);
        }

        virtual void swap(std::size_t n,
                          std::complex<double>* x, int incx,
                          std::complex<double>* y, int incy) override
        {
            cblas_zswap(n, reinterpret_cast<void*>(x), incx,
                        reinterpret_cast<void*>(y), incy);
        }

        virtual void dot(std::size_t n,
                         const std::complex<double>* x, int incx,
                         const std::complex<double>* y, int incy,
                         std::complex<double>* result) override
        {
            // Use zdotu (unconjugated dot product, x^T * y)
            cblas_zdotu_sub(n, reinterpret_cast<const void*>(x), incx,
                            reinterpret_cast<const void*>(y), incy,
                            reinterpret_cast<void*>(result));
        }

        virtual void gemm(
            KernelMatOp transa, KernelMatOp transb,
            std::size_t m, std::size_t n, std::size_t k,
            const std::complex<double>* alpha,
            const std::complex<double>* A, int lda,
            const std::complex<double>* B, int ldb,
            const std::complex<double>* beta,
            std::complex<double>* C, int ldc) override
        {
            cblas_zgemm(kCBlasOrder,
                        toCblasTranspose(transa),
                        toCblasTranspose(transb),
                        m, n, k,
                        reinterpret_cast<const void*>(alpha),
                        reinterpret_cast<const void*>(A), lda,
                        reinterpret_cast<const void*>(B), ldb,
                        reinterpret_cast<const void*>(beta),
                        reinterpret_cast<void*>(C), ldc);
        }

        virtual void gemv(
            KernelMatOp trans,
            std::size_t m, std::size_t n,
            const std::complex<double>* alpha,
            const std::complex<double>* A, int lda,
            const std::complex<double>* x, int incx,
            const std::complex<double>* beta,
            std::complex<double>* y, int incy) override
        {
            cblas_zgemv(kCBlasOrder,
                        toCblasTranspose(trans),
                        m, n,
                        reinterpret_cast<const void*>(alpha),
                        reinterpret_cast<const void*>(A), lda,
                        reinterpret_cast<const void*>(x), incx,
                        reinterpret_cast<const void*>(beta),
                        reinterpret_cast<void*>(y), incy);
        }
    };

} // namespace bfp::kernel
