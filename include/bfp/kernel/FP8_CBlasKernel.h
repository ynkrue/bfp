#pragma once

#include "bfp/kernel/KernelBase.h"

#include <cblas.h>
#include <cassert> // For assert()
#include <complex> // For std::complex

#include "bfp/scalar/Float8_E4M3.h"

/* ==========================================================================
 * Warning !!!
 * ==========================================================================
 * All functions in here are very inefficient
 * Encode is also not correctly implemented...
 */

namespace bfp::kernel
{
    template<int BlockSize>
    class CBlasKernelFloat8 : public KernelBaseBlock<BlockSize, Float8_E4M3, float, float>
    {
    public:
        virtual ~CBlasKernelFloat8() {}

    private:
        inline void decode(int n,
                           const Float8_E4M3* __restrict__ elements,
                           const float* __restrict__ scales,
                           const float* __restrict__ biases,
                           float* __restrict__ out) const
        {
            for (int i = 0; i < n; ++i)
            {
                out[i] = ((elements[i] * scales[i / BlockSize]) + biases[i / BlockSize]);
            }
        }

        inline void encode(int n,
                           const float* __restrict__ in,
                           const float* __restrict__ scales,
                           const float* __restrict__ biases,
                           Float8_E4M3* __restrict__ elements) const
        {
            for (int i = 0; i < n; ++i)
            {
                elements[i] = (in[i] - biases[i / BlockSize]) / scales[i / BlockSize];
            }
        }

    public:
        // ----------------------
        // Level 1: Vector ops
        // ----------------------
        virtual void scale(int n,
                           const float* __restrict__ alpha,
                           Float8_E4M3* __restrict__ x_elements,
                           float* __restrict__ x_scales,
                           float* __restrict__ x_biases,
                           int incx) override
        {
            float tmp[n]; // stack array
            decode(n, x_elements, x_scales, x_biases, tmp);
            cblas_sscal(n, *alpha, tmp, incx);
            encode(n, tmp, x_scales, x_biases, x_elements);
        }

        virtual void axpy(int n,
                          const float* __restrict__ alpha,
                          const Float8_E4M3* __restrict__ x_elements,
                          const float* __restrict__ x_scales,
                          const float* __restrict__ x_biases, int incx,
                          Float8_E4M3* __restrict__ y_elements,
                          float* __restrict__ y_scales,
                          float* __restrict__ y_biases, int incy) override
        {
            float tmp_x[n], tmp_y[n];
            decode(n, x_elements, x_scales, x_biases, tmp_x);
            decode(n, y_elements, y_scales, y_biases, tmp_y);

            cblas_saxpy(n, *alpha, tmp_x, incx, tmp_y, incy);

            encode(n, tmp_y, y_scales, y_biases, y_elements);
        }

        virtual void copy(int n,
                          const Float8_E4M3* __restrict__ x_elements,
                          const float* __restrict__ x_scales,
                          const float* __restrict__ x_biases, int incx,
                          Float8_E4M3* __restrict__ y_elements,
                          float* __restrict__ y_scales,
                          float* __restrict__ y_biases, int incy) override
        {
            // TODO: Not implmeneted yet
            std::copy_n(x_elements, n, y_elements);
            std::copy_n(x_scales, n / BlockSize, y_scales);
            std::copy_n(x_biases, n / BlockSize, y_biases);
        }

        virtual void swap(int n,
                          Float8_E4M3* __restrict__ x_elements,
                          float* __restrict__ x_scales,
                          float* __restrict__ x_biases, int incx,
                          Float8_E4M3* __restrict__ y_elements,
                          float* __restrict__ y_scales,
                          float* __restrict__ y_biases, int incy) override
        {
            float tmp_x[n], tmp_y[n];
            decode(n, x_elements, x_scales, x_biases, tmp_x);
            decode(n, y_elements, y_scales, y_biases, tmp_y);

            cblas_sswap(n, tmp_x, incx, tmp_y, incy);

            encode(n, tmp_x, x_scales, x_biases, x_elements);
            encode(n, tmp_y, y_scales, y_biases, y_elements);
        }

        virtual void dot(int n,
                         const Float8_E4M3* __restrict__ x_elements,
                         const float* __restrict__ x_scales,
                         const float* __restrict__ x_biases, int incx,
                         const Float8_E4M3* __restrict__ y_elements,
                         const float* __restrict__ y_scales,
                         const float* __restrict__ y_biases, int incy,
                         float* __restrict__ result) override
        {
            float tmp_x[n], tmp_y[n];
            decode(n, x_elements, x_scales, x_biases, tmp_x);
            decode(n, y_elements, y_scales, y_biases, tmp_y);

            *result = cblas_sdot(n, tmp_x, incx, tmp_y, incy);
        }

        // ----------------------
        // GEMM
        // ----------------------
        virtual void gemm(KernelMatOp transa, KernelMatOp transb,
                          int m, int n, int k,
                          const float* __restrict__ alpha,
                          const Float8_E4M3* __restrict__ A_elements,
                          const float* __restrict__ A_scales,
                          const float* __restrict__ A_biases, int lda,
                          const Float8_E4M3* __restrict__ B_elements,
                          const float* __restrict__ B_scales,
                          const float* __restrict__ B_biases, int ldb,
                          const float* __restrict__ beta,
                          Float8_E4M3* __restrict__ C_elements,
                          float* __restrict__ C_scales,
                          float* __restrict__ C_biases, int ldc) override
        {
            float* tmp_A = (float*)malloc(sizeof(float) * m * k);
            float* tmp_B = (float*)malloc(sizeof(float) * n*k);
            float* tmp_C = (float*)malloc(sizeof(float) * m*n);
            decode(m * k, A_elements, A_scales, A_biases, tmp_A);
            decode(k * n, B_elements, B_scales, B_biases, tmp_B);
            decode(m * n, C_elements, C_scales, C_biases, tmp_C);

            cblas_sgemm(kCBlasOrder,
                        toCblasTranspose(transa),
                        toCblasTranspose(transb),
                        m, n, k,
                        *alpha,
                        tmp_A, lda,
                        tmp_B, ldb,
                        *beta,
                        tmp_C, ldc);

            for (int i = 0; i < n / BlockSize; ++i)
            { // For now, set bias manually TODO: Repalce with requantisation
                C_scales[i] = 1;
                C_biases[i] = 0;
            }

            encode(m * n, tmp_C, C_scales, C_biases, C_elements);
	    free(tmp_A);
	    free(tmp_B);
	    free(tmp_C);
        }

        // ----------------------
        // GEMV
        // ----------------------
        virtual void gemv(KernelMatOp trans,
                          int m, int n,
                          const float* __restrict__ alpha,
                          const Float8_E4M3* __restrict__ A_elements,
                          const float* __restrict__ A_scales,
                          const float* __restrict__ A_biases, int lda,
                          const Float8_E4M3* __restrict__ x_elements,
                          const float* __restrict__ x_scales,
                          const float* __restrict__ x_biases, int incx,
                          const float* __restrict__ beta,
                          Float8_E4M3* __restrict__ y_elements,
                          float* __restrict__ y_scales,
                          float* __restrict__ y_biases, int incy) override
        {
            float* tmp_A = (float*)malloc(sizeof(float) * m * n);
            float* tmp_x = (float*)malloc(sizeof(float) * n);
            float* tmp_y = (float*)malloc(sizeof(float) * m);

            decode(m * n, A_elements, A_scales, A_biases, tmp_A);
            decode(n, x_elements, x_scales, x_biases, tmp_x);
            decode(m, y_elements, y_scales, y_biases, tmp_y);

            cblas_sgemv(kCBlasOrder,
                        toCblasTranspose(trans),
                        m, n,
                        *alpha,
                        tmp_A, lda,
                        tmp_x, incx,
                        *beta,
                        tmp_y, incy);

            for (int i = 0; i < n / BlockSize; ++i)
            { // For now, set bias manually TODO: Repalce with requantisation
                y_scales[i] = 1;
                y_biases[i] = 0;
            }

            encode(m, tmp_y, y_scales, y_biases, y_elements);

            free(tmp_A);
            free(tmp_x);
            free(tmp_y);
        }
    };

} // namespace bfp::kernel
