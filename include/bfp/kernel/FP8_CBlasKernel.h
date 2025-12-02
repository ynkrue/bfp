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
        inline void decode(std::size_t n,
                           const Float8_E4M3* __restrict__ elements,
                           const float* __restrict__ scales,
                           const float* __restrict__ biases,
                           float* __restrict__ out) const
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                out[i] = ((elements[i] * scales[i / BlockSize]) + biases[i / BlockSize]);
            }
        }

        inline void encode(std::size_t n,
                           const float* __restrict__ in,
                           const float* __restrict__ scales,
                           const float* __restrict__ biases,
                           Float8_E4M3* __restrict__ elements) const
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                elements[i] = (in[i] - biases[i / BlockSize]) / scales[i / BlockSize];
            }
        }

        inline void decode2D(std::size_t nrows, std::size_t ncols,
                             const Float8_E4M3* __restrict__ elements,
                             const float* __restrict__ scales,
                             const float* __restrict__ biases,
                             float* __restrict__ out) const
        {
            const int blocks_per_row = ncols / BlockSize;
            const int blocks_per_col = nrows / BlockSize;

            for (int block_row = 0; block_row < blocks_per_col; ++block_row)
            {
                for (int block_col = 0; block_col < blocks_per_row; ++block_col)
                {
                    int block_index = block_row * blocks_per_row + block_col;
                    float scale = scales[block_index];
                    float bias = biases[block_index];

                    int row_start = block_row * BlockSize;
                    int col_start = block_col * BlockSize;

                    for (int r = 0; r < BlockSize; ++r)
                    {
                        for (int c = 0; c < BlockSize; ++c)
                        {
                            std::size_t global_row = row_start + r;
                            std::size_t global_col = col_start + c;
                            std::size_t out_idx = global_col * nrows + global_row; // column-major output

                            std::size_t elem_idx = block_index * (BlockSize * BlockSize) + r * BlockSize + c; // row-major within block
                            out[out_idx] = static_cast<float>(elements[elem_idx]) * scale + bias;
                        }
                    }
                }
            }
        }
        inline void encode2D(std::size_t nrows, int ncols,
                             const float* __restrict__ in,
                             const float* __restrict__ scales,
                             const float* __restrict__ biases,
                             Float8_E4M3* __restrict__ elements) const
        {
            const int blocks_per_row = ncols / BlockSize;
            const int blocks_per_col = nrows / BlockSize;

            for (int block_row = 0; block_row < blocks_per_col; ++block_row)
            {
                for (int block_col = 0; block_col < blocks_per_row; ++block_col)
                {
                    std::size_t block_index = block_row * blocks_per_row + block_col;
                    float scale = scales[block_index];
                    float bias = biases[block_index];

                    std::size_t row_start = block_row * BlockSize;
                    std::size_t col_start = block_col * BlockSize;

                    for (int r = 0; r < BlockSize; ++r)
                    {
                        for (int c = 0; c < BlockSize; ++c)
                        {
                            std::size_t global_row = row_start + r;
                            std::size_t global_col = col_start + c;
                            std::size_t in_idx = global_col * nrows + global_row; // column-major input

                            std::size_t elem_idx = block_index * (BlockSize * BlockSize) + r * BlockSize + c; // row-major within block
                            elements[elem_idx] = static_cast<Float8_E4M3>((in[in_idx] - bias) / scale);
                        }
                    }
                }
            }
        }

    public:
        // ----------------------
        // Level 1: Vector ops
        // ----------------------
        virtual void scale(std::size_t n,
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

        virtual void axpy(std::size_t n,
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

        virtual void copy(std::size_t n,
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

        virtual void swap(std::size_t n,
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

        virtual void scale2D(std::size_t m, std::size_t n,
                             const float* __restrict__ alpha,
                             Float8_E4M3* __restrict__ x_elements,
                             float* __restrict__ x_scales,
                             float* __restrict__ x_biases,
                             int incx) override
        {
            float tmp[n*m]; // stack array
            decode2D(m,n, x_elements, x_scales, x_biases, tmp);
            cblas_sscal(m*n, *alpha, tmp, incx);
            encode2D(m,n, tmp, x_scales, x_biases, x_elements);
        }

        virtual void axpy2D(std::size_t m, std::size_t n,
                            const float* __restrict__ alpha,
                            const Float8_E4M3* __restrict__ x_elements,
                            const float* __restrict__ x_scales,
                            const float* __restrict__ x_biases, int incx,
                            Float8_E4M3* __restrict__ y_elements,
                            float* __restrict__ y_scales,
                            float* __restrict__ y_biases, int incy) override
        {
            float tmp_x[n*m], tmp_y[n*m];
            decode2D(m,n, x_elements, x_scales, x_biases, tmp_x);
            decode2D(m,n, y_elements, y_scales, y_biases, tmp_y);

            cblas_saxpy(m*n, *alpha, tmp_x, incx, tmp_y, incy);

            encode2D(m,n, tmp_y, y_scales, y_biases, y_elements);
        }

        virtual void copy2D(std::size_t m, std::size_t n,
                            const Float8_E4M3* __restrict__ x_elements,
                            const float* __restrict__ x_scales,
                            const float* __restrict__ x_biases, int incx,
                            Float8_E4M3* __restrict__ y_elements,
                            float* __restrict__ y_scales,
                            float* __restrict__ y_biases, int incy) override
        {
	  int size = m*n;
            std::copy_n(x_elements, size, y_elements);
            std::copy_n(x_scales, size / BlockSize / BlockSize, y_scales);
            std::copy_n(x_biases, size / BlockSize / BlockSize, y_biases);
        }

        virtual void swap2D(std::size_t m, std::size_t n,
                            Float8_E4M3* __restrict__ x_elements,
                            float* __restrict__ x_scales,
                            float* __restrict__ x_biases, int incx,
                            Float8_E4M3* __restrict__ y_elements,
                            float* __restrict__ y_scales,
                            float* __restrict__ y_biases, int incy) override
        {
            float tmp_x[n*m], tmp_y[n*m];
            decode2D(m, n, x_elements, x_scales, x_biases, tmp_x);
            decode2D(m, n, y_elements, y_scales, y_biases, tmp_y);

            cblas_sswap(m*n, tmp_x, incx, tmp_y, incy);

            encode2D(m, n, tmp_x, x_scales, x_biases, x_elements);
            encode2D(m, n, tmp_y, y_scales, y_biases, y_elements);
        }

        virtual void dot(std::size_t n,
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
                          std::size_t m, std::size_t n, std::size_t k,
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
            float* tmp_B = (float*)malloc(sizeof(float) * n * k);
            float* tmp_C = (float*)malloc(sizeof(float) * m * n);
            decode2D(m, k, A_elements, A_scales, A_biases, tmp_A);
            decode2D(k, n, B_elements, B_scales, B_biases, tmp_B);
            decode2D(m, n, C_elements, C_scales, C_biases, tmp_C);

            cblas_sgemm(kCBlasOrder,
                        toCblasTranspose(transa),
                        toCblasTranspose(transb),
                        m, n, k,
                        *alpha,
                        tmp_A, lda,
                        tmp_B, ldb,
                        *beta,
                        tmp_C, ldc);

            for (int i = 0; i < n*m / BlockSize/BlockSize; ++i)
            { // For now, set bias manually TODO: Repalce with requantisation
                C_scales[i] = 1;
                C_biases[i] = 0;
            }

            encode2D(m, n, tmp_C, C_scales, C_biases, C_elements);
            free(tmp_A);
            free(tmp_B);
            free(tmp_C);
        }

        // ----------------------
        // GEMV
        // ----------------------
        virtual void gemv(KernelMatOp trans,
                          std::size_t m, std::size_t n,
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

            decode2D(m, n, A_elements, A_scales, A_biases, tmp_A);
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
