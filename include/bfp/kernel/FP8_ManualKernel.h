#pragma once

#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/scalar/PackedE4M3.h"
#include "bfp/kernel/KernelBase.h"

#include <cblas.h>
#include <omp.h>
#include <cassert> // For assert()
#include <complex> // For std::complex
#ifdef __AVX2__
#include "immintrin.h"
#endif //__AVX2__

namespace bfp::kernel
{

    template<int BlockSize>
    class ManualKernelFloat8 : public KernelBaseBlock<BlockSize, Float8_E4M3, float, float>
    {
    public:
        virtual ~ManualKernelFloat8() {}

    public:
        // ----------------------
        // Level 1: Vector ops
        // ----------------------
        virtual void scale(int n,
                           const float* __restrict__ alpha,
                           Float8_E4M3* __restrict__ x_elements_param,
                           float* __restrict__ x_scales_param,
                           float* __restrict__ x_biases_param,
                           int incx) override
        {
            Float8_E4M3* __restrict__ x_elements =
                static_cast<Float8_E4M3*>(__builtin_assume_aligned(x_elements_param, 32));
            float* __restrict__ x_scales =
                static_cast<float*>(__builtin_assume_aligned(x_scales_param, 32));
            float* __restrict__ x_biases =
                static_cast<float*>(__builtin_assume_aligned(x_biases_param, 32));

            const std::size_t end = n / BlockSize;
#pragma omp unroll partial(16)
            for (std::size_t i = 0; i < end; ++i)
            {
                x_scales[i] *= *alpha;
            }
        }

        virtual void axpy(int n,
                          const float* __restrict__ alpha,
                          const Float8_E4M3* __restrict__ x_elements_param,
                          const float* __restrict__ x_scales_param,
                          const float* __restrict__ x_biases_param, int incx,
                          Float8_E4M3* __restrict__ y_elements_param,
                          float* __restrict__ y_scales_param,
                          float* __restrict__ y_biases_param, int incy) override
        {
            const Float8_E4M3* __restrict__ x_elements =
                static_cast<const Float8_E4M3*>(__builtin_assume_aligned(x_elements_param, 32));
            const float* __restrict__ x_scales =
                static_cast<const float*>(__builtin_assume_aligned(x_scales_param, 32));
            const float* __restrict__ x_biases =
                static_cast<const float*>(__builtin_assume_aligned(x_biases_param, 32));
            Float8_E4M3* __restrict__ y_elements =
                static_cast<Float8_E4M3*>(__builtin_assume_aligned(y_elements_param, 32));
            float* __restrict__ y_scales =
                static_cast<float*>(__builtin_assume_aligned(y_scales_param, 32));
            float* __restrict__ y_biases =
                static_cast<float*>(__builtin_assume_aligned(y_biases_param, 32));

            // TODO: Not implmeneted yet
        }

        virtual void copy(int n,
                          const Float8_E4M3* __restrict__ x_elements_param,
                          const float* __restrict__ x_scales_param,
                          const float* __restrict__ x_biases_param, int incx,
                          Float8_E4M3* __restrict__ y_elements_param,
                          float* __restrict__ y_scales_param,
                          float* __restrict__ y_biases_param, int incy) override
        {

            // Tell compiler that parameters are alligned
            const Float8_E4M3* __restrict__ x_elements =
                static_cast<const Float8_E4M3*>(__builtin_assume_aligned(x_elements_param, 32));
            const float* __restrict__ x_scales =
                static_cast<const float*>(__builtin_assume_aligned(x_scales_param, 32));
            const float* __restrict__ x_biases =
                static_cast<const float*>(__builtin_assume_aligned(x_biases_param, 32));
            Float8_E4M3* __restrict__ y_elements =
                static_cast<Float8_E4M3*>(__builtin_assume_aligned(y_elements_param, 32));
            float* __restrict__ y_scales =
                static_cast<float*>(__builtin_assume_aligned(y_scales_param, 32));
            float* __restrict__ y_biases =
                static_cast<float*>(__builtin_assume_aligned(y_biases_param, 32));
            std::copy_n(x_elements, n, y_elements);
            std::copy_n(x_scales, n / BlockSize, y_scales);
            std::copy_n(x_biases, n / BlockSize, y_biases);
        }

        virtual void swap(int n,
                          Float8_E4M3* __restrict__ x_elements_param,
                          float* __restrict__ x_scales_param,
                          float* __restrict__ x_biases_param, int incx,
                          Float8_E4M3* __restrict__ y_elements_param,
                          float* __restrict__ y_scales_param,
                          float* __restrict__ y_biases_param, int incy) override
        {
            Float8_E4M3* __restrict__ x_elements =
                static_cast<Float8_E4M3*>(__builtin_assume_aligned(x_elements_param, 32));
            float* __restrict__ x_scales =
                static_cast<float*>(__builtin_assume_aligned(x_scales_param, 32));
            float* __restrict__ x_biases =
                static_cast<float*>(__builtin_assume_aligned(x_biases_param, 32));
            Float8_E4M3* __restrict__ y_elements =
                static_cast<Float8_E4M3*>(__builtin_assume_aligned(y_elements_param, 32));
            float* __restrict__ y_scales =
                static_cast<float*>(__builtin_assume_aligned(y_scales_param, 32));
            float* __restrict__ y_biases =
                static_cast<float*>(__builtin_assume_aligned(y_biases_param, 32));

            // TODO: Not implmeneted yet
        }

        virtual void dot(int n,
                         const Float8_E4M3* __restrict__ x_elements_param,
                         const float* __restrict__ x_scales_param,
                         const float* __restrict__ x_biases_param, int incx,
                         const Float8_E4M3* __restrict__ y_elements_param,
                         const float* __restrict__ y_scales_param,
                         const float* __restrict__ y_biases_param, int incy,
                         float* __restrict__ result) override
        {
            const Float8_E4M3* __restrict__ x_elements =
                static_cast<const Float8_E4M3*>(__builtin_assume_aligned(x_elements_param, 32));
            const float* __restrict__ x_scales =
                static_cast<const float*>(__builtin_assume_aligned(x_scales_param, 32));
            const float* __restrict__ x_biases =
                static_cast<const float*>(__builtin_assume_aligned(x_biases_param, 32));
            const Float8_E4M3* __restrict__ y_elements =
                static_cast<const Float8_E4M3*>(__builtin_assume_aligned(y_elements_param, 32));
            const float* __restrict__ y_scales =
                static_cast<const float*>(__builtin_assume_aligned(y_scales_param, 32));
            const float* __restrict__ y_biases =
                static_cast<const float*>(__builtin_assume_aligned(y_biases_param, 32));

            assert(BlockSize % 16 == 0 &&
                   "ManualKernelFloat8::dot() requires BlockSize to be a multiple of 16.");

            float res = 0.f;
            const std::size_t blocks = n / BlockSize;

#pragma omp parallel for reduction(+ : res)
            for (std::size_t b = 0; b < blocks; ++b)
            {
                const int start = b * BlockSize;

                float scale_x = static_cast<float>(x_scales[b]);
                float scale_y = static_cast<float>(y_scales[b]);
                float bias_x = static_cast<float>(x_biases[b]);
                float bias_y = static_cast<float>(y_biases[b]);

                float xy_dot = 0.0f; // Sum of x_elem * y_elem
                float x_sum = 0.0f;  // Sum of x_elem
                float y_sum = 0.0f;  // Sum of y_elem

#ifdef __AVX2__
                __m256 resultVec1 = _mm256_setzero_ps();
                __m256 resultVec2 = _mm256_setzero_ps();
                __m256 x_acc1 = _mm256_setzero_ps();
                __m256 x_acc2 = _mm256_setzero_ps();
                __m256 y_acc1 = _mm256_setzero_ps();
                __m256 y_acc2 = _mm256_setzero_ps();
                __m256 xHigh, xLow, yHigh, yLow;
                const __m128i* x_el = reinterpret_cast<const __m128i*>(&x_elements[start]);
                const __m128i* y_el = reinterpret_cast<const __m128i*>(&y_elements[start]);

                for (std::size_t j = 0; j < BlockSize / 16; ++j)
                {
                    __m128i xVal = _mm_load_si128(&x_el[j]);
                    __m128i yVal = _mm_load_si128(&y_el[j]);

                    bfp::PackedE4M3::decode(xVal, &xHigh, &xLow);
                    bfp::PackedE4M3::decode(yVal, &yHigh, &yLow);

                    resultVec1 = _mm256_fmadd_ps(xHigh, yHigh, resultVec1);
                    resultVec2 = _mm256_fmadd_ps(xLow, yLow, resultVec2);

                    x_acc1 = _mm256_add_ps(x_acc1, xHigh);
                    x_acc2 = _mm256_add_ps(x_acc2, xLow);
                    y_acc1 = _mm256_add_ps(y_acc1, yHigh);
                    y_acc2 = _mm256_add_ps(y_acc2, yLow);
                }
                __m256 resultVec = _mm256_add_ps(resultVec1, resultVec2);
                __m256 x_acc = _mm256_add_ps(x_acc1, x_acc2);
                __m256 y_acc = _mm256_add_ps(y_acc1, y_acc2);
                xy_dot = bfp::PackedE4M3::hsum256PsFast(resultVec);
                x_sum = bfp::PackedE4M3::hsum256PsFast(x_acc);
                y_sum = bfp::PackedE4M3::hsum256PsFast(y_acc);

                // TODO: x_sum and y_sum
#else // no __AVX2__
#pragma omp unroll partial(16)
                for (std::size_t j = 0; j < BlockSize; ++j)
                {
                    const unsigned j_idx = start + j;
                    const float elementx = static_cast<float>(x_elements[j_idx]);
                    const float elementy = static_cast<float>(y_elements[j_idx]);
                    xy_dot += elementx * elementy;
                    x_sum += elementx;
                    y_sum += elementy;
                }
#endif //__AVX2__

                // TODO: add BiasA*ElementB*ScaleB contributions that are currently missing
                res += xy_dot * scale_x * scale_y;
                res += BlockSize * bias_x * bias_y;
                res += bias_x * scale_y * y_sum;
                res += bias_y * scale_x * x_sum;
            }
            *result = res;
        }

        // ----------------------
        // GEMM
        // ----------------------
        virtual void gemm(KernelMatOp transa, KernelMatOp transb,
                          int m, int n, int k,
                          const float* __restrict__ alpha,
                          const Float8_E4M3* __restrict__ A_elements_param,
                          const float* __restrict__ A_scales_param,
                          const float* __restrict__ A_biases_param, int lda,
                          const Float8_E4M3* __restrict__ B_elements_param,
                          const float* __restrict__ B_scales_param,
                          const float* __restrict__ B_biases_param, int ldb,
                          const float* __restrict__ beta,
                          Float8_E4M3* __restrict__ C_elements_param,
                          float* __restrict__ C_scales_param,
                          float* __restrict__ C_biases_param, int ldc) override
        {
            const Float8_E4M3* __restrict__ A_elements =
                static_cast<const Float8_E4M3*>(__builtin_assume_aligned(A_elements_param, 32));
            const float* __restrict__ A_scales =
                static_cast<const float*>(__builtin_assume_aligned(A_scales_param, 32));
            const float* __restrict__ A_biases =
                static_cast<const float*>(__builtin_assume_aligned(A_biases_param, 32));
            const Float8_E4M3* __restrict__ B_elements =
                static_cast<const Float8_E4M3*>(__builtin_assume_aligned(B_elements_param, 32));
            const float* __restrict__ B_scales =
                static_cast<const float*>(__builtin_assume_aligned(B_scales_param, 32));
            const float* __restrict__ B_biases =
                static_cast<const float*>(__builtin_assume_aligned(B_biases_param, 32));
            Float8_E4M3* __restrict__ C_elements =
                static_cast<Float8_E4M3*>(__builtin_assume_aligned(C_elements_param, 32));
            float* __restrict__ C_scales =
                static_cast<float*>(__builtin_assume_aligned(C_scales_param, 32));
            float* __restrict__ C_biases =
                static_cast<float*>(__builtin_assume_aligned(C_biases_param, 32));

            // TODO: Not implmeneted yet
        }

        // ----------------------
        // GEMV
        // ----------------------
        virtual void gemv(KernelMatOp trans,
                          int m, int n,
                          const float* __restrict__ alpha,
                          const Float8_E4M3* __restrict__ A_elements_param,
                          const float* __restrict__ A_scales_param,
                          const float* __restrict__ A_biases_param, int lda,
                          const Float8_E4M3* __restrict__ x_elements_param,
                          const float* __restrict__ x_scales_param,
                          const float* __restrict__ x_biases_param, int incx,
                          const float* __restrict__ beta,
                          Float8_E4M3* __restrict__ y_elements_param,
                          float* __restrict__ y_scales_param,
                          float* __restrict__ y_biases_param, int incy) override
        {
            const Float8_E4M3* __restrict__ A_elements =
                static_cast<const Float8_E4M3*>(__builtin_assume_aligned(A_elements_param, 32));
            const float* __restrict__ A_scales =
                static_cast<const float*>(__builtin_assume_aligned(A_scales_param, 32));
            const float* __restrict__ A_biases =
                static_cast<const float*>(__builtin_assume_aligned(A_biases_param, 32));
            const Float8_E4M3* __restrict__ x_elements =
                static_cast<const Float8_E4M3*>(__builtin_assume_aligned(x_elements_param, 32));
            const float* __restrict__ x_scales =
                static_cast<const float*>(__builtin_assume_aligned(x_scales_param, 32));
            const float* __restrict__ x_biases =
                static_cast<const float*>(__builtin_assume_aligned(x_biases_param, 32));
            Float8_E4M3* __restrict__ y_elements =
                static_cast<Float8_E4M3*>(__builtin_assume_aligned(y_elements_param, 32));
            float* __restrict__ y_scales =
                static_cast<float*>(__builtin_assume_aligned(y_scales_param, 32));
            float* __restrict__ y_biases =
                static_cast<float*>(__builtin_assume_aligned(y_biases_param, 32));

            // TODO: also optimize for when BlockSize is small, especially false sharing between y_elements

            assert(BlockSize % 16 == 0 &&
                   "ManualKernelFloat8::dot() requires BlockSize to be a multiple of 16.");

            const unsigned blocks_dim_n = n / BlockSize; // How many blocks are stored above each other in dimension n (for x)
            const unsigned blocks_dim_m = m / BlockSize; // How many blocks are stored above each other in each col of A;

#pragma omp parallel for schedule(static) proc_bind(spread)
            for (unsigned row_block = 0; row_block < blocks_dim_m; ++row_block)
            {
                // output block range (rows)
                const unsigned row_start = row_block * BlockSize;
                float result[BlockSize];

#pragma omp unroll partial(16)
                for (unsigned j = 0; j < BlockSize; ++j)
                    result[j] = 0.0f; // TODO: Instead Initalise result with values from y to get general MatVec mul;

                for (unsigned col_block = 0; col_block < blocks_dim_n; ++col_block)
                {

                    const unsigned col_start = col_block * BlockSize;

                    float scalex = static_cast<float>(x_scales[col_block]);
                    float biasx = static_cast<float>(x_biases[col_block]);

                    float sumA[BlockSize];  // Sum of A (A dequantizised (A_el*A_sc+A_bi))
                    float dotAx[BlockSize]; // Sum of A*x (A dequantizised, x unscaled and unbiased  (A_el*A_sc+A_bi)*x_el)

#pragma omp unroll partial(16)
                    for (unsigned r = 0; r < BlockSize; ++r)
                    {
                        sumA[r] = 0.0f;
                        dotAx[r] = 0.0f;
                    }

                    for (unsigned c = 0; c < BlockSize; ++c)
                    {

                        const unsigned col = c + col_start;
                        const float elementx = static_cast<float>(x_elements[col]);

                        const unsigned A_block_index = col * blocks_dim_m + row_block;
                        const unsigned A_block_base = A_block_index * BlockSize;

                        const float scaleA = A_scales[A_block_index];
                        const float biasA = A_biases[A_block_index];

#pragma omp unroll partial(16)
                        for (unsigned r = 0; r < BlockSize; ++r)
                        {
                            const unsigned A_idx = A_block_base + r; // column-major within block
                            const float elementA = static_cast<float>(A_elements[A_idx]);
                            const float valueA = elementA * scaleA + biasA;
                            sumA[r] += valueA;
                            dotAx[r] += valueA * elementx;
                        }
                    }

#pragma omp unroll partial(16)
                    for (unsigned r = 0; r < BlockSize; ++r)
                    {
                        result[r] += biasx * sumA[r];
                        result[r] += scalex * dotAx[r];
                    }
                    // one element of the result is now done
                }

                // TODO: change to use requantization kernel

                // requantisation
                float min_val = result[0];
                float max_val = result[0];
                for (int j = 0; j < BlockSize; ++j)
                {
                    float v = result[j];
                    if (v < min_val)
                        min_val = v;
                    if (v > max_val)
                        max_val = v;
                }

                float t = 0.5f * (max_val + min_val);

                float s = 0.f;
                for (int j = 0; j < BlockSize; ++j)
                {
                    float abs_dev = fabsf(result[j] - t);
                    if (abs_dev > s) [[unlikely]]
                        s = abs_dev;
                }

                s /= 8; // TODO: in normal quantization, perhaps rescale according to that;

                if (s == 0.f) [[unlikely]]
                {
                    y_biases[row_block] = t;
                    y_scales[row_block] = 1.f;
                    for (int j = 0; j < BlockSize; ++j)
                        y_elements[row_start + j] = static_cast<Float8_E4M3>(0);
                    continue;
                }

                y_biases[row_block] = t;
                y_scales[row_block] = s;
#pragma omp unroll partial(16)
                for (int j = 0; j < BlockSize; ++j)
                {
                    y_elements[row_start + j] =
                        static_cast<Float8_E4M3>(roundf((result[j] - t) / s));
                }
                // end requantization
            }
        }
    };

} // namespace bfp::kernel
