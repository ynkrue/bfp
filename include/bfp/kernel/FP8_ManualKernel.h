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
                           Float8_E4M3* __restrict__ x_elements,
                           float* __restrict__ x_scales,
                           float* __restrict__ x_biases,
                           int incx) override
        {

            const std::size_t end = n / BlockSize;
#pragma omp unroll partial(16)
            for (std::size_t i = 0; i < end; ++i)
            {
                x_scales[i] *= *alpha;
            }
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
            // TODO: Not implmeneted yet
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
        }

        virtual void swap(int n,
                          Float8_E4M3* __restrict__ x_elements,
                          float* __restrict__ x_scales,
                          float* __restrict__ x_biases, int incx,
                          Float8_E4M3* __restrict__ y_elements,
                          float* __restrict__ y_scales,
                          float* __restrict__ y_biases, int incy) override
        {
            // TODO: Not implmeneted yet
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
            assert(BlockSize % 16 == 0 &&
                   "ManualKernelFloat8::dot() requires BlockSize to be a multiple of 16.");

            float res = 0.f;
            const std::size_t blocks = n / BlockSize;

#pragma omp parallel for reduction(+ : res)
            for (std::size_t b = 0; b < blocks; ++b)
            {
                const int start = b * BlockSize;
                const int end = std::min(start + BlockSize, n);

                float scaleA = static_cast<float>(x_scales[b]);
                float scaleB = static_cast<float>(y_scales[b]);
                float biasA = static_cast<float>(x_biases[b]);
                float biasB = static_cast<float>(y_biases[b]);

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
                __m256 aHigh, aLow, bHigh, bLow;
                const __m128i* x_el = reinterpret_cast<const __m128i*>(&x_elements[start]);
                const __m128i* y_el = reinterpret_cast<const __m128i*>(&y_elements[start]);

                for (std::size_t j = 0; j < BlockSize / 16; ++j)
                {
                    __m128i aVal = _mm_load_si128(&x_el[j]);
                    __m128i bVal = _mm_load_si128(&y_el[j]);

                    bfp::PackedE4M3::decode(aVal, &aHigh, &aLow);
                    bfp::PackedE4M3::decode(bVal, &bHigh, &bLow);

                    resultVec1 = _mm256_fmadd_ps(aHigh, bHigh, resultVec1);
                    resultVec2 = _mm256_fmadd_ps(aLow, bLow, resultVec2);

                    x_acc1 = _mm256_add_ps(x_acc1, aHigh);
                    x_acc2 = _mm256_add_ps(x_acc2, aLow);
                    y_acc1 = _mm256_add_ps(y_acc1, bHigh);
                    y_acc2 = _mm256_add_ps(y_acc2, bLow);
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
                res += xy_dot * scaleA * scaleB;
                res += (end - start) * biasA * biasB;
                res += biasA * scaleB * y_sum;
                res += biasB * scaleA * x_sum;
            }
            *result = res;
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
            // TODO: Not implmeneted yet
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
