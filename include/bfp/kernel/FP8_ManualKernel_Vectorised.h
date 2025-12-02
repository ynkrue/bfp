#pragma once

#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/scalar/PackedE4M3.h"
#include "bfp/kernel/KernelBase.h"

#include <cblas.h>
#include <omp.h>
#include "math.h"
#include <cassert>   // For assert()
#include <memory>    // For std::assume_alligned
#include <algorithm> //for max()
#ifdef __AVX2__
#include "immintrin.h"
#include <xmmintrin.h> // or immintrin.h for _mm_prefetch
#endif                 //__AVX2__

namespace bfp::kernel
{

    template<int BlockSize>
    class ManualKernelFloat8_Vectorised : public KernelBaseBlock<BlockSize, Float8_E4M3, float, float>
    {
    public:
        // ----------------------
        // Level 1: Vector ops
        // ----------------------
        virtual void scale(std::size_t n,
                           const float* __restrict__ alpha,
                           Float8_E4M3* __restrict__ x_elements_param,
                           float* __restrict__ x_scales_param,
                           float* __restrict__ x_biases_param,
                           int incx) override
        {
            // Tell compiler that parameters are alligned
            Float8_E4M3* __restrict__ x_elements =
                std::assume_aligned<32>(x_elements_param);
            float* __restrict__ x_scales =
                std::assume_aligned<32>(x_scales_param);
            float* __restrict__ x_biases =
                std::assume_aligned<32>(x_biases_param);

            const std::size_t end = n / BlockSize;
#pragma omp unroll partial(16)
            for (std::size_t i = 0; i < end; ++i)
            {
                x_scales[i] *= *alpha;
            }
        }

        virtual void axpy(std::size_t n,
                          const float* __restrict__ alpha,
                          const Float8_E4M3* __restrict__ x_elements_param,
                          const float* __restrict__ x_scales_param,
                          const float* __restrict__ x_biases_param, int incx,
                          Float8_E4M3* __restrict__ y_elements_param,
                          float* __restrict__ y_scales_param,
                          float* __restrict__ y_biases_param, int incy) override
        {
            // Tell compiler that parameters are alligned
            const Float8_E4M3* __restrict__ x_elements =
                std::assume_aligned<32>(x_elements_param);
            const float* __restrict__ x_scales =
                std::assume_aligned<32>(x_scales_param);
            const float* __restrict__ x_biases =
                std::assume_aligned<32>(x_biases_param);
            Float8_E4M3* __restrict__ y_elements =
                std::assume_aligned<32>(y_elements_param);
            float* __restrict__ y_scales =
                std::assume_aligned<32>(y_scales_param);
            float* __restrict__ y_biases =
                std::assume_aligned<32>(y_biases_param);

            // TODO: Not implmeneted yet
        }

        virtual void copy(std::size_t n,
                          const Float8_E4M3* __restrict__ x_elements_param,
                          const float* __restrict__ x_scales_param,
                          const float* __restrict__ x_biases_param, int incx,
                          Float8_E4M3* __restrict__ y_elements_param,
                          float* __restrict__ y_scales_param,
                          float* __restrict__ y_biases_param, int incy) override
        {
            // Tell compiler that parameters are alligned
            const Float8_E4M3* __restrict__ x_elements =
                std::assume_aligned<32>(x_elements_param);
            const float* __restrict__ x_scales =
                std::assume_aligned<32>(x_scales_param);
            const float* __restrict__ x_biases =
                std::assume_aligned<32>(x_biases_param);
            Float8_E4M3* __restrict__ y_elements =
                std::assume_aligned<32>(y_elements_param);
            float* __restrict__ y_scales =
                std::assume_aligned<32>(y_scales_param);
            float* __restrict__ y_biases =
                std::assume_aligned<32>(y_biases_param);
            std::copy_n(x_elements, n, y_elements);
            std::copy_n(x_scales, n / BlockSize, y_scales);
            std::copy_n(x_biases, n / BlockSize, y_biases);
        }

        virtual void swap(std::size_t n,
                          Float8_E4M3* __restrict__ x_elements_param,
                          float* __restrict__ x_scales_param,
                          float* __restrict__ x_biases_param, int incx,
                          Float8_E4M3* __restrict__ y_elements_param,
                          float* __restrict__ y_scales_param,
                          float* __restrict__ y_biases_param, int incy) override
        {
            // Tell compiler that parameters are alligned
            Float8_E4M3* __restrict__ x_elements =
                std::assume_aligned<32>(x_elements_param);
            float* __restrict__ x_scales =
                std::assume_aligned<32>(x_scales_param);
            float* __restrict__ x_biases =
                std::assume_aligned<32>(x_biases_param);
            Float8_E4M3* __restrict__ y_elements =
                std::assume_aligned<32>(y_elements_param);
            float* __restrict__ y_scales =
                std::assume_aligned<32>(y_scales_param);
            float* __restrict__ y_biases =
                std::assume_aligned<32>(y_biases_param);

            // TODO: Not implmeneted yet
        }

        virtual void scale2D(std::size_t m, std::size_t n,
                             const float* __restrict__ alpha,
                             Float8_E4M3* __restrict__ x_elements,
                             float* __restrict__ x_scales,
                             float* __restrict__ x_biases,
                             int incx) override
        {
            // TODO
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
            // TODO
        }

        virtual void copy2D(std::size_t m, std::size_t n,
                            const Float8_E4M3* __restrict__ x_elements,
                            const float* __restrict__ x_scales,
                            const float* __restrict__ x_biases, int incx,
                            Float8_E4M3* __restrict__ y_elements,
                            float* __restrict__ y_scales,
                            float* __restrict__ y_biases, int incy) override
        {
            std::size_t size = m * n;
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
            // TODO
        }

        virtual void dot(std::size_t n,
                         const Float8_E4M3* __restrict__ x_elements_param,
                         const float* __restrict__ x_scales_param,
                         const float* __restrict__ x_biases_param, int incx,
                         const Float8_E4M3* __restrict__ y_elements_param,
                         const float* __restrict__ y_scales_param,
                         const float* __restrict__ y_biases_param, int incy,
                         float* __restrict__ result) override
        {
            // Tell compiler that parameters are alligned
            const Float8_E4M3* __restrict__ x_elements =
                std::assume_aligned<32>(x_elements_param);
            const float* __restrict__ x_scales =
                std::assume_aligned<32>(x_scales_param);
            const float* __restrict__ x_biases =
                std::assume_aligned<32>(x_biases_param);
            const Float8_E4M3* __restrict__ y_elements =
                std::assume_aligned<32>(y_elements_param);
            const float* __restrict__ y_scales =
                std::assume_aligned<32>(y_scales_param);
            const float* __restrict__ y_biases =
                std::assume_aligned<32>(y_biases_param);

            assert(BlockSize % 16 == 0 &&
                   "ManualKernelFloat8::dot() requires BlockSize to be a multiple of 16.");

#ifdef __AVX2__
            const std::size_t blocks = n / BlockSize;

#pragma omp parallel
            {
                // Each thread keeps multiple accumulators
                __m256 resultVec1 = _mm256_setzero_ps();
                __m256 resultVec2 = _mm256_setzero_ps();

                // TODO: add more accumulators
#pragma omp for
                for (std::size_t b = 0; b < blocks; ++b)
                {
                    const int start = b * BlockSize;

                    float scale_x = static_cast<float>(x_scales[b]);
                    float scale_y = static_cast<float>(y_scales[b]);
                    float bias_x = static_cast<float>(x_biases[b]);
                    float bias_y = static_cast<float>(y_biases[b]);

                    __m256 scalexVec = _mm256_set1_ps(scale_x);
                    __m256 biasxVec = _mm256_set1_ps(bias_x);
                    __m256 scaleyVec = _mm256_set1_ps(scale_y);
                    __m256 biasyVec = _mm256_set1_ps(bias_y);

                    const __m128i* x_el = reinterpret_cast<const __m128i*>(&x_elements[start]);
                    const __m128i* y_el = reinterpret_cast<const __m128i*>(&y_elements[start]);

                    for (std::size_t j = 0; j < BlockSize / 16; ++j)
                    {
                        __m128i xVal = _mm_load_si128(&x_el[j]);
                        __m128i yVal = _mm_load_si128(&y_el[j]);

                        __m256 xHigh, xLow, yHigh, yLow;
                        bfp::PackedE4M3::fp8_to_fp32_Packed(xVal, &xHigh, &xLow);
                        bfp::PackedE4M3::fp8_to_fp32_Packed(yVal, &yHigh, &yLow);

                        __m256 xHighVal, xLowVal, yHighVal, yLowVal;
                        xHighVal = _mm256_fmadd_ps(xHigh, scalexVec, biasxVec);
                        xLowVal = _mm256_fmadd_ps(xLow, scalexVec, biasxVec);
                        yHighVal = _mm256_fmadd_ps(yHigh, scaleyVec, biasyVec);
                        yLowVal = _mm256_fmadd_ps(yLow, scaleyVec, biasyVec);

                        resultVec1 = _mm256_fmadd_ps(xHighVal, yHighVal, resultVec1);
                        resultVec2 = _mm256_fmadd_ps(xLowVal, yLowVal, resultVec2);
                    }
                }
                __m256 resultVec = _mm256_add_ps(resultVec1, resultVec2);
                float thread_res = bfp::PackedE4M3::hsum256PsFast(resultVec);
#pragma omp atomic
                *result += thread_res;
            }
            *result;

#else
            assert(false && "Vectorised requires AVX2");
#endif //__AVX2__
        }

        // ----------------------
        // GEMV
        // ----------------------
        virtual void gemv(KernelMatOp trans,
                          std::size_t m, std::size_t n,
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
            // Tell compiler that parameters are alligned
            const Float8_E4M3* __restrict__ A_elements =
                std::assume_aligned<32>(A_elements_param);
            const float* __restrict__ A_scales =
                std::assume_aligned<32>(A_scales_param);
            const float* __restrict__ A_biases =
                std::assume_aligned<32>(A_biases_param);
            const Float8_E4M3* __restrict__ x_elements =
                std::assume_aligned<32>(x_elements_param);
            const float* __restrict__ x_scales =
                std::assume_aligned<32>(x_scales_param);
            const float* __restrict__ x_biases =
                std::assume_aligned<32>(x_biases_param);
            Float8_E4M3* __restrict__ y_elements =
                std::assume_aligned<32>(y_elements_param);
            float* __restrict__ y_scales =
                std::assume_aligned<32>(y_scales_param);
            float* __restrict__ y_biases =
                std::assume_aligned<32>(y_biases_param);

            // TODO: also optimize for when BlockSize is small, especially false sharing between y_elements

            assert(BlockSize % 16 == 0 &&
                   "ManualKernelFloat8::dot() requires BlockSize to be a multiple of 16.");

// Assume having __AVX2__
#ifdef __AVX2__

            const std::size_t blocks_dim_n = n / BlockSize; // How many blocks are stored above each other in dimension n (for x)
            const std::size_t blocks_dim_m = m / BlockSize; // How many blocks are stored above each other in each col of A;
            const std::size_t block_elems = BlockSize * BlockSize;

#pragma omp parallel for schedule(static) proc_bind(spread)
            for (std::size_t row_block = 0; row_block < blocks_dim_m; ++row_block)
            {
                // output block range (rows)
                const std::size_t row_start = row_block * BlockSize;
                alignas(32) float result[BlockSize];

#pragma omp unroll partial(16)
                for (std::size_t j = 0; j < BlockSize; ++j)
                    result[j] = 0.0f; // TODO: Instead Initalise result with values from y to get general MatVec mul;

                for (std::size_t col_block = 0; col_block < blocks_dim_n; ++col_block)
                {
                    const std::size_t A_block_index = row_block * blocks_dim_n + col_block; // Block in row major
                    const std::size_t A_block_base = A_block_index * block_elems;
                    const std::size_t x_block_base = col_block * BlockSize;

                    const float scaleA = A_scales[A_block_index];
                    const float biasA = A_biases[A_block_index];
                    // Apply scale & bias
                    __m256 scaleAVec = _mm256_set1_ps(scaleA);
                    __m256 biasAVec = _mm256_set1_ps(biasA);

                    float scalex = static_cast<float>(x_scales[col_block]);
                    float biasx = static_cast<float>(x_biases[col_block]);
                    __m256 scalexVec = _mm256_set1_ps(scalex);
                    __m256 biasxVec = _mm256_set1_ps(biasx);

                    alignas(32) __m256 elementx[BlockSize / 8]; // Each __m256 stores 8 floats
                    for (std::size_t t = 0, idx = 0; t < BlockSize; t += 16, idx += 2)
                    {
                        __m128i xraw = _mm_load_si128(reinterpret_cast<const __m128i*>(&x_elements[x_block_base + t]));
                        __m256 low, high;
                        bfp::PackedE4M3::fp8_to_fp32_Packed(xraw, &high, &low);

                        // scale + bias
                        low = _mm256_fmadd_ps(low, scalexVec, biasxVec);
                        high = _mm256_fmadd_ps(high, scalexVec, biasxVec);

                        elementx[idx] = low;
                        elementx[idx + 1] = high;
                    }

                    for (std::size_t r = 0; r < BlockSize; ++r)
                    {
                        __m256 sumHigh = _mm256_setzero_ps();
                        __m256 sumLow = _mm256_setzero_ps();

#pragma omp unroll
                        for (std::size_t c = 0, idx = 0; c < BlockSize; c += 16, idx += 2)
                        {
                            const std::size_t A_idx = A_block_base + r * BlockSize + c;
                            __m128i Araw = _mm_load_si128(reinterpret_cast<const __m128i*>(&A_elements[A_idx]));
                            __m256 lowA, highA;
                            bfp::PackedE4M3::fp8_to_fp32_Packed(Araw, &highA, &lowA);

                            // Apply scale + bias for A
                            lowA = _mm256_fmadd_ps(lowA, scaleAVec, biasAVec);
                            sumLow = _mm256_fmadd_ps(lowA, elementx[idx], sumLow);

                            highA = _mm256_fmadd_ps(highA, scaleAVec, biasAVec);
                            sumHigh = _mm256_fmadd_ps(highA, elementx[idx + 1], sumHigh);
                        }
                        sumLow = _mm256_add_ps(sumLow, sumHigh);
                        float sum = bfp::PackedE4M3::hsum256PsFast(sumLow);

                        result[r] += sum;
                    }

                    // one block of the result is now done
                }

                // TODO: change to use requantization kernel

                // requantisation Dummy

                y_biases[row_block] = x_biases[row_block];
                y_scales[row_block] = x_scales[row_block];
#pragma omp unroll partial(16)
                for (std::size_t r = 0; r < BlockSize; ++r)
                {
                    y_elements[row_start + r] = (result[r] - y_elements[row_start + r]) / x_scales[row_block];
                }

                //                 float min_val = result[0];
                //                 float max_val = result[0];
                //                 for (std::size_t j = 0; j < BlockSize; ++j)
                //                 {
                //                     float v = result[j];
                //                     if (v < min_val)
                //                         min_val = v;
                //                     if (v > max_val)
                //                         max_val = v;
                //                 }

                //                 float t = 0.5f * (max_val + min_val);

                //                 float s = 0.f;
                //                 for (std::size_t j = 0; j < BlockSize; ++j)
                //                 {
                //                     float abs_dev = fabsf(result[j] - t);
                //                     if (abs_dev > s) [[unlikely]]
                //                         s = abs_dev;
                //                 }

                //                 s /= 8; // TODO: in normal quantization, perhaps rescale according to that;

                //                 if (s == 0.f) [[unlikely]]
                //                 {
                //                     y_biases[row_block] = t;
                //                     y_scales[row_block] = 1.f;
                //                     for (std::size_t j = 0; j < BlockSize; ++j)
                //                         y_elements[row_start + j] = static_cast<Float8_E4M3>(0);
                //                     continue;
                //                 }

                //                 y_biases[row_block] = t;
                //                 y_scales[row_block] = s;
                // #pragma omp unroll partial(16)
                //                 for (std::size_t j = 0; j < BlockSize; ++j)
                //                 {
                //                     y_elements[row_start + j] =
                //                         static_cast<Float8_E4M3>(roundf((result[j] - t) / s));
                //                 }
                // end requantization
            }
#else
            assert(false && "Vectorised requires AVX2");
#endif // __AVX2__
        }

        // ----------------------
        // GEMM not supported
        // ----------------------
        virtual void gemm(KernelMatOp transa, KernelMatOp transb,
                          std::size_t m, std::size_t n, std::size_t k,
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
            assert(false && "GEMM not supported in manual kernel");
        }
    };

} // namespace bfp::kernel
