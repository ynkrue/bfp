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
#endif                 //__AVX2__
#include <xmmintrin.h> // or immintrin.h for _mm_prefetch

namespace bfp::kernel
{

    template<int BlockSize>
    class ManualKernelFloat8_Vectorised : public KernelBaseBlock<BlockSize, Float8_E4M3, float, float>
    {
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

        virtual void axpy(int n,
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

        virtual void swap(int n,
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

        virtual void scale2D(int m, int n,
                             const float* __restrict__ alpha,
                             Float8_E4M3* __restrict__ x_elements,
                             float* __restrict__ x_scales,
                             float* __restrict__ x_biases,
                             int incx) override
        {
            // TODO
        }

        virtual void axpy2D(int m, int n,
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

        virtual void copy2D(int m, int n,
                            const Float8_E4M3* __restrict__ x_elements,
                            const float* __restrict__ x_scales,
                            const float* __restrict__ x_biases, int incx,
                            Float8_E4M3* __restrict__ y_elements,
                            float* __restrict__ y_scales,
                            float* __restrict__ y_biases, int incy) override
        {
            int size = m * n;
            std::copy_n(x_elements, size, y_elements);
            std::copy_n(x_scales, size / BlockSize / BlockSize, y_scales);
            std::copy_n(x_biases, size / BlockSize / BlockSize, y_biases);
        }

        virtual void swap2D(int m, int n,
                            Float8_E4M3* __restrict__ x_elements,
                            float* __restrict__ x_scales,
                            float* __restrict__ x_biases, int incx,
                            Float8_E4M3* __restrict__ y_elements,
                            float* __restrict__ y_scales,
                            float* __restrict__ y_biases, int incy) override
        {
            // TODO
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

                    bfp::PackedE4M3::fp8_to_fp32_Packed(xVal, &xHigh, &xLow);
                    bfp::PackedE4M3::fp8_to_fp32_Packed(yVal, &yHigh, &yLow);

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

            const unsigned blocks_dim_n = n / BlockSize; // How many blocks are stored above each other in dimension n (for x)
            const unsigned blocks_dim_m = m / BlockSize; // How many blocks are stored above each other in each col of A;
            const unsigned block_elems = BlockSize * BlockSize;

#pragma omp parallel for schedule(static) proc_bind(spread)
            for (unsigned row_block = 0; row_block < blocks_dim_m; ++row_block)
            {
                // output block range (rows)
                const unsigned row_start = row_block * BlockSize;
                alignas(32) float result[BlockSize];

#pragma omp unroll partial(16)
                for (unsigned j = 0; j < BlockSize; ++j)
                    result[j] = 0.0f; // TODO: Instead Initalise result with values from y to get general MatVec mul;

                for (unsigned col_block = 0; col_block < blocks_dim_n; ++col_block)
                {
                    const unsigned A_block_index = row_block * blocks_dim_n + col_block; // Block in row major
                    const unsigned A_block_base = A_block_index * block_elems;
                    const unsigned x_block_base = col_block * BlockSize;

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
                    for (unsigned t = 0, idx = 0; t < BlockSize; t += 16, idx += 2)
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

                    for (unsigned r = 0; r < BlockSize; ++r)
                    {
                        __m256 sumHigh = _mm256_setzero_ps();
                        __m256 sumLow = _mm256_setzero_ps();

#pragma omp unroll(16)
                        for (unsigned c = 0, idx = 0; c < BlockSize; c += 16, idx += 2)
                        {
                            const unsigned A_idx = A_block_base + r * BlockSize + c;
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
                for (unsigned r = 0; r < BlockSize; ++r)
                {
                    y_elements[row_start + r] = (result[r] - y_elements[row_start + r]) / x_scales[row_block];
                }

                //                 float min_val = result[0];
                //                 float max_val = result[0];
                //                 for (int j = 0; j < BlockSize; ++j)
                //                 {
                //                     float v = result[j];
                //                     if (v < min_val)
                //                         min_val = v;
                //                     if (v > max_val)
                //                         max_val = v;
                //                 }

                //                 float t = 0.5f * (max_val + min_val);

                //                 float s = 0.f;
                //                 for (int j = 0; j < BlockSize; ++j)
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
                //                     for (int j = 0; j < BlockSize; ++j)
                //                         y_elements[row_start + j] = static_cast<Float8_E4M3>(0);
                //                     continue;
                //                 }

                //                 y_biases[row_block] = t;
                //                 y_scales[row_block] = s;
                // #pragma omp unroll partial(16)
                //                 for (int j = 0; j < BlockSize; ++j)
                //                 {
                //                     y_elements[row_start + j] =
                //                         static_cast<Float8_E4M3>(roundf((result[j] - t) / s));
                //                 }
                // end requantization
            }

#endif // __AVX2__
        }

        // ----------------------
        // GEMM not supported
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
            assert(false && "GEMM not supported in manual kernel");
        }
    };

} // namespace bfp::kernel
