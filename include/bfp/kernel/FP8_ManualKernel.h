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

        // Small quantization helper, TODO: delete and change to actual quantization
        constexpr inline void quantize_block_max_abs_bias(
            const float* __restrict__ input,
            Float8_E4M3* __restrict__ out_elements,
            float& scale,
            float& bias) noexcept
        {
            float min_val = input[0], max_val = input[0];
            for (int j = 0; j < BlockSize; ++j)
            {
                min_val = std::min(min_val, input[j]);
                max_val = std::max(max_val, input[j]);
            }

            bias = 0.5f * (max_val + min_val);
            float s = 0.f;
            for (int j = 0; j < BlockSize; ++j)
            {
                s = std::max(s, fabs(input[j] - bias));
            }

            scale = (s == 0.0f) ? 1.0f : s / 8;
            const float inv_scale = 1.0f / scale;
            for (int j = 0; j < BlockSize; ++j)
            {
                out_elements[j] = static_cast<Float8_E4M3>(std::nearbyint((input[j] - bias) * inv_scale));
            }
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
                std::assume_aligned<32>(A_elements_param);
            const float* __restrict__ A_scales =
                std::assume_aligned<32>(A_scales_param);
            const float* __restrict__ A_biases =
                std::assume_aligned<32>(A_biases_param);
            const Float8_E4M3* __restrict__ B_elements =
                std::assume_aligned<32>(B_elements_param);
            const float* __restrict__ B_scales =
                std::assume_aligned<32>(B_scales_param);
            const float* __restrict__ B_biases =
                std::assume_aligned<32>(B_biases_param);
            Float8_E4M3* __restrict__ C_elements =
                std::assume_aligned<32>(C_elements_param);
            float* __restrict__ C_scales =
                std::assume_aligned<32>(C_scales_param);
            float* __restrict__ C_biases =
                std::assume_aligned<32>(C_biases_param);

            // TODO: Not implmeneted yet

            // TODO: also optimize for when BlockSize is small, especially false sharing between y_elements

            constexpr unsigned MICRO_BLOCK_COLS = 64;
            constexpr unsigned MACRO_BLOCK_ROWS = 128; // Rows of A at the same time
            constexpr unsigned MACRO_BLOCK_COLS = 128; // Rows of B at the same time

            constexpr unsigned prefetch_distance = 4;

            assert(BlockSize % 16 == 0 &&
                   "ManualKernelFloat8::dot() requires BlockSize to be a multiple of 16.");

            assert(MICRO_BLOCK_COLS % 16 == 0 &&
                   "ManualKernelFloat8::dot() requires MICRO_BLOCK_COLS to be a multiple of 16.");

            const unsigned tiles_dim_n = n / MICRO_BLOCK_COLS; // How many tiles out of collums of B are necessary to fully calcualte the reult

            const unsigned blocks_dim_k = k / BlockSize;             // How many blocks are stored above each other in each col of B;
            const unsigned blocks_dim_m = m / BlockSize;             // How many blocks are stored above each other in each col of A;
            const unsigned macro_tiles_dim_m = m / MACRO_BLOCK_ROWS; // How many tiles out of collums of B are necessary to fully calcualte the reult
            const unsigned macro_tiles_dim_n = n / MACRO_BLOCK_COLS; // How many tiles out of collums of B are necessary to fully calcualte the reult

#ifdef __AVX2__
            const __m256i perm[8] = {
                _mm256_set1_epi32(0),
                _mm256_set1_epi32(1),
                _mm256_set1_epi32(2),
                _mm256_set1_epi32(3),
                _mm256_set1_epi32(4),
                _mm256_set1_epi32(5),
                _mm256_set1_epi32(6),
                _mm256_set1_epi32(7)};
#endif // __AVX2__

#pragma omp parallel
            {
                float* result = static_cast<float*>(std::aligned_alloc(32, MACRO_BLOCK_ROWS * MACRO_BLOCK_COLS * sizeof(float))); // each thread has its own temporary storage for the result
                float* dotAbi = static_cast<float*>(std::aligned_alloc(32, BlockSize * MICRO_BLOCK_COLS * sizeof(float)));        // each thread has its own temporary storage for the result, holding A*B_elements[:,i] in its i-th collum
                alignas(32) float sumA[BlockSize];                                                                                // each thread has its own temporary storage for holding the sum over j of of A[i,j] in its j'th enthry

                // TODO: Use ifs to not use macro tiling if matrix small
                // TODO: Prefetch

#pragma omp for schedule(static)
                for (unsigned row_macro_tile = 0; row_macro_tile < m; row_macro_tile += MACRO_BLOCK_ROWS)
                {
                    for (unsigned col_macro_tile = 0; col_macro_tile < n; col_macro_tile += MACRO_BLOCK_COLS)
                    {

#pragma omp unroll partial(16)
                        for (unsigned i = 0; i < MACRO_BLOCK_ROWS * MACRO_BLOCK_COLS; ++i)
                        {

                            result[i] = 0.0f; // TODO: Instead Initalise result with values from C to get general MatMat mul;
                        }

                        for (unsigned row_block = 0; row_block < MACRO_BLOCK_ROWS; row_block += BlockSize)
                        {

                            const unsigned row_start = row_macro_tile + row_block;

                            for (unsigned col_tile = 0; col_tile < MACRO_BLOCK_COLS; col_tile += MICRO_BLOCK_COLS)
                            {
                                const unsigned B_tile_base = (col_tile + col_macro_tile) * k;

                                for (unsigned k_block = 0; k_block < blocks_dim_k; ++k_block)
                                {

                                    const unsigned k_start = k_block * BlockSize;

                                    // Initalise accumulators to 0
#pragma omp unroll partial(16)
                                    for (unsigned r = 0; r < BlockSize; ++r)
                                    {
                                        sumA[r] = 0.0f;
                                    }
#pragma omp unroll partial(16)
                                    for (unsigned i = 0; i < BlockSize * MICRO_BLOCK_COLS; ++i)
                                    {

                                        dotAbi[i] = 0.0f;
                                    }

                                    for (unsigned c = 0; c < BlockSize; ++c)
                                    {

#ifdef __AVX2__
                                        const unsigned kcol = c + k_start;

                                        alignas(32) Float8_E4M3 elementB_raw[MICRO_BLOCK_COLS];
                                        alignas(32) float elementB[MICRO_BLOCK_COLS];

#pragma omp unroll partial(16)
                                        for (unsigned t = 0; t < MICRO_BLOCK_COLS; ++t)
                                        {
                                            if (t + prefetch_distance < MICRO_BLOCK_COLS)
                                                _mm_prefetch((const char*)&B_elements[kcol + B_tile_base + k * (t + prefetch_distance)], _MM_HINT_T0);

                                            elementB_raw[t] = B_elements[kcol + B_tile_base + k * t];
                                        }

#pragma omp unroll
                                        for (unsigned t = 0; t < MICRO_BLOCK_COLS; t += 16)
                                        {
                                            __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&elementB_raw[t]));

                                            __m256 decodedLow, decodedHigh;
                                            bfp::PackedE4M3::fp8_to_fp32_Packed(raw16, &decodedHigh, &decodedLow);

                                            _mm256_store_ps(&elementB[t], decodedLow);      // first 8 floats
                                            _mm256_store_ps(&elementB[t + 8], decodedHigh); // second 8 floats
                                        }

                                        const unsigned A_block_base = kcol * m + row_start;
                                        const unsigned A_block_index = A_block_base / BlockSize; // Index of scale and bias

                                        const float scaleA = A_scales[A_block_index];
                                        const float biasA = A_biases[A_block_index];

                                        // Fetch Block, stating that A_elements will never be read again
                                        _mm_prefetch((const char*)&A_elements[A_block_base], _MM_HINT_T0);
                                        _mm_prefetch((const char*)&A_elements[A_block_base + 64], _MM_HINT_T0);

                                        // Scalar decode of A and accumulation into sumA and dotAbi
                                        for (unsigned r = 0; r < BlockSize; r += 16)
                                        {
                                            __m128i aRaw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(A_elements + A_block_base + r));
                                            __m256 aHigh, aLow;
                                            bfp::PackedE4M3::fp8_to_fp32_Packed(aRaw, &aHigh, &aLow);

                                            // aHigh and aLow now have vector of A_elements in float32

                                            __m256 scaleAv = _mm256_set1_ps(scaleA);
                                            __m256 biasAv = _mm256_set1_ps(biasA);
                                            __m256 v0 = _mm256_fmadd_ps(aLow, scaleAv, biasAv);
                                            __m256 v1 = _mm256_fmadd_ps(aHigh, scaleAv, biasAv);

                                            // v0 and v1 now have valueA = elementA*scaleA + biasA

                                            // update sumA[r..r+15]
                                            __m256 sum0 = _mm256_loadu_ps(&sumA[r]);
                                            __m256 sum1 = _mm256_loadu_ps(&sumA[r + 8]);
                                            sum0 = _mm256_add_ps(sum0, v0);
                                            sum1 = _mm256_add_ps(sum1, v1);
                                            _mm256_storeu_ps(&sumA[r], sum0);
                                            _mm256_storeu_ps(&sumA[r + 8], sum1);

#pragma omp unroll partial(4)
                                            for (unsigned t = 0; t < MICRO_BLOCK_COLS; t += 8)
                                            {
                                                __m256 Bchunk = _mm256_loadu_ps(&elementB[t]); // raw B floats

                                                // for each part A[i] of A = [A0, A1, A2, ...], do the following:
                                                // broadcast to a_bcast = [Ai, Ai, Ai, ...]
                                                // calculate a_bcast.cwise_mult*B_elements
                                                // save to to correct place at result

#pragma omp unroll
                                                for (int lane = 0; lane < 8; ++lane)
                                                {
                                                    __m256 a_bcast = _mm256_permutevar8x32_ps(v0, perm[lane]);
                                                    float* dst = &dotAbi[(r + lane) * MICRO_BLOCK_COLS + t];
                                                    __m256 cur = _mm256_loadu_ps(dst);
                                                    cur = _mm256_fmadd_ps(a_bcast, Bchunk, cur); // still one fmadd per row-per-chunk
                                                    _mm256_storeu_ps(dst, cur);
                                                }

#pragma omp unroll
                                                for (int lane = 0; lane < 8; ++lane)
                                                {
                                                    __m256 a_bcast = _mm256_permutevar8x32_ps(v0, perm[lane]);
                                                    float* dst = &dotAbi[(r + 8 + lane) * MICRO_BLOCK_COLS + t];
                                                    __m256 cur = _mm256_loadu_ps(dst);
                                                    cur = _mm256_fmadd_ps(a_bcast, Bchunk, cur);
                                                    _mm256_storeu_ps(dst, cur);
                                                }
                                            }
                                        }
#else // no __AVX2__
                                        const unsigned kcol = c + k_start;

                                        alignas(32) float elementB[MICRO_BLOCK_COLS];

#pragma omp unroll partial(16)
                                        for (unsigned t = 0; t < MICRO_BLOCK_COLS; ++t)
                                        {
                                            if (t + prefetch_distance < MICRO_BLOCK_COLS)
                                                _mm_prefetch((const char*)&B_elements[kcol + B_tile_base + k * (t + prefetch_distance)], _MM_HINT_T0);
                                            elementB[t] = B_elements[kcol + B_tile_base + k * t];
                                        }

                                        const unsigned A_block_base = kcol * m + row_start;
                                        const unsigned A_block_index = A_block_base / BlockSize; // Index of scale and bias

                                        const float scaleA = A_scales[A_block_index];
                                        const float biasA = A_biases[A_block_index];

                                        // Fetch Block, stating that A_elements will never be read again
                                        _mm_prefetch((const char*)&A_elements[A_block_base], _MM_HINT_NTA);
                                        _mm_prefetch((const char*)&A_elements[A_block_base + 64], _MM_HINT_NTA);

                                        for (unsigned r = 0; r < BlockSize; ++r)
                                        {
                                            const unsigned A_idx = A_block_base + r; // column-major within block
                                            const float elementA = static_cast<float>(A_elements[A_idx]);
                                            const float valueA = elementA * scaleA + biasA;
                                            sumA[r] += valueA;
#pragma omp unroll
                                            for (unsigned t = 0; t < MICRO_BLOCK_COLS; ++t)
                                            {
                                                dotAbi[r * MICRO_BLOCK_COLS + t] += valueA * elementB[t]; // dotAbi is row major
                                            }
                                        }
#endif //__AVX2__
                                    }

                                    // Copy data over and transpose back to collum Major
                                    for (unsigned t = 0; t < MICRO_BLOCK_COLS; ++t)
                                    {
                                        const unsigned result_col_major_index = (col_tile + t) * MACRO_BLOCK_ROWS + row_block;

                                        const unsigned B_tile_index_base = (col_tile + col_macro_tile + t) * blocks_dim_k + k_block;
                                        const float scaleB = static_cast<float>(B_scales[B_tile_index_base]);
                                        const float biasB = static_cast<float>(B_biases[B_tile_index_base]);

#pragma omp unroll
                                        for (unsigned r = 0; r < BlockSize; ++r)
                                        {
                                            // result in collum major, dotAbi in row major
                                            result[r + result_col_major_index] += biasB * sumA[r];
                                            result[r + result_col_major_index] += scaleB * dotAbi[r * MICRO_BLOCK_COLS + t];
                                        }
                                    }
                                    // one Block as part of the result is now done
                                }
                                // Result now contains A[B,:]*B[:,C], saved in collum major

                                // TODO: change to use requantization kernel.

                                // requantisation
                                const unsigned base_offset = col_macro_tile * m + row_macro_tile;
                                const unsigned base_block_index = base_offset / BlockSize;
                                for (unsigned c = 0; c < MACRO_BLOCK_COLS; ++c)
                                {
#pragma omp unroll
                                    for (unsigned r = 0; r < MACRO_BLOCK_ROWS / BlockSize; ++r)
                                    {
                                        quantize_block_max_abs_bias(
                                            result + c * MACRO_BLOCK_ROWS + r * BlockSize,
                                            C_elements + base_offset + c * m + r * BlockSize,
                                            C_scales[base_block_index + c * blocks_dim_m + r],
                                            C_biases[base_block_index + c * blocks_dim_m + r]);
                                        // end requantization
                                    }
                                }
                            }
                        }
                    }
                }
                std::free(result);
                std::free(dotAbi);
            }
        }

        // ----------------------
        // GEMV
        // ----------------------
        virtual void
        gemv(KernelMatOp trans,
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

                    float scalex = static_cast<float>(x_scales[col_block]);
                    float biasx = static_cast<float>(x_biases[col_block]);
                    alignas(32) float elementx[BlockSize]; // TODO: save elementx as vector of _mm256

                    // cast elements of x once
#ifdef __AVX2__
#pragma omp unroll
                    for (unsigned t = 0; t < BlockSize; t += 16)
                    {
                        _m256 decodedLow, decodedHigh;
                        bfp::PackedE4M3::fp8_to_fp32_Packed(&x_elements[x_block_base + t], &decodedHigh, &decodedLow);

                        _mm256_store_ps(&elementx[t], decodedLow);
                        _mm256_store_ps(&elementx[t + 8], decodedHigh);
                    }

#else // no __AVX2__
#pragma omp unroll
                    for (unsigned t = 0; t < BlockSize; ++t)
                    {
                        elementx[t] = static_cast<float>(x_elements[x_block_base + t]);
                    }

                    alignas(32) float sumA[BlockSize];  // Sum of A (A dequantizised (A_el*A_sc+A_bi))
                    alignas(32) float dotAx[BlockSize]; // Sum of A*x (A dequantizised, x unscaled and unbiased  (A_el*A_sc+A_bi)*x_el)

#endif // __AVX2__

#pragma omp unroll partial(16)
                    for (unsigned r = 0; r < BlockSize; ++r)
                    {
                        sumA[r] = 0.0f;
                        dotAx[r] = 0.0f;
                    }

                    // TODO: vectorise element A as well

                    for (unsigned r = 0; r < BlockSize; ++r)
                    {
#pragma omp unroll partial(16)
                        for (unsigned c = 0; c < BlockSize; ++c)
                        {
                            const unsigned A_idx = A_block_base + r * BlockSize + c; // row-major within block
                            const float elementA = static_cast<float>(A_elements[A_idx]);
                            const float valueA = elementA * scaleA + biasA;
                            sumA[r] += valueA;
                            dotAx[r] += valueA * elementx[c];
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
