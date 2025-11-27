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
#endif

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

                float blockResult = 0.0f;

#ifdef __AVX2__
                __m256 resultVec1 = _mm256_setzero_ps();
                __m256 resultVec2 = _mm256_setzero_ps();
                __m256 aHigh, aLow, bHigh, bLow;
                const __m128i* x_el = reinterpret_cast<const __m128i*>(&x_elements[start]);
                const __m128i* y_el = reinterpret_cast<const __m128i*>(&y_elements[start]);

                for (std::size_t j = 0; j < BlockSize / 16; ++j)
                {
                    __m128i aVal = _mm_load_si128(&x_el[j]);
                    __m128i bVal = _mm_load_si128(&y_el[j]);

                    bfp::PackedE4M3::fp8_to_fp32(aVal, &aHigh, &aLow);
                    bfp::PackedE4M3::fp8_to_fp32(bVal, &bHigh, &bLow);

                    resultVec1 = _mm256_fmadd_ps(aHigh, bHigh, resultVec1);
                    resultVec2 = _mm256_fmadd_ps(aLow, bLow, resultVec2);
                }
                __m256 resultVec = _mm256_add_ps(resultVec1, resultVec2);
                blockResult = bfp::PackedE4M3::hsum256PsFast(resultVec);
#else // no __AVX2__
#pragma omp unroll partial(16)
                for (std::size_t j = start; j < end; ++j)
                {
                    blockResult += static_cast<float>(x_elements[j]) * static_cast<float>(y_elements[j]);
                }
#endif //__AVX2__

                res += blockResult * scaleA * scaleB;
                res += (end - start) * biasA * biasB;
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
            // TODO: Not implmeneted yet
        }
    };

} // namespace bfp::kernel
