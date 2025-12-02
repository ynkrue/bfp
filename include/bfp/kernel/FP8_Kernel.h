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
    class KernelFloat8 : public KernelBaseBlock<BlockSize, Float8_E4M3, float, float>
    {
    public:
        // ----------------------
        // Level 1: Vector ops
        // ----------------------
        void scale(std::size_t n,
                           const float* __restrict__ alpha,
                           Float8_E4M3* __restrict__ x_elements_param,
                           float* __restrict__ x_scales_param,
                           float* __restrict__ x_biases_param,
                           int incx) final override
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

        void axpy(std::size_t n,
                          const float* __restrict__ alpha,
                          const Float8_E4M3* __restrict__ x_elements_param,
                          const float* __restrict__ x_scales_param,
                          const float* __restrict__ x_biases_param, int incx,
                          Float8_E4M3* __restrict__ y_elements_param,
                          float* __restrict__ y_scales_param,
                          float* __restrict__ y_biases_param, int incy) final override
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

        void copy(std::size_t n,
                          const Float8_E4M3* __restrict__ x_elements_param,
                          const float* __restrict__ x_scales_param,
                          const float* __restrict__ x_biases_param, int incx,
                          Float8_E4M3* __restrict__ y_elements_param,
                          float* __restrict__ y_scales_param,
                          float* __restrict__ y_biases_param, int incy) final override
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

        void swap(std::size_t n,
                          Float8_E4M3* __restrict__ x_elements_param,
                          float* __restrict__ x_scales_param,
                          float* __restrict__ x_biases_param, int incx,
                          Float8_E4M3* __restrict__ y_elements_param,
                          float* __restrict__ y_scales_param,
                          float* __restrict__ y_biases_param, int incy) final override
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

        void scale2D(std::size_t m, std::size_t n,
                             const float* __restrict__ alpha,
                             Float8_E4M3* __restrict__ x_elements,
                             float* __restrict__ x_scales,
                             float* __restrict__ x_biases,
                             int incx) final override
        {
            // TODO
        }

        void axpy2D(std::size_t m, std::size_t n,
                            const float* __restrict__ alpha,
                            const Float8_E4M3* __restrict__ x_elements,
                            const float* __restrict__ x_scales,
                            const float* __restrict__ x_biases, int incx,
                            Float8_E4M3* __restrict__ y_elements,
                            float* __restrict__ y_scales,
                            float* __restrict__ y_biases, int incy) final override
        {
            // TODO
        }

        void copy2D(std::size_t m, std::size_t n,
                            const Float8_E4M3* __restrict__ x_elements,
                            const float* __restrict__ x_scales,
                            const float* __restrict__ x_biases, int incx,
                            Float8_E4M3* __restrict__ y_elements,
                            float* __restrict__ y_scales,
                            float* __restrict__ y_biases, int incy) final override
        {
            std::size_t size = m * n;
            std::copy_n(x_elements, size, y_elements);
            std::copy_n(x_scales, size / BlockSize / BlockSize, y_scales);
            std::copy_n(x_biases, size / BlockSize / BlockSize, y_biases);
        }

        void swap2D(std::size_t m, std::size_t n,
                            Float8_E4M3* __restrict__ x_elements,
                            float* __restrict__ x_scales,
                            float* __restrict__ x_biases, int incx,
                            Float8_E4M3* __restrict__ y_elements,
                            float* __restrict__ y_scales,
                            float* __restrict__ y_biases, int incy) final override
        {
            // TODO
        }
    };
} // namespace bfp::kernel
