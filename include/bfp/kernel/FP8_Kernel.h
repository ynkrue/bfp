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
                x_biases[i] *= *alpha;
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

            const std::size_t blocks = n / BlockSize;
            for (std::size_t b = 0; b < blocks; ++b)
            {
                const std::size_t base = b * BlockSize;
                const float scale_x = x_scales[b];
                const float bias_x = x_biases[b];
                const float scale_y = y_scales[b];
                const float bias_y = y_biases[b];
                const float new_bias = bias_y + (*alpha) * bias_x;
                y_biases[b] = new_bias;

                for (std::size_t j = 0; j < BlockSize; ++j)
                {
                    const std::size_t idx = base + j;
                    const float x_val = static_cast<float>(x_elements[idx]) * scale_x + bias_x;
                    const float y_val = static_cast<float>(y_elements[idx]) * scale_y + bias_y;
                    const float updated = y_val + (*alpha) * x_val;
                    const float normalized = (updated - new_bias) / scale_y;
                    y_elements[idx] = static_cast<Float8_E4M3>(normalized);
                }
            }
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

            const std::size_t blocks = n / BlockSize;
            for (std::size_t b = 0; b < blocks; ++b)
            {
                std::swap(x_scales[b], y_scales[b]);
                std::swap(x_biases[b], y_biases[b]);
                const std::size_t base = b * BlockSize;
                for (std::size_t j = 0; j < BlockSize; ++j)
                {
                    std::swap(x_elements[base + j], y_elements[base + j]);
                }
            }
        }

        void scale2D(std::size_t m, std::size_t n,
                             const float* __restrict__ alpha,
                             Float8_E4M3* __restrict__ x_elements,
                             float* __restrict__ x_scales,
                             float* __restrict__ x_biases,
                             int incx) final override
        {
            (void)incx;
            const std::size_t total = m * n;
            if (total == 0)
                return;
            scale(total, alpha, x_elements, x_scales, x_biases, 1);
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
            (void)incx;
            (void)incy;
            const std::size_t total = m * n;
            if (total == 0)
                return;
            axpy(total,
                 alpha,
                 x_elements,
                 x_scales,
                 x_biases,
                 1,
                 y_elements,
                 y_scales,
                 y_biases,
                 1);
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
            std::copy_n(x_scales, size / BlockSize, y_scales);
            std::copy_n(x_biases, size / BlockSize, y_biases);
        }

        void swap2D(std::size_t m, std::size_t n,
                            Float8_E4M3* __restrict__ x_elements,
                            float* __restrict__ x_scales,
                            float* __restrict__ x_biases, int incx,
                            Float8_E4M3* __restrict__ y_elements,
                            float* __restrict__ y_scales,
                            float* __restrict__ y_biases, int incy) final override
        {
            // TODO: Not implemented yet
        }
    };
} // namespace bfp::kernel
