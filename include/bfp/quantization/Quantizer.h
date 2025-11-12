#pragma once

#include <omp.h>

#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/Types.h"

#include "bfp/storage/BlockView.h"
#include "math.h"

#include <span>

#if defined(__GNUC__) || defined(__clang__)
#  define BFP_RESTRICT __restrict__
#elif defined(_MSC_VER)
#  define BFP_RESTRICT __restrict
#else
#  define BFP_RESTRICT
#endif

#ifdef __AVX2__
  #define BFP_AVX2 1
#endif

#define BFP_OMP 1

#ifdef BFP_AVX2
#include <immintrin.h>
#endif

// TODO: quantized that exceed should be clamped, must support round to even

namespace bfp::quantization
{
    struct QuantParams
    {
        bfp::scalar::scale_t scale = 1.0F;
        bfp::scalar::bias_t bias = 0.0F;
    };

    enum QuantPolicy
    {
      MaxAbs,
      L2Norm,
    };

    enum ReQuantPolicy
    {
      Never,
      Hybrid, // ?
      /* TODO */

    };

    template<QuantPolicy Policy>
    struct Quantizer {
      public:
      template<int BlockSize>
      static constexpr inline void quantize_f32_scale(
          float *BFP_RESTRICT input, 
          Float8_E4M3 *BFP_RESTRICT out_elements, 
          float *BFP_RESTRICT out_scales) noexcept 
      {
        assert(false);
      }

      template<int BlockSize>
      static constexpr inline void quantize_f32_scale_bias(
          float *BFP_RESTRICT input,
          Float8_E4M3 *BFP_RESTRICT out_elements,
          float *BFP_RESTRICT out_scales,
          float *BFP_RESTRICT out_biases) noexcept 
      {
        assert(false);
      }
    };

    // Helper function for max-abs scaling per block
    template<int BlockSize>
    constexpr inline void quantize_block_max_abs(
        const float *BFP_RESTRICT input,
        Float8_E4M3 *BFP_RESTRICT out_elements,
        float &scale) noexcept
    {
        float s = 0.f;
        for (int j = 0; j < BlockSize; ++j) {
            s = std::max(s, fabs(input[j]));
        }
        scale = (s == 0.0f) ? 1.0f : s;

        const float inv_scale = 1.0f / scale;
        for (int j = 0; j < BlockSize; ++j) {
            out_elements[j] = static_cast<Float8_E4M3>(std::nearbyint(input[j] * inv_scale));
        }
    }


    // Helper function for max-abs scaling with bias per block
    template<int BlockSize>
    constexpr inline void quantize_block_max_abs_bias(
        const float *BFP_RESTRICT input,
        Float8_E4M3 *BFP_RESTRICT out_elements,
        float &scale,
        float &bias) noexcept
    {
        float min_val = input[0], max_val = input[0];
        for (int j = 0; j < BlockSize; ++j) {
            min_val = std::min(min_val, input[j]);
            max_val = std::max(max_val, input[j]);
        }

        bias = 0.5f * (max_val + min_val);
        float s = 0.f;
        for (int j = 0; j < BlockSize; ++j) {
            s = std::max(s, fabs(input[j] - bias));
        }

        scale = (s == 0.0f) ? 1.0f : s;
        const float inv_scale = 1.0f / scale;
        for (int j = 0; j < BlockSize; ++j) {
            out_elements[j] = static_cast<Float8_E4M3>(std::nearbyint((input[j] - bias) * inv_scale));
        }
    }

#ifdef BFP_AVX2

    // Utility function to find the maximum element in an AVX2 vector
    inline float _mm256_max_elem(__m256 m0) {
        __m256 y = _mm256_permute2f128_ps(m0, m0, 1);
        __m256 m1 = _mm256_max_ps(m0, y);
        __m256 m2 = _mm256_permute_ps(m1, 0b11101110);
        __m256 m3 = _mm256_max_ps(m1, m2);
        __m256 m4 = _mm256_permute_ps(m3, 0b10110001);
        __m256 m = _mm256_max_ps(m3, m4);
        return _mm_cvtss_f32(_mm256_castps256_ps128(m));
    }

    // Utility function to find the minimum element in an AVX2 vector
    inline float _mm256_min_elem(__m256 m0) {
        __m256 y = _mm256_permute2f128_ps(m0, m0, 1);
        __m256 m1 = _mm256_min_ps(m0, y);
        __m256 m2 = _mm256_permute_ps(m1, 0b11101110);
        __m256 m3 = _mm256_min_ps(m1, m2);
        __m256 m4 = _mm256_permute_ps(m3, 0b10110001);
        __m256 m = _mm256_min_ps(m3, m4);
        return _mm_cvtss_f32(_mm256_castps256_ps128(m));
    }

    // Alternative implementation for max-abs scaling using AVX2
    template<int BlockSize>
    constexpr inline void quantize_block_max_abs_avx2(
        const float *BFP_RESTRICT input,
        Float8_E4M3 *BFP_RESTRICT out_elements,
        float &scale) noexcept
    {
        if constexpr (BlockSize % 8 != 0 || BlockSize < 8) {
          quantize_block_max_abs<BlockSize>(input, out_elements, scale);
          return;
        }

        __m256 max_vals = _mm256_setzero_ps();
        for (int j = 0; j < BlockSize; j += 8) {
            __m256 elems = _mm256_load_ps(input + j);
            max_vals = _mm256_max_ps(max_vals, _mm256_andnot_ps(_mm256_set1_ps(-0.0f), elems));
        }

        scale = _mm256_max_elem(max_vals);
        scale = (scale == 0.0f) ? 1.0f : scale;
        const float inv_scale = 1.0f / scale;
        __m256 inv_scale_vec = _mm256_set1_ps(inv_scale);
        alignas(32) float quantized_arr[8];

        for (int j = 0; j < BlockSize; j += 8) {
            __m256 elems = _mm256_load_ps(input + j);
            __m256 quantized = _mm256_round_ps(_mm256_mul_ps(elems, inv_scale_vec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_store_ps(quantized_arr, quantized);

            for (int k = 0; k < 8; ++k) {
                out_elements[j + k] = static_cast<Float8_E4M3>(quantized_arr[k]);
            }
        }
    }

    // Alternative implementation for max-abs scaling with bias using AVX2
    template<int BlockSize>
    constexpr inline void quantize_block_max_abs_bias_avx2(
        const float *BFP_RESTRICT input,
        Float8_E4M3 *BFP_RESTRICT out_elements,
        float &scale,
        float &bias) noexcept
    {
        if constexpr (BlockSize % 8 != 0 || BlockSize < 8) {
          quantize_block_max_abs_bias<BlockSize>(input, out_elements, scale, bias);
          return;
        }

        __m256 min_vals = _mm256_set1_ps(FLT_MAX);
        __m256 max_vals = _mm256_set1_ps(-FLT_MAX);

        for (int j = 0; j < BlockSize; j += 8) {
            __m256 elems = _mm256_load_ps(input + j);
            min_vals = _mm256_min_ps(min_vals, elems);
            max_vals = _mm256_max_ps(max_vals, elems);
        }

        float min_val = _mm256_min_elem(min_vals);
        float max_val = _mm256_max_elem(max_vals);

        bias = 0.5f * (max_val + min_val);
        scale = max_val - bias;
        scale = (scale == 0.0f) ? 1.0f : scale;
        const float inv_scale = 1.0f / scale;

        __m256 bias_vec = _mm256_set1_ps(bias);
        __m256 inv_scale_vec = _mm256_set1_ps(inv_scale);
        alignas(32) float quantized_arr[8];

        for (int j = 0; j < BlockSize; j += 8) {
            __m256 elems = _mm256_load_ps(input + j);
            __m256 quantized = _mm256_round_ps(
                _mm256_mul_ps(_mm256_sub_ps(elems, bias_vec), inv_scale_vec),
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC
            );
            _mm256_store_ps(quantized_arr, quantized);
            for (int k = 0; k < 8; ++k) {
                out_elements[j + k] = static_cast<Float8_E4M3>(quantized_arr[k]);
            }
        }
    }

#endif

    // Helper function for L2-norm scaling per block
    template<int BlockSize>
    constexpr inline void quantize_block_l2_norm(
        const float *BFP_RESTRICT input,
        Float8_E4M3 *BFP_RESTRICT out_elements,
        float &scale) noexcept
    {
        float sum_sq = 0.f;
        for (int j = 0; j < BlockSize; ++j) {
            float v = input[j];
            sum_sq += v * v;
        }
        float s = sqrtf(sum_sq / static_cast<float>(BlockSize));

        // if (scale == 0.f) {
        //     scale = 1.f;
        //     for (int j = 0; j < BlockSize; ++j) out_elements[j] = static_cast<Float8_E4M3>(0);
        //     return;
        // }

        scale = (s == 0.0f) ? 1.0f : s;
        const float inv_scale = 1.0f / scale;

        for (int j = 0; j < BlockSize; ++j) {
            out_elements[j] = static_cast<Float8_E4M3>(std::nearbyint(input[j] * inv_scale));
        }
    }

    // Helper function for L2-norm scaling with bias per block
    template<int BlockSize>
    constexpr inline void quantize_block_l2_norm_bias(
        const float *BFP_RESTRICT input,
        Float8_E4M3 *BFP_RESTRICT out_elements,
        float &scale,
        float &bias) noexcept
    {
        float min_val = input[0];
        float max_val = input[0];
        for (int j = 0; j < BlockSize; ++j) {
            float v = input[j];
            if (v < min_val) min_val = v;
            if (v > max_val) max_val = v;
        }

        bias = 0.5f * (max_val + min_val);

        float sum_sq = 0.f;
        for (int j = 0; j < BlockSize; ++j) {
            float centered = input[j] - bias;
            sum_sq += centered * centered;
        }

        float s = sqrtf(sum_sq / static_cast<float>(BlockSize));

        scale = (s == 0.0f) ? 1.0f : s;
        const float inv_scale = 1.0f / scale;
        for (int j = 0; j < BlockSize; ++j) {
            out_elements[j] = static_cast<Float8_E4M3>(std::nearbyint((input[j] - bias) * inv_scale));
        }
    }

#ifdef BFP_AVX2 
    // Alternative implementation for L2-norm scaling using AVX2
    template<int BlockSize>
    constexpr inline void quantize_block_l2_norm_avx2(
        const float *BFP_RESTRICT input,
        Float8_E4M3 *BFP_RESTRICT out_elements,
        float &scale) noexcept
    {
        if constexpr (BlockSize % 8 != 0 || BlockSize < 8) {
            quantize_block_l2_norm<BlockSize>(input, out_elements, scale);
            return;
        }

        __m256 sum_sq_vec = _mm256_setzero_ps();
        for (int j = 0; j < BlockSize; j += 8) {
            __m256 elems = _mm256_load_ps(input + j);
            sum_sq_vec = _mm256_fmadd_ps(elems, elems, sum_sq_vec);
        }

        alignas(32) float sum_sq_arr[8];
        _mm256_store_ps(sum_sq_arr, sum_sq_vec);
        float sum_sq = 0.0f;
        for (int k = 0; k < 8; ++k) {
            sum_sq += sum_sq_arr[k];
        }

        float s = sqrtf(sum_sq / static_cast<float>(BlockSize));
        scale = (s == 0.0f) ? 1.0f : s;
        const float inv_scale = 1.0f / scale;
        __m256 inv_scale_vec = _mm256_set1_ps(inv_scale);
        alignas(32) float quantized_arr[8];

        for (int j = 0; j < BlockSize; j += 8) {
            __m256 elems = _mm256_load_ps(input + j);
            __m256 quantized = _mm256_round_ps(_mm256_mul_ps(elems, inv_scale_vec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_store_ps(quantized_arr, quantized);

            for (int k = 0; k < 8; ++k) {
                out_elements[j + k] = static_cast<Float8_E4M3>(quantized_arr[k]);
            }
        }
    }
#endif

    template<>
    struct Quantizer<QuantPolicy::MaxAbs> {
      public:
      /**
       * @brief Quantize a block of floats using max-abs scaling.
       *
       * The scale s for each block is the maximum absolute value of the block elements.
       * Each element is quantized as: Y_i = round(X_i / s)
       */
      template<int BlockSize>
      static constexpr inline void quantize_f32_scale(
          const float *BFP_RESTRICT input,
          Float8_E4M3 *BFP_RESTRICT out_elements,
          float *BFP_RESTRICT out_scales,
          int length) noexcept 
      {
        assert(length % BlockSize == 0);
        int n_blocks = length / BlockSize;

#ifdef BFP_OMP
        #pragma omp parallel for
#endif
        for (int i = 0; i < n_blocks; i++) {
#ifdef BFP_AVX2
          alignas(32) float block[BlockSize];
          memcpy(block, input + i * BlockSize, BlockSize * sizeof(float));
          quantize_block_max_abs_avx2<BlockSize>(
              block,
              out_elements + i * BlockSize,
              out_scales[i]);
        }
#else
          quantize_block_max_abs<BlockSize>(
              input + i * BlockSize,
              out_elements + i * BlockSize,
              out_scales[i]);
        }
#endif
      }

      /**
       * @brief Quantize a block of floats using max-absolute scaling with bias.
       * 
       * The bias t is computed as the midpoint of min and max values in the block:
       * t = (max + min) / 2. The scale s is the maximum absolute deviation from t:
       * s = max(|X_i - t|). Each element is quantized as: Y_i = round((X_i - t) / s)
       */
      template<int BlockSize>
      static constexpr inline void quantize_f32_scale_bias(
          const float *BFP_RESTRICT input,
          Float8_E4M3 *BFP_RESTRICT out_elements,
          float *BFP_RESTRICT out_scales,
          float *BFP_RESTRICT out_biases,
          int length) noexcept 
      {
        assert(length % BlockSize == 0);
        int n_blocks = length / BlockSize;

#ifdef BFP_OMP
        #pragma omp parallel for
#endif
        for (int i = 0; i < n_blocks; i++) {
#ifdef BFP_AVX2
          alignas(32) float block[BlockSize];
          memcpy(block, input + i * BlockSize, BlockSize * sizeof(float));
          quantize_block_max_abs_bias_avx2<BlockSize>(
              block,
              out_elements + i * BlockSize,
              out_scales[i],
              out_biases[i]);
        }
#else
        quantize_block_max_abs_bias<BlockSize>(
            input + i * BlockSize,
            out_elements + i * BlockSize,
            out_scales[i],
            out_biases[i]);
      }
#endif
      }

      private:

      constexpr static inline float floor_pow2(float v) noexcept {
        if (v <= 0.0f) return 0.0f;
        int exp = 0;
        float mant = frexpf(v, &exp);
        return ldexpf(1.0f, exp - 1);
      }
    };

    template<>
    struct Quantizer<QuantPolicy::L2Norm> {
      public:

    /**
     * @brief Quantize a block of floats using L2-norm scaling.
     *
     * s = sqrt((1/n) * sum(X_i^2)). 
     * Each element is quantized as: Y_i = round(X_i / s)
     */
      template<int BlockSize>
      static constexpr inline void quantize_f32_scale(
          const float *BFP_RESTRICT input,
          Float8_E4M3 *BFP_RESTRICT out_elements,
          float *BFP_RESTRICT out_scales,
          int length) noexcept 
      {
        assert(length % BlockSize == 0);
        int n_blocks = length / BlockSize;

#ifdef BFP_OMP
        #pragma omp parallel for
#endif
        for (int i = 0; i < n_blocks; i++) {
#ifdef BFP_AVX2
          alignas(32) float block[BlockSize];
          memcpy(block, input + i * BlockSize, BlockSize * sizeof(float));
          quantize_block_l2_norm_avx2<BlockSize>(
              block,
              out_elements + i * BlockSize,
              out_scales[i]);
        }
#else
          quantize_block_l2_norm<BlockSize>(
              input + i * BlockSize,
              out_elements + i * BlockSize,
              out_scales[i]);
        }
#endif
      }

      /**
       * @brief Quantize a block of floats using L2-norm scaling with bias.
       *
       * t = (max + min) / 2
       * s = sqrt((1/n) * sum((X_i - t)^2)).
       * Each element is quantized as: Y_i = round((X_i - t) / s)
       */
      template<int BlockSize>
      static constexpr inline void quantize_f32_scale_bias(
          const float *BFP_RESTRICT input,
          Float8_E4M3 *BFP_RESTRICT out_elements,
          float *BFP_RESTRICT out_scales,
          float *BFP_RESTRICT out_biases,
          int length) noexcept 
      {
        assert(length % BlockSize == 0);
        int n_blocks = length / BlockSize;

        #pragma omp parallel for
        for (int i = 0; i < n_blocks; i++) {
          quantize_block_l2_norm_bias<BlockSize>(
              input + i * BlockSize,
              out_elements + i * BlockSize,
              out_scales[i],
              out_biases[i]);
        }
      }
    };



    template<typename ElementT>
    void encode(std::span<const float>, bfp::storage::BlockView<ElementT>)
    {
      // TODO: implement block encoding once quantisation math is available.
    }

  template<typename ElementT>
    void decode(bfp::storage::ConstBlockView<ElementT>, std::span<float>)
    {
      // TODO: implement block decoding once quantisation math is available.
    }

  template<typename ElementT>
    void requantize(bfp::storage::BlockView<ElementT>, const QuantPolicy&)
    {
      // TODO: implement block requantisation once quantisation math is available.
    }
};
