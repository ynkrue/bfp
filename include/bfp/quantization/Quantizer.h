#pragma once

#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/Types.h"

#include "bfp/storage/BlockView.h"

#include <span>

#if defined(__GNUC__) || defined(__clang__)
#  define BPF_RESTRICT __restrict__
#elif defined(_MSC_VER)
#  define BPF_RESTRICT __restrict
#else
#  define BPF_RESTRICT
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
      template<int Length, int BlockSize>
      static constexpr inline void quantize_f32_scale(
          float *BPF_RESTRICT input, 
          Float8_E4M3 *BPF_RESTRICT out_elements, 
          float *BPF_RESTRICT out_scales) noexcept 
      {
        assert(false);
      }

      template<int Length, int BlockSize>
      static constexpr inline void quantize_f32_scale_bias(
          float *BPF_RESTRICT input,
          Float8_E4M3 *BPF_RESTRICT out_elements,
          float *BPF_RESTRICT out_scales,
          float *BPF_RESTRICT out_biases) noexcept 
      {
        assert(false);
      }
    };


    template<>
    struct Quantizer<QuantPolicy::MaxAbs> {
      public:
      /**
       * @brief Quantize a block of floats using max-abs scaling.
       *
       * The scale s for each block is the maximum absolute value of the block elements.
       * Each element is quantized as: Y_i = round(X_i / s)
       */
      template<int Length, int BlockSize>
      static constexpr inline void quantize_f32_scale(
          const float *BPF_RESTRICT input,
          Float8_E4M3 *BPF_RESTRICT out_elements,
          float *BPF_RESTRICT out_scales) noexcept 
      {
        static_assert(Length % BlockSize == 0, "Length must be a multiple of BlockSize");
        constexpr int n_blocks = Length / BlockSize;

        for (int i = 0; i < n_blocks; i++) {
          int block_start = i * BlockSize;
          float s = 0.f;
          for (int j = 0; j < BlockSize; ++j) {
            float elem = input[block_start + j];
            float elem_abs = fabs(elem);
            if (elem_abs > s) s = elem_abs;
          }

          
          // if s == 0 set scale = 1, Y_i = 0
          if (s == 0.0f) {
            out_scales[i] = 1.0f;
            for (int j = 0; j < BlockSize; ++j) out_elements[block_start + j] = static_cast<Float8_E4M3>(0);
            continue;
          }

          // out_scales[i] = s;

          // // largest power-of-two less than or equal to max
          // float highest_pow2_le = floor_pow2(s);

          // // TODO
          // // largest power-of-two representable in the element data type.
          // constexpr float ELEMENT_MAX_POW2     = 256.0f; // 2^8
          // float X = highest_pow2_le / ELEMENT_MAX_POW2;
          // out_scales[block_start] = X;

          out_scales[i] = s;
          for (int j = 0; j < BlockSize; ++j) {
            out_elements[block_start + j] = static_cast<Float8_E4M3>(roundf(input[block_start + j] / s));
          }
        }
      }

      /**
       * @brief Quantize a block of floats using max-absolute scaling with bias.
       * 
       * The bias t is computed as the midpoint of min and max values in the block:
       * t = (max + min) / 2. The scale s is the maximum absolute deviation from t:
       * s = max(|X_i - t|). Each element is quantized as: Y_i = round((X_i - t) / s)
       */
      template<int Length, int BlockSize>
      static constexpr inline void quantize_f32_scale_bias(
          const float *BPF_RESTRICT input,
          Float8_E4M3 *BPF_RESTRICT out_elements,
          float *BPF_RESTRICT out_scales,
          float *BPF_RESTRICT out_biases) noexcept 
      {
        static_assert(Length % BlockSize == 0, "Length must be a multiple of BlockSize");
        constexpr int n_blocks = Length / BlockSize;

        for (int i = 0; i < n_blocks; i++) {
          int block_start = i * BlockSize;

          float min_val = input[block_start];
          float max_val = input[block_start];
          for (int j = 0; j < BlockSize; ++j) {
            float v = input[block_start + j];
            if (v < min_val) min_val = v;
            if (v > max_val) max_val = v;
          }

          float t = 0.5f * (max_val + min_val);

          float s = 0.f;
          for (int j = 0; j < BlockSize; ++j) {
            float abs_dev = fabsf(input[block_start + j] - t);
            if (abs_dev > s) s = abs_dev;
          }

          out_biases[i] = t;
          // if s == 0 set scale = 1, Y_i = 0
          if (s == 0.f) {
            out_scales[i] = 1.f;
            for (int j = 0; j < BlockSize; ++j) out_elements[block_start + j] = static_cast<Float8_E4M3>(0);
            continue;
          }

          out_scales[i] = s;
          for (int j = 0; j < BlockSize; ++j) {
            out_elements[block_start + j] =
              static_cast<Float8_E4M3>(roundf((input[block_start + j] - t) / s));
          }
        }

      }

      private:

      constexpr static inline float floor_pow2(float v) noexcept {
        if (v <= 0.0f) return 0.0f;
        int exp;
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
      template<int Length, int BlockSize>
      static constexpr inline void quantize_f32_scale(
          float *BPF_RESTRICT input,
          Float8_E4M3 *BPF_RESTRICT out_elements,
          float *BPF_RESTRICT out_scales) noexcept 
      {
        static_assert(Length % BlockSize == 0, "Length must be a multiple of BlockSize");
        constexpr int n_blocks = Length / BlockSize;

        for (int i = 0; i < n_blocks; i++) {
          int block_start = i * BlockSize;
          float sum_sq = 0.f;
          for (int j = 0; j < BlockSize; ++j) {
            float v = input[block_start + j];
            sum_sq += v * v;
          }

          float s = sqrtf(sum_sq / static_cast<float>(BlockSize));

          // if s == 0 set scale = 1, Y_i = 0
          if (s == 0.f) {
            out_scales[i] = 1.f;
            for (int j = 0; j < BlockSize; ++j) out_elements[block_start + j] = static_cast<Float8_E4M3>(0);
            continue;
          }

          out_scales[i] = s;
          for (int j = 0; j < BlockSize; ++j) {
            out_elements[block_start + j] =
              static_cast<Float8_E4M3>(roundf(input[block_start + j] / s));
          }
        }

      }

      /**
       * @brief Quantize a block of floats using L2-norm scaling with bias.
       *
       * t = (max + min) / 2
       * s = sqrt((1/n) * sum((X_i - t)^2)).
       * Each element is quantized as: Y_i = round((X_i - t) / s)
       */
      template<int Length, int BlockSize>
      static constexpr inline void quantize_f32_scale_bias(
          float *BPF_RESTRICT input,
          Float8_E4M3 *BPF_RESTRICT out_elements,
          float *BPF_RESTRICT out_scales,
          float *BPF_RESTRICT out_biases) noexcept 
      {
        static_assert(Length % BlockSize == 0, "Length must be a multiple of BlockSize");
        constexpr int n_blocks = Length / BlockSize;

        for (int i = 0; i < n_blocks; i++) {
          int block_start = i * BlockSize;

          float min_val = input[block_start];
          float max_val = input[block_start];
          for (int j = 0; j < BlockSize; ++j) {
            float v = input[block_start + j];
            if (v < min_val) min_val = v;
            if (v > max_val) max_val = v;
          }

          float t = 0.5f * (max_val + min_val);

          float sum_sq = 0.f;
          for (int j = 0; j < BlockSize; ++j) {
            float centered = input[block_start + j] - t;
            sum_sq += centered * centered;
          }

          float s = sqrtf(sum_sq / static_cast<float>(BlockSize));

          out_biases[i] = t;

          // TODO 
          if (s == 0.f) {
            out_scales[i] = 1.f;
            for (int j = 0; j < BlockSize; ++j) out_elements[block_start + j] = static_cast<Float8_E4M3>(0);
            continue;
          }

          out_scales[i] = s;
          for (int j = 0; j < BlockSize; ++j) {
            out_elements[block_start + j] =
              static_cast<Float8_E4M3>(roundf((input[block_start + j] - t) / s));
          }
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
}
