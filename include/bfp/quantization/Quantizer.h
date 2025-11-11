#pragma once

#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/Types.h"

#include "bfp/storage/BlockView.h"
#include "math.h"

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
      template<int BlockSize>
      static constexpr inline void quantize_f32_scale(
          float *BPF_RESTRICT input, 
          Float8_E4M3 *BPF_RESTRICT out_elements, 
          float *BPF_RESTRICT out_scales) noexcept 
      {
        assert(false);
      }

      template<int BlockSize>
      static constexpr inline void quantize_f32_scale_bias(
          float *BPF_RESTRICT input,
          Float8_E4M3 *BPF_RESTRICT out_elements,
          float *BPF_RESTRICT out_scales,
          float *BPF_RESTRICT out_biases) noexcept 
      {
        assert(false);
      }
    };

    // Helper function for max-abs scaling per block
    template<int BlockSize>
    constexpr inline void quantize_block_max_abs(
        const float *BPF_RESTRICT input,
        Float8_E4M3 *BPF_RESTRICT out_elements,
        float &scale) noexcept
    {
        float s = 0.f;
        for (int j = 0; j < BlockSize; ++j) {
            float elem = input[j];
            float elem_abs = fabs(elem);
            if (elem_abs > s) s = elem_abs;
        }

        if (s == 0.0f) {
            scale = 1.0f;
            for (int j = 0; j < BlockSize; ++j) out_elements[j] = static_cast<Float8_E4M3>(0);
            return;
        }

        scale = s;
        for (int j = 0; j < BlockSize; ++j) {
            out_elements[j] = static_cast<Float8_E4M3>(roundf(input[j] / s));
        }
    }

    // Helper function for max-abs scaling with bias per block
    template<int BlockSize>
    constexpr inline void quantize_block_max_abs_bias(
        const float *BPF_RESTRICT input,
        Float8_E4M3 *BPF_RESTRICT out_elements,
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

        float s = 0.f;
        for (int j = 0; j < BlockSize; ++j) {
            float abs_dev = fabsf(input[j] - bias);
            if (abs_dev > s) s = abs_dev;
        }

        if (s == 0.f) {
            scale = 1.f;
            for (int j = 0; j < BlockSize; ++j) out_elements[j] = static_cast<Float8_E4M3>(0);
            return;
        }

        scale = s;
        for (int j = 0; j < BlockSize; ++j) {
            out_elements[j] = static_cast<Float8_E4M3>(roundf((input[j] - bias) / s));
        }
    }

    // Helper function for L2-norm scaling per block
    template<int BlockSize>
    constexpr inline void quantize_block_l2_norm(
        const float *BPF_RESTRICT input,
        Float8_E4M3 *BPF_RESTRICT out_elements,
        float &scale) noexcept
    {
        float sum_sq = 0.f;
        for (int j = 0; j < BlockSize; ++j) {
            float v = input[j];
            sum_sq += v * v;
        }

        float s = sqrtf(sum_sq / static_cast<float>(BlockSize));

        if (s == 0.f) {
            scale = 1.f;
            for (int j = 0; j < BlockSize; ++j) out_elements[j] = static_cast<Float8_E4M3>(0);
            return;
        }

        scale = s;
        for (int j = 0; j < BlockSize; ++j) {
            out_elements[j] = static_cast<Float8_E4M3>(roundf(input[j] / s));
        }
    }

    // Helper function for L2-norm scaling with bias per block
    template<int BlockSize>
    constexpr inline void quantize_block_l2_norm_bias(
        const float *BPF_RESTRICT input,
        Float8_E4M3 *BPF_RESTRICT out_elements,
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

        if (s == 0.f) {
            scale = 1.f;
            for (int j = 0; j < BlockSize; ++j) out_elements[j] = static_cast<Float8_E4M3>(0);
            return;
        }

        scale = s;
        for (int j = 0; j < BlockSize; ++j) {
            out_elements[j] = static_cast<Float8_E4M3>(roundf((input[j] - bias) / s));
        }
    }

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
          const float *BPF_RESTRICT input,
          Float8_E4M3 *BPF_RESTRICT out_elements,
          float *BPF_RESTRICT out_scales,
          int length) noexcept 
      {
        assert(length % BlockSize == 0);
        int n_blocks = length / BlockSize;

        for (int i = 0; i < n_blocks; i++) {
          quantize_block_max_abs<BlockSize>(
              input + i * BlockSize,
              out_elements + i * BlockSize,
              out_scales[i]);
        }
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
          const float *BPF_RESTRICT input,
          Float8_E4M3 *BPF_RESTRICT out_elements,
          float *BPF_RESTRICT out_scales,
          float *BPF_RESTRICT out_biases,
          int length) noexcept 
      {
        assert(length % BlockSize == 0);
        int n_blocks = length / BlockSize;

        for (int i = 0; i < n_blocks; i++) {
          quantize_block_max_abs_bias<BlockSize>(
              input + i * BlockSize,
              out_elements + i * BlockSize,
              out_scales[i],
              out_biases[i]);
        }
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
          const float *BPF_RESTRICT input,
          Float8_E4M3 *BPF_RESTRICT out_elements,
          float *BPF_RESTRICT out_scales,
          int length) noexcept 
      {
        assert(length % BlockSize == 0);
        int n_blocks = length / BlockSize;

        for (int i = 0; i < n_blocks; i++) {
          quantize_block_l2_norm<BlockSize>(
              input + i * BlockSize,
              out_elements + i * BlockSize,
              out_scales[i]);
        }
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
          const float *BPF_RESTRICT input,
          Float8_E4M3 *BPF_RESTRICT out_elements,
          float *BPF_RESTRICT out_scales,
          float *BPF_RESTRICT out_biases,
          int length) noexcept 
      {
        assert(length % BlockSize == 0);
        int n_blocks = length / BlockSize;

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
