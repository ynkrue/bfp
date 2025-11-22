#pragma once
#ifdef __AVX2__
#include "immintrin.h"
#endif // __AVX2__

#ifdef __AVX2__
namespace bfp
{
    inline std::ostream& operator<<(std::ostream& os, const __m256& vec)
    {
        alignas(32) float elems[8];
        _mm256_store_ps(elems, vec); // store aligned; use _mm256_storeu_ps if not aligned
        os << "[";
        for (int i = 0; i < 8; ++i)
        {
            os << elems[i];
            if (i != 7)
                os << ", ";
        }
        os << "]";
        return os;
    }

    inline std::ostream& operator<<(std::ostream& os, const __m256i& vec)
    {
        alignas(32) int32_t elems[8]; // assuming 8x32-bit integers
        _mm256_store_si256(reinterpret_cast<__m256i*>(elems), vec);
        os << "[";
        for (int i = 0; i < 8; ++i)
        {
            os << elems[i];
            if (i != 7)
                os << ", ";
        }
        os << "]";
        return os;
    }

    inline std::ostream& operator<<(std::ostream& os, const __m128i& vec)
    {
        alignas(16) int8_t elems[16]; // assuming 8x32-bit integers
        _mm_store_si128(reinterpret_cast<__m128i*>(elems), vec);
        os << "[";
        for (int i = 0; i < 4; ++i)
        {
            os << static_cast<int>(elems[i]);
            if (i != 3)
                os << ", ";
        }
        os << "]";
        return os;
    }

    struct PackedE4M3Fp32BlockVec
    {
        uint8_t* elems;
        float* scales;
        float* biases;
    };

    struct PackedE4M3
    {
    private:
        static inline void fp8_to_fp32_PackedLow(__m128i valueBits,
                                                 __m128i signs,
                                                 __m128i mants,
                                                 __m128i denormMask,
                                                 __m128i nanMask,
                                                 __m128i normalMask,
                                                 __m256* out)
        {
            constexpr float nan = std::numeric_limits<float>::quiet_NaN();
            const __m256i nanPack = _mm256_castps_si256(_mm256_set1_ps(nan));
            __m256 table = _mm256_setr_ps(
                0.f, 1.f / 512.f, 2.f / 512.f, 3.f / 512.f,
                4.f / 512.f, 5.f / 512.f, 6.f / 512.f, 7.f / 512.f);

            __m256i resultLow{};

            // denormal case
            __m256i mants32Low = _mm256_cvtepu8_epi32(mants);
            __m256i denormMask32Low = _mm256_cvtepi8_epi32(denormMask);
            __m256 denormLowRes = _mm256_permutevar8x32_ps(table, mants32Low);

            resultLow = _mm256_blendv_epi8(resultLow, _mm256_castps_si256(denormLowRes), denormMask32Low);

            // normal case
            __m256i exponentBiasAdjust = _mm256_set1_epi32(static_cast<uint32_t>(127 - 7) << 23);
            __m256i valueBits32Low = _mm256_cvtepu8_epi32(valueBits);
            __m256i normalMask32Low = _mm256_cvtepi8_epi32(normalMask);
            __m256i normalLowRes = _mm256_add_epi32(
                _mm256_slli_epi32(valueBits32Low, 20),
                exponentBiasAdjust); // (valueLongBits << 20) + exponentBiasAdjust

            resultLow = _mm256_blendv_epi8(resultLow, normalLowRes, normalMask32Low);

            // restore sign bit
            __m256i signMaskLow = _mm256_and_si256(_mm256_cvtepi8_epi32(signs),
                                                   _mm256_set1_epi32(0x80'00'00'00));
            resultLow = _mm256_or_si256(resultLow, signMaskLow);

            // nan case
            __m256i nanMaskLow = _mm256_cvtepi8_epi32(nanMask);
            resultLow = _mm256_blendv_epi8(resultLow, nanPack, nanMaskLow);

            *out = _mm256_castsi256_ps(resultLow);
        }

        static inline void fp8_to_fp32_PackedLow_Optimized(__m128i valueBits,
                                                           __m128i signs,
                                                           __m128i mants,
                                                           __m128i denormMask,
                                                           __m128i nanMask,
                                                           __m128i normalMask,
                                                           __m256* out)
        {
            constexpr float nan = std::numeric_limits<float>::quiet_NaN();
            const __m256i nanPack = _mm256_castps_si256(_mm256_set1_ps(nan));
            __m256 table = _mm256_setr_ps(
                0.f, 1.f / 512.f, 2.f / 512.f, 3.f / 512.f,
                4.f / 512.f, 5.f / 512.f, 6.f / 512.f, 7.f / 512.f);

            __m256i resultLow{};

            // denormal case
            __m256i mants32Low = _mm256_cvtepu8_epi32(mants);
            __m256i denormMask32Low = _mm256_cvtepi8_epi32(denormMask);
            __m256 denormLowRes = _mm256_permutevar8x32_ps(table, mants32Low);

            resultLow = _mm256_blendv_epi8(resultLow, _mm256_castps_si256(denormLowRes), denormMask32Low);

            // normal case
            __m256i exponentBiasAdjust = _mm256_set1_epi32(static_cast<uint32_t>(127 - 7) << 23);
            __m256i valueBits32Low = _mm256_cvtepu8_epi32(valueBits);
            __m256i normalMask32Low = _mm256_cvtepi8_epi32(normalMask);
            __m256i normalLowRes = _mm256_add_epi32(
                _mm256_slli_epi32(valueBits32Low, 20),
                exponentBiasAdjust); // (valueLongBits << 20) + exponentBiasAdjust

            resultLow = _mm256_blendv_epi8(resultLow, normalLowRes, normalMask32Low);

            // restore sign bit
            __m256i signMaskLow = _mm256_and_si256(_mm256_cvtepi8_epi32(signs),
                                                   _mm256_set1_epi32(0x80'00'00'00));
            resultLow = _mm256_or_si256(resultLow, signMaskLow);

            // nan case
            __m256i nanMaskLow = _mm256_cvtepi8_epi32(nanMask);
            resultLow = _mm256_blendv_epi8(resultLow, nanPack, nanMaskLow);

            *out = _mm256_castsi256_ps(resultLow);
        }

    public:
        static float hsum256PsFast(__m256 v)
        {
            __m128 low = _mm256_castps256_ps128(v);    // lower 128
            __m128 high = _mm256_extractf128_ps(v, 1); // upper 128
            __m128 sum = _mm_add_ps(low, high);        // sum the halves

            __m128 shuf = _mm_movehdup_ps(sum); // (a1,a1,a3,a3)
            __m128 sums = _mm_add_ps(sum, shuf);
            shuf = _mm_movehl_ps(shuf, sums); // (a2+a3,...)
            sums = _mm_add_ss(sums, shuf);
            return _mm_cvtss_f32(sums);
        }

        static inline void fp8_to_fp32_Packed(__m128i valueBits, __m256* outHigh, __m256* outLow)
        {

            __m128i signs = _mm_and_si128(valueBits, _mm_set1_epi8(0x80)); // valueBit & 0x80
            __m128i exps = _mm_and_si128(valueBits, _mm_set1_epi8(0x78));  // valueBits & 0x78
            __m128i mants = _mm_and_si128(valueBits, _mm_set1_epi8(0x07)); // valueBits & 0x07

            valueBits = _mm_and_si128(valueBits, _mm_set1_epi8(0x7f)); // set sign bits to 0

            __m128i denormMask = _mm_cmpeq_epi8(exps, _mm_setzero_si128());

            __m128i expEq78 = _mm_cmpeq_epi8(exps, _mm_set1_epi8(0x78));
            __m128i mantEq07 = _mm_cmpeq_epi8(mants, _mm_set1_epi8(0x07));
            __m128i nanMask = _mm_and_si128(expEq78, mantEq07); // exp == 0x78 && mant == 0x07

            __m128i normalMask = _mm_xor_si128(
                _mm_or_si128(nanMask, denormMask),
                _mm_set1_epi32(-1)); // ~(nanMask | denormMask)

            fp8_to_fp32_PackedLow(
                valueBits,
                signs,
                mants,
                denormMask,
                nanMask,
                normalMask,
                outLow);

            // shift [ hi | lo ] to [ 0 | hi ]
            valueBits = _mm_srli_si128(valueBits, 8);
            signs = _mm_srli_si128(signs, 8);
            mants = _mm_srli_si128(mants, 8);
            denormMask = _mm_srli_si128(denormMask, 8);
            nanMask = _mm_srli_si128(nanMask, 8);
            normalMask = _mm_srli_si128(normalMask, 8);

            fp8_to_fp32_PackedLow(
                valueBits,
                signs,
                mants,
                denormMask,
                nanMask,
                normalMask,
                outHigh);
        }

        static inline void fp8_to_fp32_Optimized(__m128i valueBits, __m256* outHigh, __m256* outLow)
        {

            __m128i signs = _mm_and_si128(valueBits, _mm_set1_epi8(0x80)); // valueBit & 0x80
            __m128i exps = _mm_and_si128(valueBits, _mm_set1_epi8(0x78));  // valueBits & 0x78
            __m128i mants = _mm_and_si128(valueBits, _mm_set1_epi8(0x07)); // valueBits & 0x07

            valueBits = _mm_and_si128(valueBits, _mm_set1_epi8(0x7f)); // set sign bits to 0

            __m128i denormMask = _mm_cmpeq_epi8(exps, _mm_setzero_si128());

            __m128i expEq78 = _mm_cmpeq_epi8(exps, _mm_set1_epi8(0x78));
            __m128i mantEq07 = _mm_cmpeq_epi8(mants, _mm_set1_epi8(0x07));
            __m128i nanMask = _mm_and_si128(expEq78, mantEq07); // exp == 0x78 && mant == 0x07

            __m128i normalMask = _mm_xor_si128(
                _mm_or_si128(nanMask, denormMask),
                _mm_set1_epi32(-1)); // ~(nanMask | denormMask)

            fp8_to_fp32_PackedLow_Optimized(
                valueBits,
                signs,
                mants,
                denormMask,
                nanMask,
                normalMask,
                outLow);

            // shift [ hi | lo ] to [ 0 | hi ]
            valueBits = _mm_srli_si128(valueBits, 8);
            signs = _mm_srli_si128(signs, 8);
            mants = _mm_srli_si128(mants, 8);
            denormMask = _mm_srli_si128(denormMask, 8);
            nanMask = _mm_srli_si128(nanMask, 8);
            normalMask = _mm_srli_si128(normalMask, 8);

            fp8_to_fp32_PackedLow_Optimized(
                valueBits,
                signs,
                mants,
                denormMask,
                nanMask,
                normalMask,
                outHigh);
        }

        template<size_t N>
        static float blockDot(const __m128i* a,
                              const __m128i* b)
        {
            static_assert(N % 16 == 0);

            // use two variables since fmadd has latency of 4 cycles and throughput of 0.5
            __m256 result1 = _mm256_setzero_ps();
            __m256 result2 = _mm256_setzero_ps();
            __m256 aHigh, aLow, bHigh, bLow;

            for (size_t i = 0; i < N / 16; i++)
            {
                __m128i aVal = _mm_load_si128(&a[i]);
                __m128i bVal = _mm_load_si128(&b[i]);
                fp8_to_fp32_Packed(aVal, &aHigh, &aLow);
                fp8_to_fp32_Packed(bVal, &bHigh, &bLow);

                result1 = _mm256_fmadd_ps(aHigh, bHigh, result1);
                result2 = _mm256_fmadd_ps(aLow, bLow, result2);
            }
            __m256 result = _mm256_add_ps(result1, result2);
            return hsum256PsFast(result);
        }

        template<size_t B>
        static float dotPackedBlocks(const PackedE4M3Fp32BlockVec& a,
                                     const PackedE4M3Fp32BlockVec& b,
                                     size_t numBlocks)
        {
            static_assert(B % 16 == 0);

            float result = 0.0;

            for (size_t i = 0; i < numBlocks; i++)
            {
                float bd = blockDot<B>(reinterpret_cast<const __m128i*>(&a.elems[i * B]),
                                       reinterpret_cast<const __m128i*>(&b.elems[i * B]));
                result += bd * a.scales[i] * b.scales[i];
                result += B * a.biases[i] * b.biases[i];
            }

            return result;
        }
    };
}

#endif //__AVX2__
