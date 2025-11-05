#pragma once

#include "immintrin.h"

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

    struct PackedE4M3
    {
    private:
        static inline void decodeLow(__m128i valueBits,
                                     __m128i signs,
                                     __m128i mants,
                                     __m128i denormMask,
                                     __m128i nanMask,
                                     __m128i normalMask,
                                     __m256* out)
        {
            constexpr float nan = std::numeric_limits<float>::quiet_NaN();
            const __m256i nanPack = _mm256_castps_si256(_mm256_set1_ps(nan));
            alignas(32) const static float denormLookupTable[8] = {
                1.f / 512.f,
                2.f / 512.f,
                3.f / 512.f,
                4.f / 512.f,
                5.f / 512.f,
                6.f / 512.f,
                7.f / 512.f,
                nan};

            __m256i resultLow{};

            // denormal case
            {
                __m256i mants32Low = _mm256_cvtepu8_epi32(mants);
                __m256i denormMask32Low = _mm256_cvtepi8_epi32(denormMask);
                __m256 denormLowRes = _mm256_i32gather_ps(denormLookupTable, mants32Low, 4); // = denormLookupTable[mant]

                resultLow = _mm256_blendv_epi8(resultLow, _mm256_castps_si256(denormLowRes), denormMask32Low);
            }

            // nan case
            {
                __m256i nanMask32Low = _mm256_cvtepi8_epi32(nanMask);
                resultLow = _mm256_blendv_epi8(resultLow, nanPack, nanMask32Low);
            }

            // normal case
            {
                __m256i exponentBiasAdjust = _mm256_set1_epi32(static_cast<uint32_t>(127 - 7) << 23);
                __m256i valueBits32Low = _mm256_cvtepu8_epi32(valueBits);
                __m256i normalMask32Low = _mm256_cvtepi8_epi32(normalMask);
                __m256i normalLowRes = _mm256_add_epi32(
                    _mm256_slli_epi32(valueBits32Low, 20),
                    exponentBiasAdjust); // (valueLongBits << 20) + exponentBiasAdjust

                resultLow = _mm256_blendv_epi8(resultLow, normalLowRes, normalMask32Low);
            }

            __m256i signMaskLow = _mm256_cvtepi8_epi32(signs);
            // resultLow = _mm256_sub_epi32(
            //     _mm256_xor_si256(resultLow, signMaskLow),
            //     signMaskLow); // if (sign) result = -result;
            resultLow = _mm256_or_si256(resultLow, signMaskLow);

            *out = _mm256_castsi256_ps(resultLow);
        }

    public:
        static inline void decode(__m128i valueBits, __m256* outHigh, __m256* outLow)
        {

            __m128i signs = _mm_and_si128(valueBits, _mm_set1_epi8(0x80)); // valueBit & 0x80
            __m128i exps = _mm_and_si128(valueBits, _mm_set1_epi8(0x78));  // valueBits & 0x78
            __m128i mants = _mm_and_si128(valueBits, _mm_set1_epi8(0x07)); // valueBits & 0x07

            __m128i denormMask = _mm_cmpeq_epi8(exps, _mm_setzero_si128());

            __m128i expEq78 = _mm_cmpeq_epi8(exps, _mm_set1_epi8(0x78));
            __m128i mantEq07 = _mm_cmpeq_epi8(mants, _mm_set1_epi8(0x07));
            __m128i nanMask = _mm_and_si128(expEq78, mantEq07); // exp == 0x78 && mant == 0x07

            __m128i normalMask = _mm_xor_si128(
                _mm_or_si128(nanMask, denormMask),
                _mm_set1_epi32(-1)); // ~(nanMask | denormMask)

            decodeLow(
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

            decodeLow(
                valueBits,
                signs,
                mants,
                denormMask,
                nanMask,
                normalMask,
                outHigh);
        }
    };
}
