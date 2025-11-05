#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/scalar/PackedE4M3.h"
#include <random>
#include <rapidcheck.h>

using namespace bfp;

static std::mt19937 rng(42);

TEST(PackedTest, DecodeAllNormalPositive)
{
    std::uniform_real_distribution<float> normalDistrib(1.0, 20.0);
    alignas(alignof(__m128i)) Float8_E4M3 values[16];

    for (auto& v : values)
    {
        v = normalDistrib(rng);
    }

    __m256 low;
    __m256 high;

    __m128i mmVals = _mm_load_si128(reinterpret_cast<const __m128i*>(values));
    PackedE4M3::decode(mmVals, &high, &low);

    alignas(alignof(__m256)) float result[16];
    _mm256_store_ps(result + 8, high);
    _mm256_store_ps(result, low);

    for (int i = 0; i < 16; i++)
    {
        EXPECT_EQ(result[i], static_cast<float>(values[i]));
    }
}

TEST(PackedTest, DecodeAllNormalNegative)
{
    std::uniform_real_distribution<float> normalDistrib(-20.0, -1.0);
    alignas(alignof(__m128i)) Float8_E4M3 values[16];

    for (auto& v : values)
    {
        v = normalDistrib(rng);
    }

    __m256 low;
    __m256 high;

    __m128i mmVals = _mm_load_si128(reinterpret_cast<const __m128i*>(values));
    PackedE4M3::decode(mmVals, &high, &low);

    alignas(alignof(__m256)) float result[16];
    _mm256_store_ps(result + 8, high);
    _mm256_store_ps(result, low);

    for (int i = 0; i < 16; i++)
    {
        EXPECT_EQ(result[i], static_cast<float>(values[i]));
    }
}

TEST(PackedTest, DecodeNormalDenormal)
{
    std::uniform_real_distribution<float> normalDistrib(-20.0, 20.0);
    alignas(alignof(__m128i)) Float8_E4M3 values[16];

    for (auto& v : values)
    {
        v = normalDistrib(rng);
    }

    __m256 low;
    __m256 high;

    __m128i mmVals = _mm_load_si128(reinterpret_cast<const __m128i*>(values));
    PackedE4M3::decode(mmVals, &high, &low);

    alignas(alignof(__m256)) float result[16];
    _mm256_store_ps(result + 8, high);
    _mm256_store_ps(result, low);

    for (int i = 0; i < 16; i++)
    {
        EXPECT_EQ(result[i], static_cast<float>(values[i]));
    }
}

TEST(PackedTest, DecodeAllNan)
{
    alignas(alignof(__m128i)) Float8_E4M3 values[16];
    std::fill(std::begin(values), std::end(values), 500.f);

    __m256 low;
    __m256 high;

    __m128i mmVals = _mm_load_si128(reinterpret_cast<const __m128i*>(values));
    PackedE4M3::decode(mmVals, &high, &low);

    alignas(alignof(__m256)) float result[16];
    _mm256_store_ps(result + 8, high);
    _mm256_store_ps(result, low);

    for (int i = 0; i < 16; i++)
    {
        EXPECT_EQ(
            std::bit_cast<uint32_t>(result[i]),
            std::bit_cast<uint32_t>(static_cast<float>(values[i])));
    }
}

RC_GTEST_PROP(PackedTest, DecodeRandom, ())
{
    auto stdValues = *rc::gen::container<std::array<uint8_t, 16>>(
        rc::gen::arbitrary<uint8_t>());
    alignas(alignof(__m128i)) Float8_E4M3 values[16];

    std::copy_n(stdValues.begin(), 16, std::begin(values));

    __m256 low;
    __m256 high;

    __m128i mmVals = _mm_load_si128(reinterpret_cast<const __m128i*>(values));
    PackedE4M3::decode(mmVals, &high, &low);

    alignas(alignof(__m256)) float result[16];
    _mm256_store_ps(result + 8, high);
    _mm256_store_ps(result, low);

    for (int i = 0; i < 16; i++)
    {
        if (values[i].isnan())
            RC_ASSERT(std::isnan(result[i]));
        else
            RC_ASSERT(result[i] == static_cast<float>(values[i]));
    }
}
