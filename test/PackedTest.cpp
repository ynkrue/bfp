#include "benchmark/benchmark.h"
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

static void BM_Packed_VectorDecode(benchmark::State& state)
{
    const size_t N = state.range(0);
    Float8_E4M3* input = new (std::align_val_t{16}) Float8_E4M3[N];
    float* result = new (std::align_val_t{32}) float[N];
    std::uniform_real_distribution<float> distrib(-450.f, 450.f);

    for (size_t i = 0; i < N; i++)
    {
        input[i] = distrib(rng);
    }

    for (auto _ : state)
    {
        const __m128i* packedIn = reinterpret_cast<const __m128i*>(input);
        __m256* packedOut = reinterpret_cast<__m256*>(result);

        for (size_t i = 0; i < N / 16; i++)
        {
            __m128i in = _mm_load_si128(&packedIn[i]);

            __m256 low;
            __m256 high;

            PackedE4M3::decode(in, &high, &low);

            _mm256_store_ps(reinterpret_cast<float*>(&packedOut[2 * i]), low);
            _mm256_store_ps(reinterpret_cast<float*>(&packedOut[2 * i + 1]), high);
        }

        benchmark::DoNotOptimize(result);
        benchmark::ClobberMemory();
    }

    delete[] result;
    delete[] input;

    state.SetItemsProcessed(state.iterations() * N);
}

static void BM_Packed_NaiveDecode(benchmark::State& state)
{
    const size_t N = state.range(0);

    Float8_E4M3* input = new Float8_E4M3[N];
    float* result = new float[N];
    std::uniform_real_distribution<float> distrib(-450.f, 450.f);

    for (size_t i = 0; i < N; i++)
    {
        input[i] = distrib(rng);
    }

    for (auto _ : state)
    {
        for (size_t i = 0; i < N; i++)
        {
            result[i] = input[i].decode();
        }

        benchmark::DoNotOptimize(result);
        benchmark::ClobberMemory();
    }

    delete[] result;
    delete[] input;

    state.SetItemsProcessed(state.iterations() * N);
}

BENCHMARK(BM_Packed_VectorDecode)
    ->Name("Packed/VectorDecode")
    ->Range(16, 1uz << 26);
BENCHMARK(BM_Packed_NaiveDecode)
    ->Name("Packed/NaiveDecode")
    ->Range(16, 1uz << 26);
