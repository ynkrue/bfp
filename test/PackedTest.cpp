#ifdef __AVX2__

#include "benchmark/benchmark.h"
#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/scalar/PackedE4M3.h"
#include "bfp/Tensor.h"
#include <random>
#include <rapidcheck.h>

using namespace bfp;

#ifdef __AVX2__

static std::mt19937 rng(42);

TEST(PackedTest, Cast_FP8_to_FP32_AllNormalPositive)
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
    PackedE4M3::fp8_to_fp32_Packed(mmVals, &high, &low);

    alignas(alignof(__m256)) float result[16];
    _mm256_store_ps(result + 8, high);
    _mm256_store_ps(result, low);

    for (int i = 0; i < 16; i++)
    {
        EXPECT_EQ(result[i], static_cast<float>(values[i]));
    }
}

TEST(PackedTest, Cast_FP8_to_FP32_AllNormalNegative)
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
    PackedE4M3::fp8_to_fp32_Packed(mmVals, &high, &low);

    alignas(alignof(__m256)) float result[16];
    _mm256_store_ps(result + 8, high);
    _mm256_store_ps(result, low);

    for (int i = 0; i < 16; i++)
    {
        EXPECT_EQ(result[i], static_cast<float>(values[i]));
    }
}

TEST(PackedTest, Cast_FP8_to_FP32_NormalDenormal)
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
    PackedE4M3::fp8_to_fp32_Packed(mmVals, &high, &low);

    alignas(alignof(__m256)) float result[16];
    _mm256_store_ps(result + 8, high);
    _mm256_store_ps(result, low);

    for (int i = 0; i < 16; i++)
    {
        EXPECT_EQ(result[i], static_cast<float>(values[i]));
    }
}

TEST(PackedTest, Cast_FP8_to_FP32_AllNan)
{
    alignas(alignof(__m128i)) Float8_E4M3 values[16];
    std::fill(std::begin(values), std::end(values), 500.f);

    __m256 low;
    __m256 high;

    __m128i mmVals = _mm_load_si128(reinterpret_cast<const __m128i*>(values));
    PackedE4M3::fp8_to_fp32_Packed(mmVals, &high, &low);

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


TEST(PackedTest, Cast_FP8_to_FP32_AllNormalPositiveAlternative)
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
    PackedE4M3::fp8_to_fp32_Optimized(mmVals, &high, &low);

    alignas(alignof(__m256)) float result[16];
    _mm256_store_ps(result + 8, high);
    _mm256_store_ps(result, low);

    for (int i = 0; i < 16; i++)
    {
        EXPECT_EQ(result[i], static_cast<float>(values[i]));
    }
}

TEST(PackedTest, Cast_FP8_to_FP32_AllNormalNegativeAlternative)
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
    PackedE4M3::fp8_to_fp32_Optimized(mmVals, &high, &low);

    alignas(alignof(__m256)) float result[16];
    _mm256_store_ps(result + 8, high);
    _mm256_store_ps(result, low);

    for (int i = 0; i < 16; i++)
    {
        EXPECT_EQ(result[i], static_cast<float>(values[i]));
    }
}

TEST(PackedTest, Cast_FP8_to_FP32_NormalDenormalAlternative)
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
    PackedE4M3::fp8_to_fp32_Optimized(mmVals, &high, &low);

    alignas(alignof(__m256)) float result[16];
    _mm256_store_ps(result + 8, high);
    _mm256_store_ps(result, low);

    for (int i = 0; i < 16; i++)
    {
        EXPECT_EQ(result[i], static_cast<float>(values[i]));
    }
}

TEST(PackedTest, Cast_FP8_to_FP32_AllNanAlternative)
{
    alignas(alignof(__m128i)) Float8_E4M3 values[16];
    std::fill(std::begin(values), std::end(values), 500.f);

    __m256 low;
    __m256 high;

    __m128i mmVals = _mm_load_si128(reinterpret_cast<const __m128i*>(values));
    PackedE4M3::fp8_to_fp32_Optimized(mmVals, &high, &low);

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


TEST(PackedTest, hsum256)
{
    alignas(32) float values[8] = {
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0
    };
    __m256 vec = _mm256_load_ps(values);
    float res = PackedE4M3::hsum256PsFast(vec);

    float expected = 0.0;
    for (int i = 0; i < 8; i++)
        expected += values[i];

    EXPECT_NEAR(res, expected, 1e-12 * abs(expected));
}

TEST(PackedTest, dotPackedBlocks)
{
    constexpr int BLOCK_SIZE = 2 * 16;
    constexpr int N = 3 * BLOCK_SIZE;

    PackedE4M3Fp32BlockVec a;
    PackedE4M3Fp32BlockVec b;

    a.elems = new (std::align_val_t{16}) uint8_t[N];
    b.elems = new (std::align_val_t{16}) uint8_t[N];

    a.scales = new (std::align_val_t{32}) float[N / BLOCK_SIZE];
    b.scales = new (std::align_val_t{32}) float[N / BLOCK_SIZE];

    a.biases = new (std::align_val_t{32}) float[N / BLOCK_SIZE];
    b.biases = new (std::align_val_t{32}) float[N / BLOCK_SIZE];
    BlockVector<BLOCK_SIZE, Float8_E4M3, float, float>
      blockA(N, reinterpret_cast<Float8_E4M3*>(a.elems),
               a.scales,
               a.biases);
    BlockVector<BLOCK_SIZE, Float8_E4M3, float, float>
      blockB(N, reinterpret_cast<Float8_E4M3*>(b.elems),
               b.scales,
               b.biases);

    std::uniform_real_distribution<float> distrib(-10, 10);
    for (int i = 0; i < N; i++)
    {
        blockA.elements()[i] = distrib(rng);
        blockB.elements()[i] = distrib(rng);
    }

    for (int i = 0; i < N / BLOCK_SIZE; i++)
    {
        a.scales[i] = distrib(rng);
        b.scales[i] = distrib(rng);

        a.biases[i] = 0; //biases have to be 0 as Packed vecotr does not implement biases
        b.biases[i] = 0;
    }


    float packedRes = PackedE4M3::dotPackedBlocks<BLOCK_SIZE>(a, b, N / BLOCK_SIZE);
    float expected = blockA.dot(blockB);

    EXPECT_NEAR(packedRes, expected, 1e-6 * abs(expected));
}

RC_GTEST_PROP(PackedTest, Cast_FP8_to_FP32_Random, ())
{
    auto stdValues = *rc::gen::container<std::array<uint8_t, 16>>(
        rc::gen::arbitrary<uint8_t>());
    alignas(alignof(__m128i)) Float8_E4M3 values[16];

    std::copy_n(stdValues.begin(), 16, std::begin(values));

    __m256 low;
    __m256 high;

    __m128i mmVals = _mm_load_si128(reinterpret_cast<const __m128i*>(values));
    PackedE4M3::fp8_to_fp32_Packed(mmVals, &high, &low);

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

static void BM_Packed_Vector_Cast_FP8_to_FP32_(benchmark::State& state)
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

            PackedE4M3::fp8_to_fp32_Packed(in, &high, &low);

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

static void BM_Packed_Naive_Cast_FP8_to_FP32_(benchmark::State& state)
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
            result[i] = input[i].fp8_to_fp32();
        }

        benchmark::DoNotOptimize(result);
        benchmark::ClobberMemory();
    }

    delete[] result;
    delete[] input;

    state.SetItemsProcessed(state.iterations() * N);
}

BENCHMARK(BM_Packed_Vector_Cast_FP8_to_FP32_)
    ->Name("Packed/VectorDecode")
    ->Range(16, 1uz << 26);
BENCHMARK(BM_Packed_Naive_Cast_FP8_to_FP32_)
    ->Name("Packed/NaiveDecode")
    ->Range(16, 1uz << 26);

#endif //__AVX2__
