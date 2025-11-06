#include "benchmark/benchmark.h"
#include "bfp/Types.h"

#include "bfp/scalar/Float8_E4M3.h"
#include <random>

using Float8_E4M3 = bfp::Float8_E4M3;

TEST(Scalar, FP32toFP8)
{
    {
        float a = 1.7;
        Float8_E4M3 b(a);
        EXPECT_EQ(std::bit_cast<uint8_t>(b.value), 0x3e) << "Conversion Error, copy construct";

        float a2 = 4.2;
        Float8_E4M3 b2 = a2;
        EXPECT_EQ(std::bit_cast<uint8_t>(b2.value), 0x48) << "Conversion Error, assignment";

        float a3 = 0.012;
        Float8_E4M3 b3(a3);
        EXPECT_EQ(std::bit_cast<uint8_t>(b3.value), 0x06) << "Conversion Error, Denormalised";

        float a4 = 732;
        Float8_E4M3 b4(a4);
        EXPECT_TRUE(b4.isnan()) << "Conversion Error, Should be NaN" << (int)std::bit_cast<uint8_t>(b4.value);

        float a5 = -448;
        Float8_E4M3 b5(a5);
        EXPECT_EQ(std::bit_cast<uint8_t>(b5.value), 0xFE) << "Largest Normal negative number";
    }

    {
        constexpr uint8_t signBit = 0b1000'0000;
        float a = -1.7;
        Float8_E4M3 b(a);
        EXPECT_EQ(std::bit_cast<uint8_t>(b.value), 0x3e + signBit) << "Conversion Error, copy construct";

        float a2 = -4.2;
        Float8_E4M3 b2 = a2;
        EXPECT_EQ(std::bit_cast<uint8_t>(b2.value), 0x48 + signBit) << "Conversion Error, assignment";

        float a3 = -0.012;
        Float8_E4M3 b3(a3);
        EXPECT_EQ(std::bit_cast<uint8_t>(b3.value), 0x06 + signBit) << "Conversion Error, Denormalised";

        float a4 = -732;
        Float8_E4M3 b4(a4);
        EXPECT_TRUE(b4.isnan()) << "Conversion Error, Should be NaN" << (int)std::bit_cast<uint8_t>(b4.value);
        EXPECT_EQ(b4.value, 0x7F + signBit);
    }
}

TEST(Scalar, FP8toFP32)
{
    {
        float a = 1.7;
        Float8_E4M3 b(a);
        a = (float)b;
        EXPECT_FLOAT_EQ(a, 1.75) << "Error in cast. Prerequisite: FP32toFP8";

        float a2 = 4.2;
        Float8_E4M3 b2 = a2;
        a2 = (float)b2;
        EXPECT_FLOAT_EQ(a2, 4.) << "Error in cast. Prerequisite: FP32toFP8";

        float a3 = 0.012;
        Float8_E4M3 b3(a3);
        a3 = (float)b3;
        EXPECT_FLOAT_EQ(a3, 0.01171875) << "Conversion Error, Denormalised. Prerequisite: FP32toFP8";

#ifndef __FAST_MATH__ // nan not guaranteed to work in fast math
        float a4 = 732;
        Float8_E4M3 b4(a4);
        a4 = (float)b4;
        EXPECT_TRUE(std::isnan(a4)) << "Conversion Error, NaN. Prerequisite: FP32toFP8";
#endif //__FAST_MATH_

        float a5 = 0.00006;
        Float8_E4M3 b5(a5);
        a5 = b5;
        EXPECT_FLOAT_EQ(a5, 0.) << "Conversion Error, too small. Prerequisite: FP32toFP8";
    }

    {
        float a = -1.7;
        Float8_E4M3 b(a);
        a = (float)b;
        EXPECT_FLOAT_EQ(a, -1.75) << "Error in cast. Prerequisite: FP32toFP8";

        float a2 = -4.2;
        Float8_E4M3 b2 = a2;
        a2 = (float)b2;
        EXPECT_FLOAT_EQ(a2, -4.) << "Error in cast. Prerequisite: FP32toFP8";

        float a3 = -0.012;
        Float8_E4M3 b3(a3);
        a3 = (float)b3;
        EXPECT_FLOAT_EQ(a3, -0.01171875) << "Conversion Error, Denormalised. Prerequisite: FP32toFP8";

#ifndef __FAST_MATH__ // nan not guaranteed to work in fast math
        float a4 = -732;
        Float8_E4M3 b4(a4);
        a4 = (float)b4;
        EXPECT_TRUE(std::isnan(a4))
            << "Conversion Error, NaN. Prerequisite: FP32toFP8. value of a4: " << a4 << " bytes: " << std::bit_cast<uint32_t>(a4);
#endif //__FAST_MATH_

        float a5 = -0.00006;
        Float8_E4M3 b5(a5);
        a5 = b5;
        EXPECT_FLOAT_EQ(a5, 0.) << "Conversion Error, NaN. Prerequisite: FP32toFP8";
    }
}

TEST(Scalar, FP8Calculations)
{
    float a = 1.7;
    Float8_E4M3 b(a);
    a = 0.01;
    b += a;
    a = (float)b;
    EXPECT_FLOAT_EQ(a, 1.75) << "fp8+=fp32 adding tiny thing, Prerequisite: casting";

    float a2 = 1.7;
    Float8_E4M3 b2(a2);
    a2 = 0.12;
    b2 += a2;
    a2 = (float)b2;
    EXPECT_FLOAT_EQ(a2, 1.875) << "fp8+=fp32 adding large enough thing, Prerequisite: casting";

    float a3 = 0.1;
    Float8_E4M3 b3(a3);
    a3 = 1.7;
    a3 += b3;
    EXPECT_FLOAT_EQ(a3, 1.8015625) << "fp32+=fp8 adding, Prerequisite: casting";

    float a4 = 1.7;
    Float8_E4M3 b4(a4);
    Float8_E4M3 c4;
    c4 = b4 + b4;
    a4 = (float)c4;
    EXPECT_FLOAT_EQ(a4, 3.5) << "fp32+=fp8 adding large enough thing, Prerequisite: casting";
}

TEST(Scalar, DecodeEncodeAllCases)
{
    for (int bits = 0; bits <= 0xff; bits++)
    {
        Float8_E4M3 a;
        a.value = bits;

        float decoded = a.decode();
        Float8_E4M3 aPrime(decoded);

        if (std::isnan(decoded))
        {
            EXPECT_TRUE(aPrime.isnan());
        }
        else
        {
            EXPECT_EQ(a.value, aPrime.value);
        }
    }
}

static std::mt19937 gen(42);
static std::uniform_real_distribution<float> distrib(1.0, 3.0);

static void BM_Scalar_FP8_Encode(benchmark::State& state)
{
    float a = distrib(gen);
    Float8_E4M3 b = 0;
    for (auto _ : state)
    {
        b.encode(a);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }
    state.SetItemsProcessed(state.iterations());
}

static void BM_Scalar_FP8_Decode(benchmark::State& state)
{
    float a = distrib(gen);
    Float8_E4M3 b = a;
    for (auto _ : state)
    {
        a = b.decode();
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }
    state.SetItemsProcessed(state.iterations());
}

static void BM_Scalar_FP32_Add(benchmark::State& state)
{
    float a = distrib(gen), b = distrib(gen), c = 0.0;
    for (auto _ : state)
    {
        c = a + b;
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
        benchmark::DoNotOptimize(c);
    }
    state.SetItemsProcessed(state.iterations());
}

static void BM_Scalar_FP8_Add(benchmark::State& state)
{
    Float8_E4M3 a = distrib(gen), b = distrib(gen), c = 0.0;
    for (auto _ : state)
    {
        c = a + b;
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
        benchmark::DoNotOptimize(c);
    }
    state.SetItemsProcessed(state.iterations());
}

static void BM_Scalar_FP32_AssignAdd(benchmark::State& state)
{
    float a = distrib(gen), b = distrib(gen);
    for (auto _ : state)
    {
        a += b;
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }
    state.SetItemsProcessed(state.iterations());
}

static void BM_Scalar_FP8_AssignAdd(benchmark::State& state)
{
    Float8_E4M3 a = distrib(gen), b = distrib(gen);
    for (auto _ : state)
    {
        a += b;
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }
    state.SetItemsProcessed(state.iterations());
}

static void BM_Scalar_FP32_Mult(benchmark::State& state)
{
    float a = distrib(gen), b = distrib(gen), c = distrib(gen);
    for (auto _ : state)
    {
        c = a * b;
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
        benchmark::DoNotOptimize(c);
    }
    state.SetItemsProcessed(state.iterations());
}

static void BM_Scalar_FP8_Mult(benchmark::State& state)
{
    Float8_E4M3 a = distrib(gen), b = distrib(gen), c = distrib(gen);
    for (auto _ : state)
    {
        c = a * b;
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
        benchmark::DoNotOptimize(c);
    }
    state.SetItemsProcessed(state.iterations());
}

static void BM_Scalar_FP32_AssignMult(benchmark::State& state)
{
    float a = distrib(gen), b = distrib(gen);
    float invB = 1.f / b;
    for (auto _ : state)
    {
        a *= b;
        a *= invB;
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
        benchmark::DoNotOptimize(invB);
    }
    state.SetItemsProcessed(state.iterations() * 2);
}

static void BM_Scalar_FP8_AssignMult(benchmark::State& state)
{
    Float8_E4M3 a = distrib(gen), b = distrib(gen);
    Float8_E4M3 invB = 1.f / b;
    for (auto _ : state)
    {
        a *= b;
        a *= invB;
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
        benchmark::DoNotOptimize(invB);
    }

    state.SetItemsProcessed(state.iterations() * 2);
}

static void BM_Scalar_FP32_Div(benchmark::State& state)
{
    float a = distrib(gen), b = distrib(gen), c = distrib(gen);
    for (auto _ : state)
    {
        c = a / b;
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
        benchmark::DoNotOptimize(c);
    }
    state.SetItemsProcessed(state.iterations());
}

static void BM_Scalar_FP8_Div(benchmark::State& state)
{
    Float8_E4M3 a = distrib(gen), b = distrib(gen), c = distrib(gen);
    for (auto _ : state)
    {
        c = a / b;
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
        benchmark::DoNotOptimize(c);
    }
    state.SetItemsProcessed(state.iterations());
}

static void BM_Scalar_FP32_AssignDiv(benchmark::State& state)
{
    float a = distrib(gen), b = distrib(gen);
    float invB = 1.f / b;
    for (auto _ : state)
    {
        a /= b;
        a /= invB;
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
        benchmark::DoNotOptimize(invB);
    }
    state.SetItemsProcessed(state.iterations() * 2);
}

static void BM_Scalar_FP8_AssignDiv(benchmark::State& state)
{
    Float8_E4M3 a = distrib(gen), b = distrib(gen);
    Float8_E4M3 invB = 1.f / b;
    for (auto _ : state)
    {
        a /= b;
        a /= invB;
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
        benchmark::DoNotOptimize(invB);
    }

    state.SetItemsProcessed(state.iterations() * 2);
}

BENCHMARK(BM_Scalar_FP8_Encode)->Name("Scalar/FP8/Encode");
BENCHMARK(BM_Scalar_FP8_Decode)->Name("Scalar/FP8/Decode");
BENCHMARK(BM_Scalar_FP32_Add)->Name("Scalar/FP32/Add");
BENCHMARK(BM_Scalar_FP8_Add)->Name("Scalar/FP8/Add");
BENCHMARK(BM_Scalar_FP32_AssignAdd)->Name("Scalar/FP32/AssignAdd");
BENCHMARK(BM_Scalar_FP8_AssignAdd)->Name("Scalar/FP8/AssignAdd");
BENCHMARK(BM_Scalar_FP32_Mult)->Name("Scalar/FP32/Mult");
BENCHMARK(BM_Scalar_FP8_Mult)->Name("Scalar/FP8/Mult");
BENCHMARK(BM_Scalar_FP32_AssignMult)->Name("Scalar/FP32/AssignMult");
BENCHMARK(BM_Scalar_FP8_AssignMult)->Name("Scalar/FP8/AssignMult");
BENCHMARK(BM_Scalar_FP32_Div)->Name("Scalar/FP32/Div");
BENCHMARK(BM_Scalar_FP8_Div)->Name("Scalar/FP8/Div");
BENCHMARK(BM_Scalar_FP32_AssignDiv)->Name("Scalar/FP32/AssignDiv");
BENCHMARK(BM_Scalar_FP8_AssignDiv)->Name("Scalar/FP8/AssignDiv");
