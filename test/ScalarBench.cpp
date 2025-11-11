#include "benchmark/benchmark.h"

#include "bfp/scalar/Float8_E4M3.h"
#include <random>

using Float8_E4M3 = bfp::Float8_E4M3;

static std::mt19937 gen(42);
static std::uniform_real_distribution<float> distrib(1.0, 3.0);

static void BM_Scalar_FP8_Encode(benchmark::State& state)
{
    float a = distrib(gen);
    Float8_E4M3 b = 0;
    for (auto _ : state)
    {
        b.fp32_to_fp8(a);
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
        a = b.fp8_to_fp32();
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

// BENCHMARK(BM_Scalar_FP8_Encode)->Name("Scalar/FP8/Encode");
// BENCHMARK(BM_Scalar_FP8_Decode)->Name("Scalar/FP8/Decode");
// BENCHMARK(BM_Scalar_FP32_Add)->Name("Scalar/FP32/Add");
// BENCHMARK(BM_Scalar_FP8_Add)->Name("Scalar/FP8/Add");
// BENCHMARK(BM_Scalar_FP32_AssignAdd)->Name("Scalar/FP32/AssignAdd");
// BENCHMARK(BM_Scalar_FP8_AssignAdd)->Name("Scalar/FP8/AssignAdd");
// BENCHMARK(BM_Scalar_FP32_Mult)->Name("Scalar/FP32/Mult");
// BENCHMARK(BM_Scalar_FP8_Mult)->Name("Scalar/FP8/Mult");
// BENCHMARK(BM_Scalar_FP32_AssignMult)->Name("Scalar/FP32/AssignMult");
// BENCHMARK(BM_Scalar_FP8_AssignMult)->Name("Scalar/FP8/AssignMult");
// BENCHMARK(BM_Scalar_FP32_Div)->Name("Scalar/FP32/Div");
// BENCHMARK(BM_Scalar_FP8_Div)->Name("Scalar/FP8/Div");
// BENCHMARK(BM_Scalar_FP32_AssignDiv)->Name("Scalar/FP32/AssignDiv");
// BENCHMARK(BM_Scalar_FP8_AssignDiv)->Name("Scalar/FP8/AssignDiv");
