#include <benchmark/benchmark.h>
#include <random>

#include "Scalar/Float8_E4M3.h"

static std::mt19937 gen(42);
static std::uniform_real_distribution<float> distrib(1.0, 3.0);

static void BM_Scalar_FP32_Add(benchmark::State& state)
{
    float a = distrib(gen), b = distrib(gen), c = 0.0;
    for (auto _ : state)
    {
        c = a + b;
        benchmark::DoNotOptimize(c);
    }
}

static void BM_Scalar_FP8_Add(benchmark::State& state)
{
    Float8_E4M3 a = distrib(gen), b = distrib(gen), c = 0.0;
    for (auto _ : state)
    {
        c = a + b;
        benchmark::DoNotOptimize(c);
    }
}

static void BM_Scalar_FP32_AssignAdd(benchmark::State& state)
{
    float a = distrib(gen), b = distrib(gen);
    for (auto _ : state)
    {
        a += b;
        benchmark::DoNotOptimize(a);
    }
}

static void BM_Scalar_FP8_AssignAdd(benchmark::State& state)
{
    Float8_E4M3 a = distrib(gen), b = distrib(gen);
    for (auto _ : state)
    {
        a += b;
        benchmark::DoNotOptimize(a);
    }
}

static void BM_Scalar_FP32_Mult(benchmark::State& state)
{
    float a = distrib(gen), b = distrib(gen), c = distrib(gen);
    for (auto _ : state)
    {
        c = a * b;
        benchmark::DoNotOptimize(c);
    }
}

static void BM_Scalar_FP8_Mult(benchmark::State& state)
{
    Float8_E4M3 a = distrib(gen), b = distrib(gen), c = distrib(gen);
    for (auto _ : state)
    {
        c = a * b;
        benchmark::DoNotOptimize(c);
    }
}

static void BM_Scalar_FP32_AssignMult(benchmark::State& state)
{
    float a = distrib(gen), b = distrib(gen);
    float invB = 1.f / b;
    for (auto _ : state)
    {
        benchmark::DoNotOptimize(a *= b);
        benchmark::DoNotOptimize(a *= invB);
    }
}

static void BM_Scalar_FP8_AssignMult(benchmark::State& state)
{
    Float8_E4M3 a = distrib(gen), b = distrib(gen);
    Float8_E4M3 invB = 1.f / b;
    for (auto _ : state)
    {
        benchmark::DoNotOptimize(a *= b);
        benchmark::DoNotOptimize(a *= invB);
    }
}

BENCHMARK(BM_Scalar_FP32_Add)->Name("Scalar/FP32/Add");
BENCHMARK(BM_Scalar_FP8_Add)->Name("Scalar/FP8/Add");
BENCHMARK(BM_Scalar_FP32_AssignAdd)->Name("Scalar/FP32/AssignAdd");
BENCHMARK(BM_Scalar_FP8_AssignAdd)->Name("Scalar/FP8/AssignAdd");
BENCHMARK(BM_Scalar_FP32_Mult)->Name("Scalar/FP32/Mult");
BENCHMARK(BM_Scalar_FP8_Mult)->Name("Scalar/FP8/Mult");
BENCHMARK(BM_Scalar_FP32_AssignMult)->Name("Scalar/FP32/AssignMult");
BENCHMARK(BM_Scalar_FP8_AssignMult)->Name("Scalar/FP8/AssignMult");

BENCHMARK_MAIN();
