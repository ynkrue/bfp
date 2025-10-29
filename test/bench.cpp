#include <benchmark/benchmark.h>

#include "Scalar/Float8_E4M3.h"
static void BM_HelloWorld(benchmark::State& state)
{
    for (auto _ : state)
    {
        std::string hello = "Hello, World!";
        benchmark::DoNotOptimize(hello);
    }
}

static void BM_Scalar_FP32_Add(benchmark::State& state)
{
    float a = 1.1f, b = 2.2f, c = 0.0f;
    for (auto _ : state) {
        c = a + b;
        benchmark::DoNotOptimize(c);
    }
}

static void BM_Scalar_FP8_Add(benchmark::State& state)
{
    Float8_E4M3 a = 1.25f, b =1.5f, c=0.f; 
    for (auto _ : state) {
        c = a + b;
        benchmark::DoNotOptimize(c);
    }
}

static void BM_Scalar_FP32_AssignAdd(benchmark::State& state)
{
    float a = 1.1f, b = 2.2f;
    for (auto _ : state) {
        a += b;
        benchmark::DoNotOptimize(a);
    }
}

static void BM_Scalar_FP8_AssignAdd(benchmark::State& state)
{
    Float8_E4M3 a = 1.25f, b =1.5f; 
    for (auto _ : state) {
        a += b;
        benchmark::DoNotOptimize(a);
    }
}

static void BM_Scalar_FP32_Mult(benchmark::State& state)
{
    float a = 1.1f, b = 2.2f, c = 0.0f;
    for (auto _ : state) {
        c = a * b;
        benchmark::DoNotOptimize(c);
    }
}

static void BM_Scalar_FP8_Mult(benchmark::State& state)
{
    Float8_E4M3 a = 1.25f, b =1.5f, c=0.f; 
    for (auto _ : state) {
        c = a * b;
        benchmark::DoNotOptimize(c);
    }
}

static void BM_Scalar_FP32_AssignMult(benchmark::State& state)
{
    float a = 1.1f, b = 2.2f;
    for (auto _ : state) {
        a *= b;
        benchmark::DoNotOptimize(a);
    }
}

static void BM_Scalar_FP8_AssignMult(benchmark::State& state)
{
    Float8_E4M3 a = 1.25f, b =1.5f; 
    for (auto _ : state) {
        a *= b;
        benchmark::DoNotOptimize(a);
    }
}

BENCHMARK(BM_HelloWorld);

BENCHMARK(BM_Scalar_FP32_Add)->Name("Scalar/FP32/Add");
BENCHMARK(BM_Scalar_FP8_Add)->Name("Scalar/FP8/Add");
BENCHMARK(BM_Scalar_FP32_AssignAdd)->Name("Scalar/FP32/AssignAdd");
BENCHMARK(BM_Scalar_FP8_AssignAdd)->Name("Scalar/FP8/AssignAdd");
BENCHMARK(BM_Scalar_FP32_Mult)->Name("Scalar/FP32/Mult");
BENCHMARK(BM_Scalar_FP8_Mult)->Name("Scalar/FP8/Mult");
BENCHMARK(BM_Scalar_FP32_AssignMult)->Name("Scalar/FP32/AssignMult");
BENCHMARK(BM_Scalar_FP8_AssignMult)->Name("Scalar/FP8/AssignMult");

BENCHMARK_MAIN();
