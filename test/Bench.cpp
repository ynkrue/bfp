#include <benchmark/benchmark.h>
#include <random>

#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/tensor/BasicVector.h"
#include "bfp/tensor/BlockVector.h"
#include "bfp/tensor/BasicMatrix.h"
#include "bfp/tensor/BlockMatrix.h"

static std::mt19937 gen(42);
static std::uniform_real_distribution<float> distrib(1.0, 3.0);

using Float8_E4M3 = bfp::Float8_E4M3;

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

static void BM_tensor_FP32_Vector_DotBlas(benchmark::State& state)
{
    // Initialize two float vectors with random values
    constexpr int N = 65536;
    bfp::Vector<float> a(N);
    bfp::Vector<float> b(N);

    for (int i = 0; i < N; ++i)
    {
        a[i] = distrib(gen);
        b[i] = distrib(gen);
    }

    for (auto _ : state)
    {
        // Compute dot product
        float result = a.dot(b);

        // Prevent compiler optimization
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }

    // Optional: report items processed (1 dot product per iteration counts as N ops)
    state.SetItemsProcessed(state.iterations() * N);
}

static void BM_tensor_FP32_Vector_DotManual(benchmark::State& state)
{
    // Initialize two float vectors with random values
    constexpr int N = 65536;
    bfp::Vector<float> a(N);
    bfp::Vector<float> b(N);

    for (int i = 0; i < N; ++i)
    {
        a[i] = distrib(gen);
        b[i] = distrib(gen);
    }

    for (auto _ : state)
    {
        // Compute dot product
        float result = a.dot_naive(b);

        // Prevent compiler optimization
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }

    // Optional: report items processed (1 dot product per iteration counts as N ops)
    state.SetItemsProcessed(state.iterations() * N);
}

static void BM_tensor_FP8_Vector_DotBlas(benchmark::State& state)
{
    // Initialize two float vectors with random values
    constexpr int N = 65536;

    bfp::BlockVector<128, Float8_E4M3, float, float> a(N);
    bfp::BlockVector<128, Float8_E4M3, float, float> b(N);

    Float8_E4M3* ae = a.elements();
    Float8_E4M3* be = b.elements();
    float* as = a.scales();
    float* bs = b.scales();
    float* ab = a.biases();
    float* bb = b.biases();

    for (int i = 0; i < N; ++i)
    {
        ae[i] = distrib(gen);
        be[i] = distrib(gen);
    }
    for (int i = 0; i < N / 128; ++i)
    {
        as[i] = distrib(gen);
        ab[i] = distrib(gen);
        bs[i] = distrib(gen);
        bb[i] = distrib(gen);
    }

    for (auto _ : state)
    {
        // Compute dot product
        float result = a.dot(b);

        // Prevent compiler optimization
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }

    // Optional: report items processed (1 dot product per iteration counts as N ops)
    state.SetItemsProcessed(state.iterations() * N);
}

static void BM_tensor_FP8_Vector_DotManual(benchmark::State& state)
{
    // Initialize two float vectors with random values
    constexpr int N = 65536;

    bfp::BlockVector<128, Float8_E4M3, float, float> a(N);
    bfp::BlockVector<128, Float8_E4M3, float, float> b(N);

    Float8_E4M3* ae = a.elements();
    Float8_E4M3* be = b.elements();
    float* as = a.scales();
    float* bs = b.scales();
    float* ab = a.biases();
    float* bb = b.biases();

    for (int i = 0; i < N; ++i)
    {
        ae[i] = distrib(gen);
        be[i] = distrib(gen);
    }
    for (int i = 0; i < N / 128; ++i)
    {
        as[i] = distrib(gen);
        ab[i] = distrib(gen);
        bs[i] = distrib(gen);
        bb[i] = distrib(gen);
    }

    for (auto _ : state)
    {
        // Compute dot product
        float result = a.dot_manual(b);

        // Prevent compiler optimization
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }

    // Optional: report items processed (1 dot product per iteration counts as N ops)
    state.SetItemsProcessed(state.iterations() * N);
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
BENCHMARK(BM_tensor_FP32_Vector_DotBlas)->Name("Tensor/FP32/Vector_Dot_Blas");
BENCHMARK(BM_tensor_FP32_Vector_DotManual)->Name("Tensor/FP32/Vector_Dot_Manual");
BENCHMARK(BM_tensor_FP8_Vector_DotBlas)->Name("Tensor/FP8/BlockVector_Dot_Blas");
BENCHMARK(BM_tensor_FP8_Vector_DotManual)->Name("Tensor/FP8/BlockVector_Dot_Manual");

BENCHMARK_MAIN();
