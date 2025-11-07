#include <random>

#include "benchmark/benchmark.h"

#include "bfp/Tensor.h"
#include "bfp/scalar/Float8_E4M3.h"

static std::mt19937 gen(42);
static std::uniform_real_distribution<float> distrib(1.0, 3.0);

using Float8_E4M3 = bfp::Float8_E4M3;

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
      float result = a.dot(b,true);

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
        float result = a.dot(b);

        // Prevent compiler optimization
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }

    // Optional: report items processed (1 dot product per iteration counts as N ops)
    state.SetItemsProcessed(state.iterations() * N);
}

BENCHMARK(BM_tensor_FP32_Vector_DotBlas)->Name("Tensor/FP32/Vector_Dot_Blas");
BENCHMARK(BM_tensor_FP8_Vector_DotBlas)->Name("Tensor/FP8/BlockVector_Dot_Blas");
BENCHMARK(BM_tensor_FP8_Vector_DotManual)->Name("Tensor/FP8/BlockVector_Dot_Manual");
