#include <random>

#include "benchmark/benchmark.h"

#include "bfp/Tensor.h"
#include "bfp/scalar/Float8_E4M3.h"

#ifdef __AVX2__
#include "bfp/scalar/PackedE4M3.h"
#endif

static std::mt19937 gen(42);
static std::uniform_real_distribution<float> distrib(1.0, 3.0);

using Float8_E4M3 = bfp::Float8_E4M3;

static void BM_tensor_FP32_Vector_DotBlas(benchmark::State& state)
{
    // Initialize two float vectors with random values
    const size_t N = state.range(0);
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
    const size_t N = state.range(0);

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
    const size_t N = state.range(0);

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

#ifdef __AVX2__
static void BM_tensor_FP8_Packed_Vector_Dot(benchmark::State& state)
{
    // Initialize two float vectors with random values
    const size_t N = state.range(0);
    constexpr size_t BLOCK_SIZE = 128;

    // bfp::BlockVector<N, 128, Float8_E4M3, float, float> a;
    // bfp::BlockVector<N, 128, Float8_E4M3, float, float> b;

    bfp::PackedE4M3Fp32BlockVec a;
    bfp::PackedE4M3Fp32BlockVec b;
    a.elems = new (std::align_val_t{16}) uint8_t[N];
    b.elems = new (std::align_val_t{16}) uint8_t[N];

    a.scales = new (std::align_val_t{32}) float[N / BLOCK_SIZE];
    b.scales = new (std::align_val_t{32}) float[N / BLOCK_SIZE];

    a.biases = new (std::align_val_t{32}) float[N / BLOCK_SIZE];
    b.biases = new (std::align_val_t{32}) float[N / BLOCK_SIZE];

    for (int i = 0; i < N; ++i)
    {
        a.elems[i] = distrib(gen);
        a.elems[i] = distrib(gen);
    }
    for (size_t i = 0; i < N / BLOCK_SIZE; ++i)
    {
        a.scales[i] = distrib(gen);
        a.biases[i] = distrib(gen);
        b.scales[i] = distrib(gen);
        b.biases[i] = distrib(gen);
    }

    for (auto _ : state)
    {
        // Compute dot product
        float result = bfp::PackedE4M3::dotPackedBlocks<BLOCK_SIZE>(a, b, N / BLOCK_SIZE);

        // Prevent compiler optimization
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
        benchmark::ClobberMemory();
    }

    // Optional: report items processed (1 dot product per iteration counts as N ops)
    state.SetItemsProcessed(state.iterations() * N);

    delete[] a.elems;
    delete[] a.scales;
    delete[] a.biases;

    delete[] b.elems;
    delete[] b.scales;
    delete[] b.biases;
}
BENCHMARK(BM_tensor_FP8_Packed_Vector_Dot)->Name("Tensor/FP8/PackedVector_DotPackedBlock");
#endif

// BENCHMARK(BM_tensor_FP32_Vector_DotBlas)->Name("Tensor/FP32/Vector_Dot_Blas")->Range(64, 1uz << 26);
// BENCHMARK(BM_tensor_FP8_Vector_DotBlas)->Name("Tensor/FP8/BlockVector_Dot_Blas")->Range(64, 1uz << 26);
// BENCHMARK(BM_tensor_FP8_Vector_DotManual)->Name("Tensor/FP8/BlockVector_Dot_Manual")->Range(64, 1uz << 26);
// BENCHMARK(BM_tensor_FP8_Packed_Vector_Dot)->Name("Tensor/FP8/PackedVector_DotPackedBlock")->Range(64, 1uz << 26);
