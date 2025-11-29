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

// Flush ~128MB of cache by walking a large array.
// Ensures L1/L2/L3 are cold.
inline void flush_cache()
{
    static const size_t SIZE = 128 * 1024 * 1024; // 64 MB
    static std::vector<char> buffer(SIZE);

    for (size_t i = 0; i < SIZE; i += 64)
    {
        buffer[i]++; // touch one cache line per step
    }
}

template<bool ColdCache = false>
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
        if constexpr (ColdCache)
        {
            state.PauseTiming();
            flush_cache(); // <-- force cold cache before every iteration
            state.ResumeTiming();
        }
        // Compute dot product
        float result = a.dot(b);

        // Prevent compiler optimization
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }

    if constexpr (!ColdCache)
    {
        // Optional: report items processed (1 dot product per iteration counts as N ops)
        state.SetItemsProcessed(state.iterations() * 2 * N);
    }
}

template<size_t BlockSize, bfp::KernelMode Mode, bool ColdCache = false>
static void BM_tensor_FP8_Vector_Dot(benchmark::State& state)
{
    // Initialize two float vectors with random values
    const size_t N = state.range(0);

    bfp::BlockVector<BlockSize, Float8_E4M3, float, float> a(N);
    bfp::BlockVector<BlockSize, Float8_E4M3, float, float> b(N);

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
    for (int i = 0; i < N / BlockSize; ++i)
    {
        as[i] = distrib(gen);
        ab[i] = distrib(gen);
        bs[i] = distrib(gen);
        bb[i] = distrib(gen);
    }

    bfp::setKernelMode(Mode);
    for (auto _ : state)
    {
        if constexpr (ColdCache)
        {
            state.PauseTiming();
            flush_cache(); // <-- force cold cache before every iteration
            state.ResumeTiming();
        }
        // Compute dot product
        float result = a.dot(b);

        // Prevent compiler optimization
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }
    bfp::setKernelMode(bfp::KernelMode::BLAS);

    if constexpr (!ColdCache)
    {
        // Optional: report items processed (1 dot product per iteration counts as N ops)
        state.SetItemsProcessed(state.iterations() * 2 * N);
    }
}

#ifdef __AVX2__
template<size_t BlockSize, bool ColdCache = false>
static void BM_tensor_FP8_Packed_Vector_Dot(benchmark::State& state)
{
    // Initialize two float vectors with random values
    const size_t N = state.range(0);
    constexpr size_t BLOCK_SIZE = BlockSize;

    // bfp::BlockVector<N, BlockSize, Float8_E4M3, float, float> a;
    // bfp::BlockVector<N, BlockSize, Float8_E4M3, float, float> b;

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
        if constexpr (ColdCache)
        {
            state.PauseTiming();
            flush_cache(); // <-- force cold cache before every iteration
            state.ResumeTiming();
        }
        // Compute dot product
        float result = bfp::PackedE4M3::dotPackedBlocks<BLOCK_SIZE>(a, b, N / BLOCK_SIZE);

        // Prevent compiler optimization
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
        benchmark::ClobberMemory();
    }

    if constexpr (!ColdCache)
    {
        // Optional: report items processed (1 dot product per iteration counts as N ops)
        state.SetItemsProcessed(state.iterations() * 2 * N);
    }

    delete[] a.elems;
    delete[] a.scales;
    delete[] a.biases;

    delete[] b.elems;
    delete[] b.scales;
    delete[] b.biases;
}
#endif //__AVX2__

template<bool ColdCache = false>
static void BM_tensor_FP32_MatVecBlas(benchmark::State& state)
{
    // Initialize two float vectors with random values
    const size_t N = state.range(0);

    bfp::Matrix<float>
        a(N, N);
    bfp::Vector<float> b(N);
    bfp::Vector<float> result(N);

    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            a[i][j] = distrib(gen);
        }
        b[i] = distrib(gen);
    }

    for (auto _ : state)
    {
        if constexpr (ColdCache)
        {
            state.PauseTiming();
            flush_cache(); // <-- force cold cache before every iteration
            state.ResumeTiming();
        }

        // Compute Matrix Vector Porduct
        result = a * b;

        // Prevent compiler optimization
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }

    if constexpr (!ColdCache)
    {
        // Optional: report items processed (1 Mat-Vec product per iteration counts as N^2 ops)
        state.SetItemsProcessed(state.iterations() * N * N * 2);
    }
}

template<size_t BlockSize, bfp::KernelMode Mode, bool ColdCache = false>
static void BM_tensor_FP8_MatVec(benchmark::State& state)
{
    // Initialize two float vectors with random values
    const size_t N = state.range(0);
    ;

    bfp::BlockMatrix<BlockSize, Float8_E4M3, float, float> a(N, N);
    bfp::BlockVector<BlockSize, Float8_E4M3, float, float> b(N);
    bfp::BlockVector<BlockSize, Float8_E4M3, float, float> result(N);

    Float8_E4M3* ae = a.elements();
    Float8_E4M3* be = b.elements();
    float* as = a.scales();
    float* bs = b.scales();
    float* ab = a.biases();
    float* bb = b.biases();

    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            ae[i * N + j] = distrib(gen);
        }
        be[i] = distrib(gen);
    }
    for (int i = 0; i < N / BlockSize; ++i)
    {
        for (int j = 0; j < N / BlockSize; ++j)
        {
            as[i * N / BlockSize + j] = distrib(gen);
            ab[i * N / BlockSize + j] = distrib(gen);
        }
        bs[i] = distrib(gen);
        bb[i] = distrib(gen);
    }

    bfp::setKernelMode(Mode);

    for (auto _ : state)
    {
        if constexpr (ColdCache)
        {
            state.PauseTiming();
            flush_cache(); // <-- force cold cache before every iteration
            state.ResumeTiming();
        }

        // Compute Matrix Vector Porduct
        result = a * b;

        // Prevent compiler optimization
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }

    if constexpr (!ColdCache)
    {
        // report items processed in warm mode(1 Mat-Vec product per iteration counts as N^2 ops)
        state.SetItemsProcessed(state.iterations() * N * N * 2);
    }
    bfp::setKernelMode(bfp::KernelMode::BLAS);
}

// BENCHMARK(BM_tensor_FP32_Vector_DotBlas)->Name("Tensor/CPU/Vector_Dot/FP32/Blas")->RangeMultiplier(2)->Range(256, 524288);
// BENCHMARK_TEMPLATE(BM_tensor_FP8_Vector_Dot, 128, bfp::KernelMode::BLAS)->Name("Tensor/CPU/Vector_Dot/FP8/128/BlockVector_Decode")->RangeMultiplier(2)->Range(256, 524288);
// BENCHMARK_TEMPLATE(BM_tensor_FP8_Vector_Dot, 128, bfp::KernelMode::MANUAL)->Name("Tensor/CPU/Vector_Dot/FP8/128/BlockVector_Manual")->RangeMultiplier(2)->Range(256, 524288);
// BENCHMARK_TEMPLATE(BM_tensor_FP8_Vector_Dot, 128, bfp::KernelMode::ACCUMULATE)->Name("Tensor/CPU/Vector_Dot/FP8/128/BlockVector_Accumulate")->RangeMultiplier(2)->Range(256, 524288);

// #ifdef __AVX2__
// BENCHMARK_TEMPLATE(BM_tensor_FP8_Vector_Dot, 128, bfp::KernelMode::VECTORISE)->Name("Tensor/CPU/Vector_Dot/FP8/128/BlockVector_Vectorise")->RangeMultiplier(2)->Range(256, 524288);
// BENCHMARK_TEMPLATE(BM_tensor_FP8_Vector_Dot, 128, bfp::KernelMode::ALTERNATIVE)->Name("Tensor/CPU/Vector_Dot/FP8/128/BlockVector_Vectorise_Alternative")->RangeMultiplier(2)->Range(256, 524288);
// BENCHMARK_TEMPLATE(BM_tensor_FP8_Vector_Dot, 64, bfp::KernelMode::VECTORISE)->Name("Tensor/CPU/Vector_Dot/FP8/64/BlockVector_Vectorise")->RangeMultiplier(2)->Range(256, 524288);
// #endif


// /* Cold Cache */
// // BENCHMARK_TEMPLATE(BM_tensor_FP32_Vector_DotBlas, true)->Name("Tensor/CPU/Vector_Dot/FP32/Blas")->RangeMultiplier(2)->Range(256, 524288);
// // #ifdef __AVX2__
// // BENCHMARK_TEMPLATE(BM_tensor_FP8_Vector_Dot, 128, bfp::KernelMode::VECTORISE, true)->Name("Tensor/CPU/Vector_Dot/FP8/128/BlockVector_Vectorise")->RangeMultiplier(2)->Range(256, 524288);
// // BENCHMARK_TEMPLATE(BM_tensor_FP8_Vector_Dot, 128, bfp::KernelMode::ALTERNATIVE, true)->Name("Tensor/CPU/Vector_Dot/FP8/128/BlockVector_Vectorise_Alternative")->RangeMultiplier(2)->Range(256, 524288);
// // #endif



// // #ifdef __AVX2__
// // BENCHMARK_TEMPLATE(BM_tensor_FP8_Packed_Vector_Dot,128)->Name("Tensor/CPU/Vector_Dot/FP8/PackedVector_DotPackedBlock")->RangeMultiplier(2)->Range(256, 262144);
// // #endif //__AVX2__

// BENCHMARK(BM_tensor_FP32_MatVecBlas)->Name("Tensor/CPU/Matrix_Vector/FP32/Blas")->RangeMultiplier(2)->Range(256, 16384);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_MatVec, 128, bfp::KernelMode::BLAS)->Name("Tensor/CPU/Matrix_Vector/FP8/128/Deconde_Encode")->RangeMultiplier(2)->Range(256, 4096);
// BENCHMARK_TEMPLATE(BM_tensor_FP8_MatVec, 128, bfp::KernelMode::MANUAL)->Name("Tensor/CPU/Matrix_Vector/FP8/128/Manual")->RangeMultiplier(2)->Range(256, 16384);
// BENCHMARK_TEMPLATE(BM_tensor_FP8_MatVec, 128, bfp::KernelMode::ACCUMULATE)->Name("Tensor/CPU/Matrix_Vector/FP8/128/Manual_Accumulate")->RangeMultiplier(2)->Range(256, 16384);
// #ifdef __AVX2__
// BENCHMARK_TEMPLATE(BM_tensor_FP8_MatVec, 128, bfp::KernelMode::VECTORISE)->Name("Tensor/CPU/Matrix_Vector/FP8/128/Manual_Vectorised")->RangeMultiplier(2)->Range(256, 16384);
// #endif //__AVX2__

// #ifdef __AVX2__
// BENCHMARK_TEMPLATE(BM_tensor_FP8_MatVec, 16, bfp::KernelMode::VECTORISE)->Name("Tensor/CPU/Matrix_Vector/FP8/16/Manual_Vectorised")->RangeMultiplier(2)->Range(256, 16384);
// BENCHMARK_TEMPLATE(BM_tensor_FP8_MatVec, 32, bfp::KernelMode::VECTORISE)->Name("Tensor/CPU/Matrix_Vector/FP8/32/Manual_Vectorised")->RangeMultiplier(2)->Range(256, 16384);
// BENCHMARK_TEMPLATE(BM_tensor_FP8_MatVec, 64, bfp::KernelMode::VECTORISE)->Name("Tensor/CPU/Matrix_Vector/FP8/64/Manual_Vectorised")->RangeMultiplier(2)->Range(256, 16384);
// BENCHMARK_TEMPLATE(BM_tensor_FP8_MatVec, 256, bfp::KernelMode::VECTORISE)->Name("Tensor/CPU/Matrix_Vector/FP8/256/Manual_Vectorised")->RangeMultiplier(2)->Range(256, 16384);
// #endif //__AVX2__
