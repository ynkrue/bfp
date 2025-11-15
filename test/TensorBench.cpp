#include <random>

#include "benchmark/benchmark.h"

#include "bfp/Tensor.h"
#include "bfp/scalar/PackedE4M3.h"
#include "bfp/scalar/Float8_E4M3.h"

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
        float result = a.dot(b, true);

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
#endif //__AVX2__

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
        // Compute Matrix Vector Porduct
        result = a * b;

        // Prevent compiler optimization
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }

    // Optional: report items processed (1 Mat-Vec product per iteration counts as N^2 ops)
    state.SetItemsProcessed(state.iterations() * N * N);
}

static void BM_tensor_FP8_MatVecBlas(benchmark::State& state)
{
    // Initialize two float vectors with random values
    const size_t N = state.range(0);

    bfp::BlockMatrix<128, Float8_E4M3, float, float> a(N, N);
    bfp::BlockVector<128, Float8_E4M3, float, float> b(N);
    bfp::BlockVector<128, Float8_E4M3, float, float> result(N);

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
    for (int i = 0; i < N / 128; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            as[i * N + j] = distrib(gen);
            ab[i * N + j] = distrib(gen);
        }
        bs[i] = distrib(gen);
        bb[i] = distrib(gen);
    }

    bfp::setUseBlas(true);

    for (auto _ : state)
    {
        // Compute Matrix Vector Porduct
        result = a * b;

        // Prevent compiler optimization
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }

    // Optional: report items processed (1 Mat-Vec product per iteration counts as N^2 ops)
    state.SetItemsProcessed(state.iterations() * N * N);
}

static void BM_tensor_FP8_MatVecManual(benchmark::State& state)
{
    // Initialize two float vectors with random values
    const size_t N = state.range(0);
    ;

    bfp::BlockMatrix<128, Float8_E4M3, float, float> a(N, N);
    bfp::BlockVector<128, Float8_E4M3, float, float> b(N);
    bfp::BlockVector<128, Float8_E4M3, float, float> result(N);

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
    for (int i = 0; i < N / 128; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            as[i * N + j] = distrib(gen);
            ab[i * N + j] = distrib(gen);
        }
        bs[i] = distrib(gen);
        bb[i] = distrib(gen);
    }

    bfp::setUseBlas(false);

    for (auto _ : state)
    {
        // Compute Matrix Vector Porduct
        result = a * b;

        // Prevent compiler optimization
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(a);
        benchmark::DoNotOptimize(b);
    }

    // Optional: report items processed (1 Mat-Vec product per iteration counts as N^2 ops)
    state.SetItemsProcessed(state.iterations() * N * N);

    bfp::setUseBlas(true);
}

static void BM_tensor_FP32_MatMatBlas(benchmark::State& state)
{
    // Initialize two float matrices with random values
    const size_t N = state.range(0);

    bfp::Matrix<float> A(N, N);
    bfp::Matrix<float> B(N, N);
    bfp::Matrix<float> C(N, N);

    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            A[i][j] = distrib(gen);
            B[i][j] = distrib(gen);
        }
    }

    for (auto _ : state)
    {
        // Compute Matrix-Matrix Product
        C = A * B;

        // Prevent compiler optimization
        benchmark::DoNotOptimize(C);
        benchmark::DoNotOptimize(A);
        benchmark::DoNotOptimize(B);
    }

    // Report items processed (1 Mat-Mat product counts as N^3 ops)
    state.SetItemsProcessed(state.iterations() * N * N * N);
}

static void BM_tensor_FP8_MatMatBlas(benchmark::State& state)
{
    // Initialize two FP8 BlockMatrices with random values
    constexpr int BlockSize = 128;
    const size_t N = state.range(0);

    bfp::BlockMatrix<BlockSize, Float8_E4M3, float, float> A(N, N);
    bfp::BlockMatrix<BlockSize, Float8_E4M3, float, float> B(N, N);
    bfp::BlockMatrix<BlockSize, Float8_E4M3, float, float> C(N, N);

    Float8_E4M3* Ae = A.elements();
    Float8_E4M3* Be = B.elements();
    float* As = A.scales();
    float* Bs = B.scales();
    float* Ab = A.biases();
    float* Bb = B.biases();

    // Fill elements and scales/biases
    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            Ae[i * N + j] = distrib(gen);
            Be[i * N + j] = distrib(gen);
        }
    }

    for (int i = 0; i < N / BlockSize; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            As[i * N + j] = distrib(gen);
            Ab[i * N + j] = distrib(gen);
        }
        Bs[i] = distrib(gen);
        Bb[i] = distrib(gen);
    }

    bfp::setUseBlas(true);

    for (auto _ : state)
    {
        // Compute Matrix-Matrix Product
        C = A * B;

        benchmark::DoNotOptimize(C);
        benchmark::DoNotOptimize(A);
        benchmark::DoNotOptimize(B);
    }

    state.SetItemsProcessed(state.iterations() * N * N * N);
}

static void BM_tensor_FP8_MatMatManual(benchmark::State& state)
{
    // Initialize two FP8 BlockMatrices with random values
    constexpr int BlockSize = 128;
    const size_t N = state.range(0);

    bfp::BlockMatrix<BlockSize, Float8_E4M3, float, float> A(N, N);
    bfp::BlockMatrix<BlockSize, Float8_E4M3, float, float> B(N, N);
    bfp::BlockMatrix<BlockSize, Float8_E4M3, float, float> C(N, N);

    Float8_E4M3* Ae = A.elements();
    Float8_E4M3* Be = B.elements();
    float* As = A.scales();
    float* Bs = B.scales();
    float* Ab = A.biases();
    float* Bb = B.biases();

    // Fill elements and scales/biases
    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            Ae[i * N + j] = distrib(gen);
            Be[i * N + j] = distrib(gen);
        }
    }

    for (int i = 0; i < N / BlockSize; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            As[i * N + j] = distrib(gen);
            Ab[i * N + j] = distrib(gen);
        }
        Bs[i] = distrib(gen);
        Bb[i] = distrib(gen);
    }

    bfp::setUseBlas(false);

    for (auto _ : state)
    {
        // Compute Matrix-Matrix Product
        C = A * B;

        benchmark::DoNotOptimize(C);
        benchmark::DoNotOptimize(A);
        benchmark::DoNotOptimize(B);
    }

    state.SetItemsProcessed(state.iterations() * N * N * N);

    bfp::setUseBlas(true);
}

BENCHMARK(BM_tensor_FP32_Vector_DotBlas)->Name("Tensor/CPU/Vector_Dot/FP32/Blas")
    ->RangeMultiplier(2)
    ->Range(256, 262144);
BENCHMARK(BM_tensor_FP8_Vector_DotBlas)->Name("Tensor/CPU/Vector_Dot/FP8/BlockVector_Decode")
    ->RangeMultiplier(2)
    ->Range(256, 262144);
BENCHMARK(BM_tensor_FP8_Vector_DotManual)->Name("Tensor/CPU/Vector_Dot/FP8/BlockVector_Manual")
    ->RangeMultiplier(2)
    ->Range(256, 262144);
#ifdef __AVX2__
BENCHMARK(BM_tensor_FP8_Packed_Vector_Dot)->Name("Tensor/CPU/Vector_Dot/FP8/PackedVector_DotPackedBlock")
    ->RangeMultiplier(2)
    ->Range(256, 262144);
#endif //__AVX2__

BENCHMARK(BM_tensor_FP32_MatVecBlas)->Name("Tensor/CPU/Matrix_Vector/FP32/Blas")
    ->RangeMultiplier(2)
    ->Range(256, 4096);
BENCHMARK(BM_tensor_FP8_MatVecBlas)->Name("Tensor/CPU/Matrix_Vector/FP8/Deconde_Encode")
    ->RangeMultiplier(2)
    ->Range(256, 4096);
BENCHMARK(BM_tensor_FP8_MatVecManual)->Name("Tensor/CPU/Matrix_Vector/FP8/Manual")
    ->RangeMultiplier(2)
    ->Range(256, 4096);

BENCHMARK(BM_tensor_FP32_MatMatBlas)->Name("Tensor/CPU/Matrix_Matrix/FP32/Blas")
    ->RangeMultiplier(2)
    ->Range(256, 4096);
BENCHMARK(BM_tensor_FP8_MatMatBlas)->Name("Tensor/CPU/Matrix_Matrix/FP8/Deconde_Encode")
    ->RangeMultiplier(2)
    ->Range(256, 4096);
BENCHMARK(BM_tensor_FP8_MatMatManual)->Name("Tensor/CPU/Matrix_Matrix/FP8/Manual")
    ->RangeMultiplier(2)
    ->Range(256, 4096);
