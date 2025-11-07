#include "benchmark/benchmark.h"
#include "bfp/Memory.h"
#include "bfp/scalar/PackedE4M3.h"
#include "bfp/storage/TensorData.h"
#include "bfp/tensor/BasicVector.h"
#include "bfp/tensor/BlockVector.h"
#include "bfp/tensor/BasicMatrix.h"
#include "bfp/tensor/BlockMatrix.h"

#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

using Float8_E4M3 = bfp::Float8_E4M3;

TEST(Tensor, Vector)
{
    bfp::Vector<3, double> a;
    a.setZero();
    EXPECT_DOUBLE_EQ(a[0], 0.) << "Error setZero";
    EXPECT_DOUBLE_EQ(a[1], 0.) << "Error setZero";
    EXPECT_DOUBLE_EQ(a[2], 0.) << "Error setZero";
    EXPECT_EQ(a.size(), 3) << "Error Wrong Size";

    bfp::Vector<3, float> a2 = {1.2f, 1.6f, -0.5f};
    EXPECT_FLOAT_EQ(a2[0], 1.2f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[1], 1.6f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[2], -0.5f) << "Error initaliser list";
    EXPECT_EQ(a2.size(), 3) << "Error Wrong Size";

    int b3[3];
    b3[0] = 1;
    b3[1] = -3;
    b3[2] = 2;

    bfp::Vector<3, int> a3(b3);
    EXPECT_EQ(a3[0], 1) << "Error existing memory";
    EXPECT_EQ(a3[1], -3) << "Error existing memory";
    EXPECT_EQ(a3[2], 2) << "Error existing memory";
    EXPECT_EQ(a3.size(), 3) << "Error Wrong Size";

    bfp::Vector<3, int> a4 = a3;
    EXPECT_EQ(a4[0], 1) << "Error initaliser list";
    EXPECT_EQ(a4[1], -3) << "Error initaliser list";
    EXPECT_EQ(a4[2], 2) << "Error initaliser list";
    EXPECT_EQ(a4.size(), 3) << "Error Wrong Size";
    EXPECT_EQ(a3.data(), a4.data()) << "Reference Copy failed";

    // TODO what should happen here? b4 is not the owner of the memory
    // bfp::Vector<3,int> a5 = std::move(b4);

    bfp::Vector<3, float> a5 = std::move(a2);
    EXPECT_EQ(a5[0], 1.2f) << "Error move";
    EXPECT_EQ(a5[1], 1.6f) << "Error move";
    EXPECT_EQ(a5[2], -0.5f) << "Error move";
    EXPECT_EQ(a5.size(), 3) << "Error Wrong Size";
}

TEST(Tensor, VectorFloat32Dot)
{
    // Float vectors (dot product works)
    bfp::Vector<3, float> v1 = {1.0f, 2.0f, 3.0f};
    bfp::Vector<3, float> v2 = {4.0f, 5.0f, 6.0f};

    float result = v1.dot(v2);

    // Dot product: 1*4 + 2*5 + 3*6 = 32
    EXPECT_FLOAT_EQ(result, 32.0f) << "Dot product calculation error";

    // Another test with negative and zero values
    bfp::Vector<3, float> v3 = {0.0f, -1.0f, 2.0f};
    bfp::Vector<3, float> v4 = {3.0f, 1.0f, -2.0f};

    float result2 = v3.dot(v4);
    // 0*3 + (-1)*1 + 2*(-2) = -1 - 4 = -5
    EXPECT_FLOAT_EQ(result2, -5.0f) << "Dot product calculation error with negative values";

    // Optional: test owning + non-owning combination
    float raw[3] = {2.0f, -1.0f, 3.0f};
    bfp::Vector<3, float> v5(raw);
    bfp::Vector<3, float> v6 = {1.0f, 2.0f, 3.0f};

    float result3 = v5.dot(v6);
    // 2*1 + (-1)*2 + 3*3 = 2 -2 +9 = 9
    EXPECT_FLOAT_EQ(result3, 9.0f) << "Dot product error with non-owning vector";
}

TEST(Tensor, Matrix)
{
    bfp::Matrix<3, 1, double> a;
    a.setZero();
    EXPECT_DOUBLE_EQ(a[0][0], 0.) << "Error setZero";
    EXPECT_DOUBLE_EQ(a[1][0], 0.) << "Error setZero";
    EXPECT_DOUBLE_EQ(a[2][0], 0.) << "Error setZero";
    EXPECT_EQ(a.size(), 3) << "Error Wrong Size";
    EXPECT_EQ(a.rows(), 3) << "Error Wrong Size";
    EXPECT_EQ(a.cols(), 1) << "Error Wrong Size";

    bfp::Matrix<2, 2, float> a2 = {{1.2f, 1.6f}, {-0.5f, 1.f}};
    EXPECT_FLOAT_EQ(a2[0][0], 1.2f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[0][1], 1.6f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[1][0], -0.5f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[1][1], 1.f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[1][0], a2(1, 0)) << "Error not same [] and ()";
    EXPECT_FLOAT_EQ(a2[1][1], a2(1, 1)) << "Error  not same [] and ()";
    EXPECT_EQ(a2.size(), 4) << "Error Wrong Size";

    float raw[6] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};

    // Non-owning: pass pointer to Matrix
    bfp::Matrix<2, 3, float> mat(raw);
    // Check access via []
    EXPECT_FLOAT_EQ(mat[0][0], 1.f);
    EXPECT_FLOAT_EQ(mat[1][0], 2.f);
    EXPECT_FLOAT_EQ(mat[0][1], 3.f);
    EXPECT_FLOAT_EQ(mat[1][2], 6.f);
    // Check size and shape
    EXPECT_EQ(mat.size(), 6);
    EXPECT_EQ(mat.rows(), 2);
    EXPECT_EQ(mat.cols(), 3);
    // Modify via matrix updates original array
    mat[1][0] = 99.f;
    EXPECT_FLOAT_EQ(raw[1], 99.f); // column-major: col=0,row=1 -> index 1
}

TEST(Tensor, BlockVector)
{
    bfp::BlockVector<4, 2, Float8_E4M3, double, double>
        a({1.25f, 0.f, 1.f, 2.f},
          {2.f, 3.f},
          {7.f, 1.3f});
    EXPECT_FLOAT_EQ(a(0), 9.5) << "Error initalizer list";
    EXPECT_FLOAT_EQ(a(1), 7.) << "Error initalizer list";
    EXPECT_FLOAT_EQ(a(2), 4.3) << "Error initalizer list";
    EXPECT_FLOAT_EQ(a(3), 7.3) << "Error initalizer list";
    EXPECT_EQ(a.size(), 4) << "Error Wrong Size";
}

TEST(Tensor, BlockMatrix)
{
    bfp::BlockMatrix<2, 2, 1, Float8_E4M3, double, double>
        a({1.25f, 0.f, 1.f, 2.f},
          {2.f, 3.f, 0.f, 0.f},
          {7.f, 1.3f, 0.f, 0.f});
    EXPECT_FLOAT_EQ(a(0, 0), 9.5) << "Error initalizer list";
    EXPECT_FLOAT_EQ(a(1, 0), 1.3) << "Error initalizer list";
    EXPECT_FLOAT_EQ(a(0, 1), 0.) << "Error initalizer list";
    EXPECT_FLOAT_EQ(a(1, 1), 0.) << "Error initalizer list";
    EXPECT_EQ(a.size(), 4) << "Error Wrong Size";
}

static std::mt19937 gen(42);
static std::uniform_real_distribution<float> distrib(1.0, 3.0);

static void BM_tensor_FP32_Vector_Dot(benchmark::State& state)
{
    // Initialize two float vectors with random values
    constexpr int N = 65536;
    bfp::Vector<N, float> a;
    bfp::Vector<N, float> b;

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

static void BM_tensor_FP32_Vector_DotNaive(benchmark::State& state)
{
    // Initialize two float vectors with random values
    constexpr int N = 65536;
    bfp::Vector<N, float> a;
    bfp::Vector<N, float> b;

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

static void BM_tensor_FP8_Vector_Dot(benchmark::State& state)
{
    // Initialize two float vectors with random values
    constexpr int N = 65536;

    bfp::BlockVector<N, 128, Float8_E4M3, float, float> a;
    bfp::BlockVector<N, 128, Float8_E4M3, float, float> b;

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

    bfp::BlockVector<N, 128, Float8_E4M3, float, float> a;
    bfp::BlockVector<N, 128, Float8_E4M3, float, float> b;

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

static void BM_tensor_FP8_Packed_Vector_Dot(benchmark::State& state)
{
    // Initialize two float vectors with random values
    constexpr int N = 65536;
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
BENCHMARK(BM_tensor_FP32_Vector_Dot)->Name("Tensor/FP32/Vector_Dot");
BENCHMARK(BM_tensor_FP32_Vector_DotNaive)->Name("Tensor/FP32/Vector_DotNaive");
BENCHMARK(BM_tensor_FP8_Vector_Dot)->Name("Tensor/FP8/BlockVector_Dot");
BENCHMARK(BM_tensor_FP8_Vector_DotManual)->Name("Tensor/FP8/BlockVector_DotManual");
BENCHMARK(BM_tensor_FP8_Packed_Vector_Dot)->Name("Tensor/FP8/PackedVector_DotPackedBlock");
