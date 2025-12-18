#include <array>
#include <random>
#include <cassert>
#include <cstdint>
#include <utility>

#include "benchmark/benchmark.h"

#include "bfp/Tensor.h"
#include "bfp/Memory.h"
#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/utils.h"

#if BFP_CUDA_ENABLED
#include <cuda_runtime.h>

namespace
{
    template<int BlockSize>
    using BlockVec = bfp::BlockVector<BlockSize, bfp::Float8_E4M3, float, float>;
    template<int BlockSize>
    using BlockMat = bfp::BlockMatrix<BlockSize, bfp::Float8_E4M3, float, float>;
    using FloatVec = bfp::Vector<float>;
    using FloatMat = bfp::Matrix<float>;

    using bfp::Float8_E4M3;

    static std::mt19937 gen(42);
    static std::uniform_real_distribution<float> distrib(1.0f, 3.0f);

    // constexpr std::array<int, 3> kDotBlockSizes{16, 32, 64};
    constexpr std::array<int, 1> kDotBlockSizes{32};
    // constexpr std::array<int, 2> kMatVecBlockSizes{32, 64};
    constexpr std::array<int, 1> kMatVecBlockSizes{32};
    constexpr int kMatVecRangeMin = int64_t{1} << 8;
    constexpr int kMatVecRangeMax = int64_t{1} << 17;
    constexpr int kMatVecRangeMaxReduced = int64_t{1} << 16;
    constexpr int64_t kDotRangeMin = int64_t{1} << 24;
    constexpr int64_t kDotRangeMax = int64_t{1} << 30;

    template<typename BlockTensor>
    void fillBlockTensor(BlockTensor& tensor)
    {
        auto* elements = tensor.elements();
        for (std::size_t i = 0; i < tensor.size(); ++i)
        {
            elements[i] = distrib(gen);
        }

        const std::size_t blocks = tensor.blockCount();
        auto* scales = tensor.scales();
        auto* biases = tensor.biases();
        for (std::size_t i = 0; i < blocks; ++i)
        {
            scales[i] = distrib(gen);
            biases[i] = distrib(gen);
        }
    }

    template<typename BlockTensor>
    void copyHostToDevice(const BlockTensor& host, BlockTensor& device)
    {
        assert(host.size() == device.size());
        const std::size_t elemBytes = host.size() * sizeof(bfp::Float8_E4M3);
        const std::size_t blockBytes = host.blockCount() * sizeof(float);

        BFP_CUDA_CHECK(
            cudaMemcpy(device.elements(), host.elements(), elemBytes, cudaMemcpyHostToDevice));
        BFP_CUDA_CHECK(cudaMemcpy(device.scales(), host.scales(), blockBytes, cudaMemcpyHostToDevice));
        BFP_CUDA_CHECK(cudaMemcpy(device.biases(), host.biases(), blockBytes, cudaMemcpyHostToDevice));
    }

    void fillVector(FloatVec& vec)
    {
        auto* data = vec.data();
        for (int i = 0; i < vec.size(); ++i)
        {
            data[i] = distrib(gen);
        }
    }

    void copyVectorHostToDevice(const FloatVec& host, FloatVec& device)
    {
        const std::size_t bytes = host.size() * sizeof(float);
        BFP_CUDA_CHECK(cudaMemcpy(device.data(), host.data(), bytes, cudaMemcpyHostToDevice));
    }

    void copyBasicHostMatToDevice(const FloatMat& host, FloatMat& device)
    {
        const std::size_t bytes = host.size() * sizeof(float);
        BFP_CUDA_CHECK(cudaMemcpy(device.data(), host.data(), bytes, cudaMemcpyHostToDevice));
    }

    void ApplyDotSizes(benchmark::internal::Benchmark* bench)
    {
        for (int64_t n = kDotRangeMin; n <= kDotRangeMax; n <<= 1)
        {
            bench->Arg(n);
        }
    }

    void ApplyMatVecSizes(benchmark::internal::Benchmark* bench)
    {
        bench->RangeMultiplier(2);
        bench->Range(kMatVecRangeMin, kMatVecRangeMax);
    }

    void ApplyMatVecSizesReduced(benchmark::internal::Benchmark* bench)
    {
        bench->RangeMultiplier(2);
        bench->Range(kMatVecRangeMin, kMatVecRangeMaxReduced);
    }

}

template<int BlockSize, bfp::KernelMode Mode>
static void BM_tensor_FP8_BlockVector_Dot_Cuda(benchmark::State& state)
{
    const size_t N = state.range(0);

    BlockVec<BlockSize> hostA(N, bfp::MemoryType::HOST);
    BlockVec<BlockSize> hostB(N, bfp::MemoryType::HOST);
    fillBlockTensor(hostA);
    fillBlockTensor(hostB);

    BlockVec<BlockSize> deviceA(N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> deviceB(N, bfp::MemoryType::DEVICE);
    copyHostToDevice(hostA, deviceA);
    copyHostToDevice(hostB, deviceB);

    bfp::setKernelMode(Mode);
    for (auto _ : state)
    {
        float result = deviceA.dot(deviceB);

        cudaDeviceSynchronize();

        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(deviceA);
        benchmark::DoNotOptimize(deviceB);
    }
    bfp::setKernelMode(bfp::KernelMode::BLAS);

    state.SetItemsProcessed(state.iterations() * N * 2);
}

static void BM_tensor_FP32_Vector_Dot_CuBlas(benchmark::State& state)
{
    const size_t N = state.range(0);

    FloatVec hostA(N);
    FloatVec hostB(N);
    fillVector(hostA);
    fillVector(hostB);

    auto memA = bfp::Memory<float>::alloc(N, bfp::MemoryType::DEVICE);
    auto memB = bfp::Memory<float>::alloc(N, bfp::MemoryType::DEVICE);
    FloatVec deviceA(std::move(memA));
    FloatVec deviceB(std::move(memB));
    copyVectorHostToDevice(hostA, deviceA);
    copyVectorHostToDevice(hostB, deviceB);

    for (auto _ : state)
    {
        float result = deviceA.dot(deviceB);

        cudaDeviceSynchronize();

        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(deviceA);
        benchmark::DoNotOptimize(deviceB);
    }

    state.SetItemsProcessed(state.iterations() * N * 2);
}

/// !
// template<int BlockSize>
// static void BM_tensor_FP8_MatVecManualCu(benchmark::State& state)
// {
//     // Initialize two float vectors with random values
//     const size_t N = state.range(0);
//     ;
//     bfp::cu::kernel::CudaKernelFloat8<BlockSize> kernel;
//     kernel.setContext(0); // default stream

//     bfp::BlockMatrix<BlockSize, Float8_E4M3, float, float> h_A(N, N);
//     bfp::BlockVector<BlockSize, Float8_E4M3, float, float> h_x(N, bfp::MemoryType::HOST);

//     bfp::BlockMatrix<BlockSize, Float8_E4M3, float, float> d_A(N, N);     //TODO MemoryType is sketchy here
//     bfp::BlockVector<BlockSize, Float8_E4M3, float, float> d_x(N, bfp::MemoryType::DEVICE);
//     fillBlockMatrix<BlockSize>(h_A);
//     fillBlockVector<BlockSize>(h_x);
//     float* result = nullptr;
//     const float one = 1.0f;
//     const float zero = 0.0f;

//     copyHostToDevice(h_A, d_A);
//     copyHostToDevice(h_x, d_x);

//     for (auto _ : state)
//     {
//         kernel.gemv(
//             bfp::kernel::KernelMatOp::N, N, N,
//             &one,
//             d_A.elements(), d_A.scales(), d_A.biases(), N,
//             d_x.elements(), d_x.scales(), d_x.biases(), 1,
//             &zero,
//             nullptr, result, nullptr, 1);

//         // benchmark::DoNotOptimize(d_result);
//         benchmark::DoNotOptimize(d_A);
//         benchmark::DoNotOptimize(d_x);
//     }

//     state.SetItemsProcessed(state.iterations() * N);
// }

template<size_t BlockSize, bfp::KernelMode Mode>
static void BM_tensor_FP8_MatVec_GPU(benchmark::State& state)
{
    // Initialize two float vectors with random values
    const size_t N = state.range(0);

    BlockMat<BlockSize> hostA(N, N);
    BlockVec<BlockSize> hostX(N);
    fillBlockTensor(hostA);
    fillBlockTensor(hostX);

    BlockMat<BlockSize> deviceA(N, N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> deviceX(N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> deviceY(N, bfp::MemoryType::DEVICE);
    copyHostToDevice(hostA, deviceA);
    copyHostToDevice(hostX, deviceX);

    bfp::setKernelMode(Mode);

    for (auto _ : state)
    {

        // Compute Matrix Vector Product
        deviceY = deviceA * deviceX;

        cudaDeviceSynchronize();

        // Prevent compiler optimization
        benchmark::DoNotOptimize(deviceY);
        benchmark::DoNotOptimize(deviceA);
        benchmark::DoNotOptimize(deviceX);
    }

    state.SetItemsProcessed(state.iterations() * N * N * 2);

    bfp::setKernelMode(bfp::KernelMode::BLAS);
}

static void BM_tensor_FP32_MatVec_CuBlas(benchmark::State& state)
{
    const size_t N = state.range(0);

    FloatMat hostA(N, N);
    FloatVec hostX(N);

    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            hostA[i][j] = distrib(gen);
        }
        hostX[i] = distrib(gen);
    }

    FloatMat deviceA(N, N, bfp::MemoryType::DEVICE);
    FloatVec deviceX(N, bfp::MemoryType::DEVICE);
    FloatVec deviceY(N, bfp::MemoryType::DEVICE);
    copyBasicHostMatToDevice(hostA, deviceA);
    copyVectorHostToDevice(hostX, deviceX);

    bfp::setKernelMode(bfp::KernelMode::CUBLAS);
    for (auto _ : state)
    {
        deviceY = deviceA * deviceX;

        cudaDeviceSynchronize();

        benchmark::DoNotOptimize(deviceA);
        benchmark::DoNotOptimize(deviceX);
        benchmark::DoNotOptimize(deviceY);
    }

    state.SetItemsProcessed(state.iterations() * N * N * 2);
    bfp::setKernelMode(bfp::KernelMode::BLAS);
}

#define REGISTER_FP8_DOT_BENCH(BLOCK, MODE, LABEL)                      \
    BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_Cuda, BLOCK, MODE) \
        ->Name("Tensor/CUDA/Vector_Dot/FP8/" LABEL "/B" #BLOCK)    \
        ->ArgNames({"N"})                                               \
        ->Apply(ApplyDotSizes)

#define REGISTER_FP8_MATVEC_BENCH(BLOCK, MODE, LABEL)              \
    BENCHMARK_TEMPLATE(BM_tensor_FP8_MatVec_GPU, BLOCK, MODE)      \
        ->Name("Tensor/CUDA/Matrix_Vector/FP8/" LABEL "/B" #BLOCK) \
        ->ArgNames({"N"})                                          \
        ->Apply(ApplyMatVecSizes)

#define REGISTER_FP8_MATVEC_BENCH_REDUCED(BLOCK, MODE, LABEL)      \
    BENCHMARK_TEMPLATE(BM_tensor_FP8_MatVec_GPU, BLOCK, MODE)      \
        ->Name("Tensor/CUDA/Matrix_Vector/FP8/" LABEL "/B" #BLOCK) \
        ->ArgNames({"N"})                                          \
        ->Apply(ApplyMatVecSizesReduced)

#define REGISTER_DOT_MODE(MODE, LABEL)       \
    REGISTER_FP8_DOT_BENCH(16, MODE, LABEL); \
    REGISTER_FP8_DOT_BENCH(32, MODE, LABEL); \
    REGISTER_FP8_DOT_BENCH(64, MODE, LABEL)

#define REGISTER_MATVEC_MODE(MODE, LABEL)       \
    REGISTER_FP8_MATVEC_BENCH(32, MODE, LABEL); \
    REGISTER_FP8_MATVEC_BENCH(64, MODE, LABEL); \
    REGISTER_FP8_MATVEC_BENCH(128, MODE, LABEL)

#define REGISTER_MATVEC_MODE_REDUCED(MODE, LABEL)       \
    REGISTER_FP8_MATVEC_BENCH_REDUCED(32, MODE, LABEL); \
    REGISTER_FP8_MATVEC_BENCH_REDUCED(64, MODE, LABEL); \
    REGISTER_FP8_MATVEC_BENCH_REDUCED(128, MODE, LABEL)
// ================================================ CUDA Kernels =================================================

BENCHMARK(BM_tensor_FP32_Vector_Dot_CuBlas)
    ->Name("Tensor/CUDA/Vector_Dot/FP32/CuBlas")
    ->ArgNames({"N"})
    ->Apply(ApplyDotSizes);

// REGISTER_DOT_MODE(bfp::KernelMode::CUBLAS, "CUDA_DecodeEncode");
REGISTER_DOT_MODE(bfp::KernelMode::CUDA_MANUAL, "CUDA_Manual");
REGISTER_DOT_MODE(bfp::KernelMode::CUDA_BALANCED, "CUDA_Balanced");
REGISTER_DOT_MODE(bfp::KernelMode::CUDA_VECTORISE, "CUDA_Vectorized");



REGISTER_MATVEC_MODE(bfp::KernelMode::CUDA_MANUAL, "CUDA_Manual");
REGISTER_MATVEC_MODE(bfp::KernelMode::CUDA_BALANCED, "CUDA_Balanced");
// REGISTER_MATVEC_MODE_REDUCED(bfp::KernelMode::CUBLAS, "CUDA_DecodeEncode");
REGISTER_MATVEC_MODE(bfp::KernelMode::CUDA_VECTORISE, "CUDA_Vectorized");

BENCHMARK(BM_tensor_FP32_MatVec_CuBlas)
    ->Name("Tensor/CUDA/Matrix_Vector/FP32/CuBlas")
    ->ArgNames({"N"})
    ->Apply(ApplyMatVecSizes);

#else
static void BM_CudaBench_NotAvailable(benchmark::State& state)
{
    state.SkipWithError("CUDA support disabled; skipping CUDA benchmarks.");
}
BENCHMARK(BM_CudaBench_NotAvailable)->Name("Tensor/CUDA/Benchmarks/NotAvailable");
#endif
