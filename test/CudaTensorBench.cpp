#include <random>

#include "benchmark/benchmark.h"

#include "bfp/tensor/BlockVector.h"
#include "bfp/tensor/BasicVector.h"
#include "bfp/Memory.h"
#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/utils.h"

#if BFP_CUDA_ENABLED
#include <cuda_runtime.h>

namespace
{
    constexpr int BLOCK_SIZE = 32;

    using BlockVec = bfp::BlockVector<BLOCK_SIZE, bfp::Float8_E4M3, float, float>;
    using FloatVec = bfp::Vector<float>;

    static std::mt19937 gen(42);
    static std::uniform_real_distribution<float> distrib(1.0f, 3.0f);

    void fillBlockVector(BlockVec& vec)
    {
        auto* elements = vec.elements();
        auto* scales = vec.scales();
        auto* biases = vec.biases();

        for (int i = 0; i < vec.size(); ++i)
        {
            elements[i] = distrib(gen);
        }
        for (int i = 0; i < vec.size() / BLOCK_SIZE; ++i)
        {
            scales[i] = distrib(gen);
            biases[i] = distrib(gen);
        }
    }

    void copyHostToDevice(const BlockVec& host, BlockVec& device)
    {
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
}

static void BM_tensor_FP8_BlockVector_Dot_CuBlas(benchmark::State& state)
{
    const size_t N = state.range(0);

    BlockVec hostA(N, bfp::MemoryType::HOST);
    BlockVec hostB(N, bfp::MemoryType::HOST);
    fillBlockVector(hostA);
    fillBlockVector(hostB);

    BlockVec deviceA(N, bfp::MemoryType::DEVICE);
    BlockVec deviceB(N, bfp::MemoryType::DEVICE);
    copyHostToDevice(hostA, deviceA);
    copyHostToDevice(hostB, deviceB);

    for (auto _ : state)
    {
        float result = deviceA.dot(deviceB, /*useBlas=*/true);
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(deviceA);
        benchmark::DoNotOptimize(deviceB);
    }

    state.SetItemsProcessed(state.iterations() * N);
}

static void BM_tensor_FP8_BlockVector_Dot_ManualCu(benchmark::State& state)
{
    const size_t N = state.range(0);

    BlockVec hostA(N, bfp::MemoryType::HOST);
    BlockVec hostB(N, bfp::MemoryType::HOST);
    fillBlockVector(hostA);
    fillBlockVector(hostB);

    BlockVec deviceA(N, bfp::MemoryType::DEVICE);
    BlockVec deviceB(N, bfp::MemoryType::DEVICE);
    copyHostToDevice(hostA, deviceA);
    copyHostToDevice(hostB, deviceB);

    for (auto _ : state)
    {
        float result = deviceA.dot(deviceB, /*useBlas=*/false);
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(deviceA);
        benchmark::DoNotOptimize(deviceB);
    }

    state.SetItemsProcessed(state.iterations() * N);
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
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(deviceA);
        benchmark::DoNotOptimize(deviceB);
    }

    state.SetItemsProcessed(state.iterations() * N);
}

BENCHMARK(BM_tensor_FP8_BlockVector_Dot_CuBlas)
    ->Name("Tensor/CUDA/FP8/BlockVector_Dot_CuBlas")
    ->Range(64, 1uz << 27);
    
BENCHMARK(BM_tensor_FP8_BlockVector_Dot_ManualCu)
    ->Name("Tensor/CUDA/FP8/BlockVector_Dot_Manual")
    ->Range(64, 1uz << 27);
    
BENCHMARK(BM_tensor_FP32_Vector_Dot_CuBlas)
    ->Name("Tensor/CUDA/FP32/Vector_Dot_CuBlas")
    ->Range(64, 1uz << 27);

#else
static void BM_CudaBench_NotAvailable(benchmark::State& state)
{
    state.SkipWithError("CUDA support disabled; skipping CUDA benchmarks.");
}
BENCHMARK(BM_CudaBench_NotAvailable)->Name("Tensor/CUDA/Benchmarks/NotAvailable");
#endif
