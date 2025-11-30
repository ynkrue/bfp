#include <random>
#include <cassert>
#include <cstdint>

#include "benchmark/benchmark.h"

#include "bfp/tensor/BlockVector.h"
#include "bfp/tensor/BlockOperations.h"
#include "bfp/tensor/BasicVector.h"
#include "bfp/Memory.h"
#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/utils.h"

#if BFP_CUDA_ENABLED
#include <cuda_runtime.h>

namespace
{
    template<int BlockSize>
    using BlockVec = bfp::BlockVector<BlockSize, bfp::Float8_E4M3, float, float>;
    using FloatVec = bfp::Vector<float>;

    static std::mt19937 gen(42);
    static std::uniform_real_distribution<float> distrib(1.0f, 3.0f);

    template<int BlockSize>
    void fillBlockVector(BlockVec<BlockSize>& vec)
    {
        auto* elements = vec.elements();
        auto* scales = vec.scales();
        auto* biases = vec.biases();

        for (int i = 0; i < vec.size(); ++i)
        {
            elements[i] = distrib(gen);
        }
        for (int i = 0; i < vec.size() / BlockSize; ++i)
        {
            scales[i] = distrib(gen);
            biases[i] = distrib(gen);
        }
    }

    template<int BlockSize>
    void copyHostToDevice(const BlockVec<BlockSize>& host, BlockVec<BlockSize>& device)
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

template<int BlockSize, bfp::KernelMode Mode>
static void BM_tensor_FP8_BlockVector_Dot_CudaManual(benchmark::State& state)
{
    const size_t N = state.range(0);
    const int blockSizeParam = static_cast<int>(state.range(1));
    assert(blockSizeParam == BlockSize);

    BlockVec<BlockSize> hostA(N, bfp::MemoryType::HOST);
    BlockVec<BlockSize> hostB(N, bfp::MemoryType::HOST);
    fillBlockVector<BlockSize>(hostA);
    fillBlockVector<BlockSize>(hostB);

    BlockVec<BlockSize> deviceA(N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> deviceB(N, bfp::MemoryType::DEVICE);
    copyHostToDevice(hostA, deviceA);
    copyHostToDevice(hostB, deviceB);

    bfp::setKernelMode(Mode);
    for (auto _ : state)
    {
        float result = deviceA.dot(deviceB);
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(deviceA);
        benchmark::DoNotOptimize(deviceB);
    }
    bfp::setKernelMode(bfp::KernelMode::BLAS);

    state.SetItemsProcessed(state.iterations() * N);
}

template<int BlockSize, bfp::KernelMode Mode>
static void BM_tensor_FP8_BlockVector_Dot_CudaManual_Tiled(benchmark::State& state)
{
    const size_t N = state.range(0);
    const int blockSizeParam = static_cast<int>(state.range(1));
    assert(blockSizeParam == BlockSize);

    BlockVec<BlockSize> hostA(N, bfp::MemoryType::HOST);
    BlockVec<BlockSize> hostB(N, bfp::MemoryType::HOST);
    fillBlockVector<BlockSize>(hostA);
    fillBlockVector<BlockSize>(hostB);

    BlockVec<BlockSize> deviceA(N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> deviceB(N, bfp::MemoryType::DEVICE);
    copyHostToDevice(hostA, deviceA);
    copyHostToDevice(hostB, deviceB);

    bfp::setKernelMode(Mode);
    for (auto _ : state)
    {
        float result = deviceA.dot(deviceB);
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(deviceA);
        benchmark::DoNotOptimize(deviceB);
    }
    bfp::setKernelMode(bfp::KernelMode::BLAS);

    state.SetItemsProcessed(state.iterations() * N);
}

template<int BlockSize, bfp::KernelMode Mode>
static void BM_tensor_FP8_BlockVector_Dot_CudaManual_Optimized(benchmark::State& state)
{
    const size_t N = state.range(0);
    const int blockSizeParam = static_cast<int>(state.range(1));
    assert(blockSizeParam == BlockSize);

    BlockVec<BlockSize> hostA(N, bfp::MemoryType::HOST);
    BlockVec<BlockSize> hostB(N, bfp::MemoryType::HOST);
    fillBlockVector<BlockSize>(hostA);
    fillBlockVector<BlockSize>(hostB);

    BlockVec<BlockSize> deviceA(N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> deviceB(N, bfp::MemoryType::DEVICE);
    copyHostToDevice(hostA, deviceA);
    copyHostToDevice(hostB, deviceB);

    bfp::setKernelMode(Mode);
    for (auto _ : state)
    {
        float result = deviceA.dot(deviceB);
        benchmark::DoNotOptimize(result);
        benchmark::DoNotOptimize(deviceA);
        benchmark::DoNotOptimize(deviceB);
    }
    bfp::setKernelMode(bfp::KernelMode::BLAS);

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

template<int BlockSize>
void RegisterTensorSizes(benchmark::internal::Benchmark* bench)
{
    for (int64_t n = (int64_t{1} << 17); n <= (int64_t{1} << 30); n <<= 1)
    {
        bench->Args({n, BlockSize});
    }
}
// ================================================ Manual Kernel ================================================
// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_CudaManual, 16, bfp::KernelMode::CUBLAS)
//     ->Name("Tensor/CUDA/FP8/BlockVector_Dot_CuBlas/Block16")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<16>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_CudaManual, 32, bfp::KernelMode::CUBLAS)
//     ->Name("Tensor/CUDA/FP8/BlockVector_Dot_CuBlas/Block32")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<32>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_CudaManual, 64, bfp::KernelMode::CUBLAS)
//     ->Name("Tensor/CUDA/FP8/BlockVector_Dot_CuBlas/Block64")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<64>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_CudaManual, 128, bfp::KernelMode::CUBLAS)
//     ->Name("Tensor/CUDA/FP8/BlockVector_Dot_CuBlas/Block128")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<128>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_CudaManual, 16, bfp::KernelMode::CUDA_MANUAL)
//     ->Name("Tensor/CUDA/FP8/BlockVector_Dot_Manual/Block16")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<16>);

BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_CudaManual, 32, bfp::KernelMode::CUDA_MANUAL)
    ->Name("Tensor/CUDA/FP8/BlockVector_Dot_Manual/Block32")
    ->ArgNames({"N", "Block"})
    ->Apply(RegisterTensorSizes<32>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_CudaManual, 64, bfp::KernelMode::CUDA_MANUAL)
//     ->Name("Tensor/CUDA/FP8/BlockVector_Dot_Manual/Block64")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<64>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_CudaManual, 128, bfp::KernelMode::CUDA_MANUAL)
//     ->Name("Tensor/CUDA/FP8/BlockVector_Dot_Manual/Block128")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<128>);

// ================================================ Tiled Kernel ================================================
BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_CudaManual_Tiled, 32, bfp::KernelMode::CUDA_TILED)
    ->Name("Tensor/CUDA/FP8/BlockVector_Dot_Manual_Tiled/Block32")
    ->ArgNames({"N", "Block"})
    ->Apply(RegisterTensorSizes<32>);

// ================================================ Optimized Kernel ================================================
BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_CudaManual_Optimized, 32, bfp::KernelMode::CUDA_OPT)
    ->Name("Tensor/CUDA/FP8/BlockVector_Dot_Manual_Optimized/Block32")
    ->ArgNames({"N", "Block"})
    ->Apply(RegisterTensorSizes<32>);

// ================================================ Cublas Kernel ================================================
BENCHMARK(BM_tensor_FP32_Vector_Dot_CuBlas)
    ->Name("Tensor/CUDA/FP32/Vector_Dot_CuBlas")
    ->RangeMultiplier(2)
    ->Range(1uz << 17, 1uz << 30);

#else
static void BM_CudaBench_NotAvailable(benchmark::State& state)
{
    state.SkipWithError("CUDA support disabled; skipping CUDA benchmarks.");
}
BENCHMARK(BM_CudaBench_NotAvailable)->Name("Tensor/CUDA/Benchmarks/NotAvailable");
#endif
