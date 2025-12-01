#include <random>
#include <cassert>
#include <cstdint>

#include "benchmark/benchmark.h"

#include "bfp/tensor/BlockVector.h"
#include "bfp/tensor/BlockMatrix.h"
#include "bfp/tensor/BasicVector.h"
// #include "bfp/Tensor.h"
#include "bfp/Memory.h"
#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/utils.h"
#include "bfp/kernel/FP8_CBlasKernel.h"
// #include "bfp/cu/kernel/FP8_CudaKernelEx.h"


#if BFP_CUDA_ENABLED
#include <cuda_runtime.h>

namespace
{
    template<int BlockSize>
    using BlockVec = bfp::BlockVector<BlockSize, bfp::Float8_E4M3, float, float>;
    template<int BlockSize>
    using BlockMat = bfp::BlockMatrix<BlockSize, bfp::Float8_E4M3, float, float>;
    using FloatVec = bfp::Vector<float>;
    template<int BlockSize>
    using BlockMat = bfp::BlockMatrix<BlockSize, bfp::Float8_E4M3, float, float>;
    using FloatMat = bfp::Matrix<float>;

    using bfp::Float8_E4M3;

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
    void fillBlockMatrix(BlockMat<BlockSize>& mat)
    {
        auto* elements = mat.elements();
        auto* scales = mat.scales();
        auto* biases = mat.biases();

        for (int i = 0; i < mat.size(); ++i)
        {
            elements[i] = distrib(gen);
        }
        for (int i = 0; i < mat.size() / BlockSize; ++i)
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


    template<int BlockSize>
    void copyHostToDevice(const BlockMat<BlockSize>& host, BlockMat<BlockSize>& device)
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

    template<int BlockSize>
    void copyHostMatToDevice(const BlockMat<BlockSize>& host, BlockMat<BlockSize>& device)
    {
        const std::size_t elemBytes = host.size() * sizeof(bfp::Float8_E4M3);
        const std::size_t blockBytes = host.blockCount() * sizeof(float);

        BFP_CUDA_CHECK(
            cudaMemcpy(device.elements(), host.elements(), elemBytes, cudaMemcpyHostToDevice));
        BFP_CUDA_CHECK(cudaMemcpy(device.scales(), host.scales(), blockBytes, cudaMemcpyHostToDevice));
        BFP_CUDA_CHECK(cudaMemcpy(device.biases(), host.biases(), blockBytes, cudaMemcpyHostToDevice));
    }
    void copyBasicHostMatToDevice(const FloatMat& host, FloatMat& device)
    {
        const std::size_t bytes = host.size() * sizeof(float);
        BFP_CUDA_CHECK(cudaMemcpy(device.data(), host.data(), bytes, cudaMemcpyHostToDevice));
    }
}

template<int BlockSize, bfp::KernelMode Mode>
static void BM_tensor_FP8_BlockVector_Dot_Cuda(benchmark::State& state)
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


// template<int BlockSize>
// static void BM_tensor_FP8_BlockVector_Dot_ManualCu_Experimental(benchmark::State& state)
// {
//     bfp::cu::kernelEx::CudaKernelFloat8Ex<BlockSize> kernelEx;
//     kernelEx.setContext(0); // default stream

//     const size_t N = state.range(0);
//     const int blockSizeParam = static_cast<int>(state.range(1));
//     assert(blockSizeParam == BlockSize);

//     BlockVec<BlockSize> hostA(N, bfp::MemoryType::HOST);
//     BlockVec<BlockSize> hostB(N, bfp::MemoryType::HOST);
//     fillBlockVector<BlockSize>(hostA);
//     fillBlockVector<BlockSize>(hostB);

//     BlockVec<BlockSize> deviceA(N, bfp::MemoryType::DEVICE);
//     BlockVec<BlockSize> deviceB(N, bfp::MemoryType::DEVICE);
//     copyHostToDevice(hostA, deviceA);
//     copyHostToDevice(hostB, deviceB);

//     float result = 0.0f;

//     for (auto _ : state)
//     {
//         kernelEx.dot(
//             N,
//             deviceA.elements(), deviceA.scales(), deviceA.biases(), 1,
//             deviceB.elements(), deviceB.scales(), deviceB.biases(), 1,
//             &result);

//         benchmark::DoNotOptimize(result);
//         benchmark::DoNotOptimize(deviceA);
//         benchmark::DoNotOptimize(deviceB);
//     }

//     state.SetItemsProcessed(state.iterations() * N);
// }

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

<<<<<<< HEAD
/// !
template<int BlockSize>
static void BM_tensor_FP8_MatVecManualCu(benchmark::State& state)
{
    // Initialize two float vectors with random values
    const size_t N = state.range(0);
    ;
    bfp::cu::kernel::CudaKernelFloat8<BlockSize> kernel;
    kernel.setContext(0); // default stream

    bfp::BlockMatrix<BlockSize, Float8_E4M3, float, float> h_A(N, N);
    bfp::BlockVector<BlockSize, Float8_E4M3, float, float> h_x(N, bfp::MemoryType::HOST);

    bfp::BlockMatrix<BlockSize, Float8_E4M3, float, float> d_A(N, N);     //TODO MemoryType is sketchy here
    bfp::BlockVector<BlockSize, Float8_E4M3, float, float> d_x(N, bfp::MemoryType::DEVICE);
    fillBlockMatrix<BlockSize>(h_A);
    fillBlockVector<BlockSize>(h_x);
    float* result = nullptr;
    const float one = 1.0f;
    const float zero = 0.0f;

    copyHostToDevice(h_A, d_A);
    copyHostToDevice(h_x, d_x);

    for (auto _ : state)
    {
        kernel.gemv(
            bfp::kernel::KernelMatOp::N, N, N,
            &one,
            d_A.elements(), d_A.scales(), d_A.biases(), N,
            d_x.elements(), d_x.scales(), d_x.biases(), 1,
            &zero,
            nullptr, result, nullptr, 1);

        // benchmark::DoNotOptimize(d_result);
        benchmark::DoNotOptimize(d_A);
        benchmark::DoNotOptimize(d_x);
=======
template<size_t BlockSize, bfp::KernelMode Mode>
static void BM_tensor_FP8_MatVec_GPU(benchmark::State& state)
{
    // Initialize two float vectors with random values
    const size_t N = state.range(0);

    BlockMat<BlockSize> hostA(N, N);
    BlockVec<BlockSize> hostX(N);

    bfp::Float8_E4M3* ae = hostA.elements();
    bfp::Float8_E4M3* be = hostX.elements();
    float* as = hostA.scales();
    float* bs = hostX.scales();
    float* ab = hostA.biases();
    float* bb = hostX.biases();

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

    BlockMat<BlockSize> deviceA(N, N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> deviceX(N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> deviceY(N, bfp::MemoryType::DEVICE);
    copyHostMatToDevice(hostA, deviceA);
    copyHostToDevice(hostX, deviceX);

    bfp::setKernelMode(Mode);

    for (auto _ : state)
    {

        // Compute Matrix Vector Product
        deviceY = deviceA * deviceX;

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

    for (auto _ : state)
    {
        deviceY = deviceA * deviceX;
        benchmark::DoNotOptimize(deviceA);
        benchmark::DoNotOptimize(deviceX);
        benchmark::DoNotOptimize(deviceY);
>>>>>>> master
    }

    state.SetItemsProcessed(state.iterations() * N);
}

template<int BlockSize>
void RegisterTensorSizes(benchmark::internal::Benchmark* bench)
{
<<<<<<< HEAD
    for (int64_t n = 64; n <= (int64_t{1} << 24); n <<= 1)
=======
    for (int64_t n = (int64_t{1} << 17); n <= (int64_t{1} << 30); n <<= 1)
>>>>>>> master
    {
        bench->Args({n, BlockSize});
    }
}
// ================================================ Manual Kernel ================================================
<<<<<<< HEAD



// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_CuBlas, 16)
//     ->Name("Tensor/CUDA/FP8/BlockVector_Dot_CuBlas/Block16")
=======
// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_CudaManual, 16, bfp::KernelMode::CUBLAS)
//     ->Name("Tensor/CUDA/Vector_Dot/FP8/16/DecodeEncode")
>>>>>>> master
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<16>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_Cuda, 32, bfp::KernelMode::CUBLAS)
//     ->Name("Tensor/CUDA/Vector_Dot/FP8/32/DecodeEncode")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<32>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_Cuda, 64, bfp::KernelMode::CUBLAS)
//     ->Name("Tensor/CUDA/Vector_Dot/FP8/64/DecodeEncode")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<64>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_Cuda, 128, bfp::KernelMode::CUBLAS)
//     ->Name("Tensor/CUDA/Vector_Dot/FP8/128/DecodeEncode")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<128>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_Cuda, 16, bfp::KernelMode::CUDA_MANUAL)
//     ->Name("Tensor/CUDA/Vector_Dot/FP8/16/Manual")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<16>);

<<<<<<< HEAD
// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_ManualCu_Experimental, 16)
//     ->Name("Tensor/CUDA/FP8/BlockVector_Dot_Manual_Experimental/Block16")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<16>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_ManualCu, 32)
//     ->Name("Tensor/CUDA/FP8/BlockVector_Dot_Manual/Block32")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<32>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_ManualCu_Experimental, 32)
//     ->Name("Tensor/CUDA/FP8/BlockVector_Dot_Manual_Experimental/Block32")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<32>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_ManualCu, 64)
//     ->Name("Tensor/CUDA/FP8/BlockVector_Dot_Manual/Block64")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<64>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_ManualCu_Experimental, 64)
//     ->Name("Tensor/CUDA/FP8/BlockVector_Dot_Manual_Experimental/Block64")
=======
BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_Cuda, 32, bfp::KernelMode::CUDA_MANUAL)
    ->Name("Tensor/CUDA/Vector_Dot/FP8/32/Manual")
    ->ArgNames({"N", "Block"})
    ->Apply(RegisterTensorSizes<32>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_Cuda, 64, bfp::KernelMode::CUDA_MANUAL)
//     ->Name("Tensor/CUDA/Vector_Dot/FP8/64/Manual")
>>>>>>> master
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<64>);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_Cuda, 128, bfp::KernelMode::CUDA_MANUAL)
//     ->Name("Tensor/CUDA/Vector_Dot/FP8/128/Manual")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<128>);

<<<<<<< HEAD
// BENCHMARK_TEMPLATE(BM_tensor_FP8_BlockVector_Dot_ManualCu_Experimental, 128)
//     ->Name("Tensor/CUDA/FP8/BlockVector_Dot_Manual_Experimental/Block128")
//     ->ArgNames({"N", "Block"})
//     ->Apply(RegisterTensorSizes<128>);

// BENCHMARK(BM_tensor_FP32_Vector_Dot_CuBlas)
//     ->Name("Tensor/CUDA/FP32/Vector_Dot_CuBlas")
//     ->Range(64, 1uz << 27);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_MatVecManualCu, 64)
//     ->Name("Tensor/CUDA/Matrix_Vector/FP8/Manual")
//     ->RangeMultiplier(2)
//     ->Range(256, 1uz << 15);

// BENCHMARK_TEMPLATE(BM_tensor_FP8_MatVecManualCu, 128)
//     ->Name("Tensor/CUDA/Matrix_Vector/FP8/Manual")
//     ->RangeMultiplier(2)
//     ->Range(256, 1uz << 15);
=======
BENCHMARK(BM_tensor_FP32_Vector_Dot_CuBlas)
    ->Name("Tensor/CUDA/Vector_Dot/FP32/CuBlas")
    ->RangeMultiplier(2)
    ->Range(1uz << 17, 1uz << 30);

BENCHMARK_TEMPLATE(BM_tensor_FP8_MatVec_GPU, 128, bfp::KernelMode::CUDA_MANUAL)
    ->Name("Tensor/CUDA/Matrix_Vector/FP8/128/Manual")
    ->RangeMultiplier(2)
    ->Range(1024, 16384);

// BENCHMARK(BM_tensor_FP32_MatVec_CuBlas)
//     ->Name("Tensor/CUDA/Matrix_Vector/FP32/Blas")
//     ->ArgNames({"N"})
//     ->Range(1024, 16384)
//     ->RangeMultiplier(2);
>>>>>>> master

#else
static void BM_CudaBench_NotAvailable(benchmark::State& state)
{
    state.SkipWithError("CUDA support disabled; skipping CUDA benchmarks.");
}
BENCHMARK(BM_CudaBench_NotAvailable)->Name("Tensor/CUDA/Benchmarks/NotAvailable");
#endif
