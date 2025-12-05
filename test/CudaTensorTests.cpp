#include "bfp/tensor/BlockVector.h"
#include "bfp/tensor/BlockOperations.h"
#include "bfp/tensor/BasicVector.h"
#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/utils.h"
#include "bfp/Memory.h"

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#if BFP_CUDA_ENABLED
#include <cuda_runtime.h>

namespace
{
    constexpr int BLOCK_SIZE = 32;
    constexpr int N = 4 * BLOCK_SIZE;
    constexpr int VECTOR_N = 4096;

    using BlockVec = bfp::BlockVector<BLOCK_SIZE, bfp::Float8_E4M3, float, float>;
    using FloatVec = bfp::Vector<float>;

    void fillBlockVector(BlockVec& vec, const std::vector<float>& values)
    {
        ASSERT_EQ(vec.size(), values.size());

        const std::size_t blocks = vec.blockCount();
        auto* scales = vec.scales();
        auto* biases = vec.biases();
        for (std::size_t i = 0; i < blocks; ++i)
        {
            scales[i] = 1.0f;
            biases[i] = 0.0f;
        }

        auto* elements = vec.elements();
        for (std::size_t i = 0; i < values.size(); ++i)
        {
            elements[i] = values[i];
        }
    }

    void copyHostToDevice(const BlockVec& host, BlockVec& device)
    {
        ASSERT_EQ(host.size(), device.size());
        const std::size_t elemBytes = host.size() * sizeof(bfp::Float8_E4M3);
        const std::size_t blockBytes = host.blockCount() * sizeof(float);

        BFP_CUDA_CHECK(cudaMemcpy(device.elements(),
                                  host.elements(),
                                  elemBytes,
                                  cudaMemcpyHostToDevice));
        BFP_CUDA_CHECK(cudaMemcpy(device.scales(),
                                  host.scales(),
                                  blockBytes,
                                  cudaMemcpyHostToDevice));
        BFP_CUDA_CHECK(cudaMemcpy(device.biases(),
                                  host.biases(),
                                  blockBytes,
                                  cudaMemcpyHostToDevice));
    }

    void fillVector(FloatVec& vec, const std::vector<float>& values)
    {
        ASSERT_EQ(vec.size(), values.size());
        std::copy(values.begin(), values.end(), vec.data());
    }

    FloatVec makeDeviceVector(int n)
    {
        auto mem = bfp::Memory<float>::alloc(n, bfp::MemoryType::DEVICE);
        return FloatVec(std::move(mem));
    }

    void copyVectorHostToDevice(const FloatVec& host, FloatVec& device)
    {
        ASSERT_EQ(host.size(), device.size());
        const std::size_t bytes = host.size() * sizeof(float);
        BFP_CUDA_CHECK(cudaMemcpy(device.data(), host.data(), bytes, cudaMemcpyHostToDevice));
    }
}

TEST(BlockVectorCuda, DotMatchesHostCublasKernel)
{
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    std::vector<float> valuesA(N);
    std::vector<float> valuesB(N);
    for (int i = 0; i < N; ++i)
    {
        valuesA[i] = dist(rng);
        valuesB[i] = dist(rng);
    }

    BlockVec hostA(N, bfp::MemoryType::HOST);
    BlockVec hostB(N, bfp::MemoryType::HOST);
    fillBlockVector(hostA, valuesA);
    fillBlockVector(hostB, valuesB);

    bfp::setKernelMode(bfp::KernelMode::BLAS);
    const float expected = hostA.dot(hostB);

    BlockVec deviceA(N, bfp::MemoryType::DEVICE);
    BlockVec deviceB(N, bfp::MemoryType::DEVICE);
    copyHostToDevice(hostA, deviceA);
    copyHostToDevice(hostB, deviceB);

    bfp::setKernelMode(bfp::KernelMode::CUBLAS);
    const float result = deviceA.dot(deviceB);
    bfp::setKernelMode(bfp::KernelMode::BLAS);

    const float tol = 1e-3f * (1.0f + std::fabs(expected));
    EXPECT_NEAR(result, expected, tol);
}

TEST(BlockVectorCuda, DotMatchesHostManualKernel)
{
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    std::vector<float> valuesA(N);
    std::vector<float> valuesB(N);
    for (int i = 0; i < N; ++i)
    {
        valuesA[i] = dist(rng);
        valuesB[i] = dist(rng);
    }

    BlockVec hostA(N, bfp::MemoryType::HOST);
    BlockVec hostB(N, bfp::MemoryType::HOST);
    fillBlockVector(hostA, valuesA);
    fillBlockVector(hostB, valuesB);

    bfp::setKernelMode(bfp::KernelMode::MANUAL);
    const float expected = hostA.dot(hostB);

    BlockVec deviceA(N, bfp::MemoryType::DEVICE);
    BlockVec deviceB(N, bfp::MemoryType::DEVICE);
    copyHostToDevice(hostA, deviceA);
    copyHostToDevice(hostB, deviceB);

    bfp::setKernelMode(bfp::KernelMode::CUDA_MANUAL);
    const float result = deviceA.dot(deviceB);
    bfp::setKernelMode(bfp::KernelMode::BLAS);

    const float tol = 2e-3f * (1.0f + std::fabs(expected));
    EXPECT_NEAR(result, expected, tol);
}

TEST(BlockVectorCuda, DotMatchesHostManualKernel_Tiled)
{
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    std::vector<float> valuesA(N);
    std::vector<float> valuesB(N);
    for (int i = 0; i < N; ++i)
    {
        valuesA[i] = dist(rng);
        valuesB[i] = dist(rng);
    }

    BlockVec hostA(N, bfp::MemoryType::HOST);
    BlockVec hostB(N, bfp::MemoryType::HOST);
    fillBlockVector(hostA, valuesA);
    fillBlockVector(hostB, valuesB);

    bfp::setKernelMode(bfp::KernelMode::MANUAL);
    const float expected = hostA.dot(hostB);

    BlockVec deviceA(N, bfp::MemoryType::DEVICE);
    BlockVec deviceB(N, bfp::MemoryType::DEVICE);
    copyHostToDevice(hostA, deviceA);
    copyHostToDevice(hostB, deviceB);

    bfp::setKernelMode(bfp::KernelMode::CUDA_TILED);
    const float result = deviceA.dot(deviceB);
    bfp::setKernelMode(bfp::KernelMode::BLAS);

    const float tol = 2e-3f * (1.0f + std::fabs(expected));
    EXPECT_NEAR(result, expected, tol);
}

TEST(BlockVectorCuda, DotMatchesHostManualKernel_Vectorized)
{
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    std::vector<float> valuesA(N);
    std::vector<float> valuesB(N);
    for (int i = 0; i < N; ++i)
    {
        valuesA[i] = dist(rng);
        valuesB[i] = dist(rng);
    }

    BlockVec hostA(N, bfp::MemoryType::HOST);
    BlockVec hostB(N, bfp::MemoryType::HOST);
    fillBlockVector(hostA, valuesA);
    fillBlockVector(hostB, valuesB);

    bfp::setKernelMode(bfp::KernelMode::MANUAL);
    const float expected = hostA.dot(hostB);

    BlockVec deviceA(N, bfp::MemoryType::DEVICE);
    BlockVec deviceB(N, bfp::MemoryType::DEVICE);
    copyHostToDevice(hostA, deviceA);
    copyHostToDevice(hostB, deviceB);

    bfp::setKernelMode(bfp::KernelMode::CUDA_VECTORISE);
    const float result = deviceA.dot(deviceB);
    bfp::setKernelMode(bfp::KernelMode::BLAS);

    const float tol = 2e-3f * (1.0f + std::fabs(expected));
    EXPECT_NEAR(result, expected, tol);
}

TEST(BlockVectorCuda, DotMatchesHostManualKernel_Optimized)
{
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    std::vector<float> valuesA(N);
    std::vector<float> valuesB(N);
    for (int i = 0; i < N; ++i)
    {
        valuesA[i] = dist(rng);
        valuesB[i] = dist(rng);
    }

    BlockVec hostA(N, bfp::MemoryType::HOST);
    BlockVec hostB(N, bfp::MemoryType::HOST);
    fillBlockVector(hostA, valuesA);
    fillBlockVector(hostB, valuesB);

    bfp::setKernelMode(bfp::KernelMode::MANUAL);
    const float expected = hostA.dot(hostB);

    BlockVec deviceA(N, bfp::MemoryType::DEVICE);
    BlockVec deviceB(N, bfp::MemoryType::DEVICE);
    copyHostToDevice(hostA, deviceA);
    copyHostToDevice(hostB, deviceB);

    bfp::setKernelMode(bfp::KernelMode::CUDA_OPT);
    const float result = deviceA.dot(deviceB);
    bfp::setKernelMode(bfp::KernelMode::BLAS);

    const float tol = 2e-3f * (1.0f + std::fabs(expected));
    EXPECT_NEAR(result, expected, tol);
}

TEST(VectorCuda, DotMatchesHostCublasKernel)
{
    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> valuesA(VECTOR_N);
    std::vector<float> valuesB(VECTOR_N);
    for (int i = 0; i < VECTOR_N; ++i)
    {
        valuesA[i] = dist(rng);
        valuesB[i] = dist(rng);
    }

    FloatVec hostA(VECTOR_N);
    FloatVec hostB(VECTOR_N);
    fillVector(hostA, valuesA);
    fillVector(hostB, valuesB);

    const float expected = hostA.dot(hostB);

    FloatVec deviceA = makeDeviceVector(VECTOR_N);
    FloatVec deviceB = makeDeviceVector(VECTOR_N);
    copyVectorHostToDevice(hostA, deviceA);
    copyVectorHostToDevice(hostB, deviceB);

    const float result = deviceA.dot(deviceB);

    const float tol = 1e-4f * (1.0f + std::fabs(expected));
    EXPECT_NEAR(result, expected, tol);
}

#else

TEST(BlockVectorCuda, DotMatchesHostCublasKernel)
{
    GTEST_SKIP() << "CUDA support disabled; skipping BlockVector CUDA dot test.";
}

TEST(BlockVectorCuda, DotMatchesHostManualKernel)
{
    GTEST_SKIP() << "CUDA support disabled; skipping BlockVector CUDA manual dot test.";
}

TEST(VectorCuda, DotMatchesHostCublasKernel)
{
    GTEST_SKIP() << "CUDA support disabled; skipping Vector CUDA dot test.";
}

#endif // BFP_CUDA_ENABLED
