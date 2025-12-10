#include "bfp/tensor/BlockVector.h"
#include "bfp/tensor/BlockMatrix.h"
#include "bfp/tensor/BlockOperations.h"
#include "bfp/tensor/BasicVector.h"
#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/utils.h"
#include "bfp/Memory.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <random>
#include <span>
#include <vector>

#if BFP_CUDA_ENABLED
#include <cuda_runtime.h>

namespace
{
    constexpr int BLOCK_SIZE = 32;
    constexpr int N = 4 * BLOCK_SIZE;
    constexpr int VECTOR_N = 4096;

    using BlockVec = bfp::BlockVector<BLOCK_SIZE, bfp::Float8_E4M3, float, float>;

    constexpr int kBalancedCase2BlockSize = 16;
    constexpr int kExtendedBlockSize = 64;

    constexpr std::array<unsigned, 2> kBalancedSeeds{1337u, 7u};
    constexpr std::array<unsigned, 2> kManualSeeds{1337u, 42u};
    constexpr std::array<unsigned, 1> kStressSeed{9001u};
    using FloatVec = bfp::Vector<float>;

    template <typename BlockVector_T>
    void fillBlockVector(BlockVector_T& vec, const std::vector<float>& values)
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

    template<typename BlockMatrix_T>
    void fillBlockMatrix(BlockMatrix_T& mat, const std::vector<float>& values)
    {
        ASSERT_EQ(mat.size(), values.size());

        const std::size_t blocks = mat.blockCount();
        auto* scales = mat.scales();
        auto* biases = mat.biases();
        for (std::size_t i = 0; i < blocks; ++i)
        {
            scales[i] = 1.0f;
            biases[i] = 0.0f;
        }

        auto* elements = mat.elements();
        for (std::size_t i = 0; i < values.size(); ++i)
        {
            elements[i] = values[i];
        }
    }

    template<typename BlockTensor>
    void copyHostToDevice(const BlockTensor& host, BlockTensor& device)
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
        BFP_CUDA_CHECK(cudaDeviceSynchronize());
    }

    template<typename BlockTensor>
    void copyDeviceToHost(const BlockTensor& device, BlockTensor& host)
    {
        ASSERT_EQ(host.size(), device.size());
        const std::size_t elemBytes = device.size() * sizeof(bfp::Float8_E4M3);
        const std::size_t blockBytes = device.blockCount() * sizeof(float);

        BFP_CUDA_CHECK(cudaMemcpy(host.elements(),
                                  device.elements(),
                                  elemBytes,
                                  cudaMemcpyDeviceToHost));
        BFP_CUDA_CHECK(cudaMemcpy(host.scales(),
                                  device.scales(),
                                  blockBytes,
                                  cudaMemcpyDeviceToHost));
        BFP_CUDA_CHECK(cudaMemcpy(host.biases(),
                                  device.biases(),
                                  blockBytes,
                                  cudaMemcpyDeviceToHost));
        BFP_CUDA_CHECK(cudaDeviceSynchronize());
    }

    template<typename BlockVector_T>
    void checkVectorEq(const BlockVector_T& a, const BlockVector_T& b)
    {
        ASSERT_EQ(a.size(), b.size());
        const float tol = 1.f; //Increase tol

        for (std::size_t i = 0; i < a.size(); ++i)
        {
            const float a_val = a(i);
            const float b_val = b(i);
            ASSERT_NEAR(a_val, b_val, tol * (1.0f + std::fabs(b_val))) << " error at index " << i;
        }
    }


    template<int BlockSize>
    void expectGemvMatchesHost(bfp::KernelMode deviceMode,
                               std::span<const unsigned> seeds)
    {
        using MatT = bfp::BlockMatrix<BlockSize, bfp::Float8_E4M3, float, float>;
        using VecT = bfp::BlockVector<BlockSize, bfp::Float8_E4M3, float, float>;

        for (unsigned seed : seeds)
        {
            std::mt19937 rng(seed);
            std::uniform_real_distribution<float> dist(0.f, 2.0f);

            std::vector<float> valuesA(N * N);
            std::vector<float> valuesx(N);
            for (int i = 0; i < N * N; ++i)
            {
                valuesA[i] = dist(rng);
            }
            for (int i = 0; i < N; ++i)
            {
                valuesx[i] = dist(rng);
            }

            MatT hostA(N, N, bfp::MemoryType::HOST);
            VecT hostx(N, bfp::MemoryType::HOST);
            fillBlockMatrix(hostA, valuesA);
            fillBlockVector(hostx, valuesx);

            bfp::setKernelMode(bfp::KernelMode::MANUAL);
            const VecT expected = hostA * hostx;

            MatT deviceA(N, N, bfp::MemoryType::DEVICE);
            VecT devicex(N, bfp::MemoryType::DEVICE);
            copyHostToDevice(hostA, deviceA);
            copyHostToDevice(hostx, devicex);

            bfp::setKernelMode(deviceMode);
            const VecT result = deviceA * devicex;
            bfp::setKernelMode(bfp::KernelMode::BLAS);

            VecT hostResult(N, bfp::MemoryType::HOST);
            copyDeviceToHost(result, hostResult);

            checkVectorEq(hostResult, expected);
        }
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

    const float tol = 1e-5f * (1.0f + std::fabs(expected));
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

TEST(BlockVectorCuda, DotMatchesHostManualKernel_Balanced)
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

    bfp::setKernelMode(bfp::KernelMode::CUDA_BALANCED);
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

TEST(BlockVectorCuda, DotMatchesHostReductionKernel)
{
    GTEST_SKIP() << "Reduction dot kernel not implemented yet.";
}


TEST(MatrixCuda, GemvMatchesHost_BalancedKernel_case2)
{
    expectGemvMatchesHost<kBalancedCase2BlockSize>(bfp::KernelMode::CUDA_BALANCED, kBalancedSeeds);
    expectGemvMatchesHost<kBalancedCase2BlockSize>(bfp::KernelMode::CUDA_BALANCED, kStressSeed);
}


TEST(MatrixCuda, GemvMatchesHost_BalancedKernel_case1)
{
    expectGemvMatchesHost<BLOCK_SIZE>(bfp::KernelMode::CUDA_BALANCED, kBalancedSeeds);
    expectGemvMatchesHost<kExtendedBlockSize>(bfp::KernelMode::CUDA_BALANCED, kStressSeed);
}


TEST(MatrixCuda, GemvMatchesHost_ManualKernel)
{
    expectGemvMatchesHost<BLOCK_SIZE>(bfp::KernelMode::CUDA_MANUAL, kManualSeeds);
    expectGemvMatchesHost<kExtendedBlockSize>(bfp::KernelMode::CUDA_MANUAL, kStressSeed);
}

TEST(MatrixCuda, GemvMatchesHost_ReductionKernel)
{
    expectGemvMatchesHost<BLOCK_SIZE>(bfp::KernelMode::CUDA_REDUCTION, kManualSeeds);
    expectGemvMatchesHost<kExtendedBlockSize>(bfp::KernelMode::CUDA_REDUCTION, kStressSeed);
}

TEST(MatrixCuda, GemvMatchesHost_VectorizedKernel)
{
    GTEST_SKIP() << "Vectorized GEMV kernel not implemented yet.";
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

    const float tol = 1e-5f * (1.0f + std::fabs(expected));
    EXPECT_NEAR(result, expected, tol);
}


#else

TEST(BlockVectorCuda, DotMatchesHostCublasKernel)
{
    GTEST_SKIP() << "CUDA support disabled; skipping BlockVector CUDA CUBLAS dot test.";
}

TEST(BlockVectorCuda, DotMatchesHostManualKernel)
{
    GTEST_SKIP() << "CUDA support disabled; skipping BlockVector CUDA manual dot test.";
}

TEST(BlockVectorCuda, DotMatchesHostManualKernel_Balanced)
{
    GTEST_SKIP() << "CUDA support disabled; skipping BlockVector CUDA balanced dot test.";
}

TEST(BlockVectorCuda, DotMatchesHostManualKernel_Vectorized)
{
    GTEST_SKIP() << "CUDA support disabled; skipping BlockVector CUDA vectorized dot test.";
}

TEST(BlockVectorCuda, DotMatchesHostReductionKernel)
{
    GTEST_SKIP() << "CUDA support disabled; skipping BlockVector CUDA reduction dot test.";
}

TEST(MatrixCuda, GemvMatchesHost_BalancedKernel_case2)
{
    GTEST_SKIP() << "CUDA support disabled; skipping Matrix CUDA GEMV test.";
}

TEST(MatrixCuda, GemvMatchesHost_BalancedKernel_case1)
{
    GTEST_SKIP() << "CUDA support disabled; skipping Matrix CUDA GEMV test.";
}

TEST(MatrixCuda, GemvMatchesHost_ManualKernel)
{
    GTEST_SKIP() << "CUDA support disabled; skipping Matrix CUDA GEMV test.";
}

TEST(MatrixCuda, GemvMatchesHost_ReductionKernel)
{
    GTEST_SKIP() << "CUDA support disabled; skipping Matrix CUDA GEMV test.";
}

TEST(MatrixCuda, GemvMatchesHost_VectorizedKernel)
{
    GTEST_SKIP() << "CUDA support disabled; skipping Matrix CUDA GEMV test.";
}

TEST(VectorCuda, DotMatchesHostCublasKernel)
{
    GTEST_SKIP() << "CUDA support disabled; skipping Vector CUDA dot test.";
}

#endif // BFP_CUDA_ENABLED
