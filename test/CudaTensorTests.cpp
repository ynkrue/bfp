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
    using BlockMat = bfp::BlockMatrix<BLOCK_SIZE, bfp::Float8_E4M3, float, float>;
    using FloatVec = bfp::Vector<float>;

    void fillBlockVector(BlockVec& vec, const std::vector<float>& values)
    {
        ASSERT_EQ(vec.size(), values.size());

        const std::size_t blocks = vec.blockCount();
        auto* scales = vec.scales();
        auto* biases = vec.biases();
        auto* elements = vec.elements();

        // Quantize each block using max-abs scaling
        for (std::size_t block_idx = 0; block_idx < blocks; ++block_idx)
        {
            const std::size_t block_start = block_idx * BLOCK_SIZE;
            const std::size_t block_end = std::min(block_start + BLOCK_SIZE, values.size());
            
            // Compute max absolute value in this block
            float max_abs = 0.0f;
            for (std::size_t i = block_start; i < block_end; ++i)
            {
                max_abs = std::max(max_abs, std::fabs(values[i]));
            }
            
            scales[block_idx] = (max_abs == 0.0f) ? 1.0f : max_abs;
            biases[block_idx] = 0.0f;
            
            // Quantize values in this block
            const float inv_scale = 1.0f / scales[block_idx];
            for (std::size_t i = block_start; i < block_end; ++i)
            {
                elements[i] = static_cast<bfp::Float8_E4M3>(std::nearbyint(values[i] * inv_scale));
            }
        }
    }

    void fillBlockMatrix(BlockMat& mat, const std::vector<float>& values)
    {
        ASSERT_EQ(mat.size(), values.size());

        const std::size_t blocks = mat.blockCount();
        auto* scales = mat.scales();
        auto* biases = mat.biases();
        auto* elements = mat.elements();

        // Quantize each block using max-abs scaling
        for (std::size_t block_idx = 0; block_idx < blocks; ++block_idx)
        {
            const std::size_t block_start = block_idx * BLOCK_SIZE * BLOCK_SIZE;
            const std::size_t block_end = std::min(block_start + BLOCK_SIZE * BLOCK_SIZE, values.size());
            
            // Compute max absolute value in this block
            float max_abs = 0.0f;
            for (std::size_t i = block_start; i < block_end; ++i)
            {
                max_abs = std::max(max_abs, std::fabs(values[i]));
            }
            
            scales[block_idx] = (max_abs == 0.0f) ? 1.0f : max_abs;
            biases[block_idx] = 0.0f;
            
            // Quantize values in this block
            const float inv_scale = 1.0f / scales[block_idx];
            for (std::size_t i = block_start; i < block_end; ++i)
            {
                elements[i] = static_cast<bfp::Float8_E4M3>(std::nearbyint(values[i] * inv_scale));
            }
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


    void checkMatrixEq(const BlockMat& A, const BlockMat& B)
    {
        ASSERT_EQ(A.rows(), B.rows());
        ASSERT_EQ(A.cols(), B.cols());
        const float tol = 1e-3f;

        for (std::size_t i = 0; i < A.rows(); ++i)
        {
            for(std::size_t j = 0; j < A.cols(); ++j)
            {
                const float a_val = A(i, j);
                const float b_val = B(i, j);
                ASSERT_NEAR(a_val, b_val, tol * (1.0f + std::fabs(b_val)));
            }
        }
    }


    void checkVectorEq(const BlockVec& a, const BlockVec& b)
    {
        ASSERT_EQ(a.size(), b.size());
        const float tol = 1e-3f;

        for (std::size_t i = 0; i < a.size(); ++i)
        {
            const float a_val = a(i);
            const float b_val = b(i);
            ASSERT_NEAR(a_val, b_val, tol * (1.0f + std::fabs(b_val))) << " error at index " << i;
        }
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


TEST(MatrixCuda, GemvMatchesHost_BalancedKernel)
{
    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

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

    BlockMat hostA(N, N, bfp::MemoryType::HOST);
    BlockVec hostx(N, bfp::MemoryType::HOST);
    fillBlockMatrix(hostA, valuesA);
    fillBlockVector(hostx, valuesx);

    bfp::setKernelMode(bfp::KernelMode::MANUAL);
    const BlockVec expected = hostA * hostx;

    BlockMat deviceA(N, N, bfp::MemoryType::DEVICE);
    BlockVec devicex(N, bfp::MemoryType::DEVICE);
    copyHostToDevice(hostA, deviceA);
    copyHostToDevice(hostx, devicex);
    //__syncthreads();

    bfp::setKernelMode(bfp::KernelMode::CUDA_BALANCED);
    const BlockVec result = deviceA * devicex;
    bfp::setKernelMode(bfp::KernelMode::BLAS);

    checkVectorEq(result, expected);
}


TEST(MatrixCuda, GemvMatchesHost_ManualKernel)
{
    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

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

    BlockMat hostA(N, N, bfp::MemoryType::HOST);
    BlockVec hostx(N, bfp::MemoryType::HOST);
    fillBlockMatrix(hostA, valuesA);
    fillBlockVector(hostx, valuesx);

    bfp::setKernelMode(bfp::KernelMode::MANUAL);
    const BlockVec expected = hostA * hostx;

    BlockMat deviceA(N, N, bfp::MemoryType::DEVICE);
    BlockVec devicex(N, bfp::MemoryType::DEVICE);
    copyHostToDevice(hostA, deviceA);
    copyHostToDevice(hostx, devicex);

    bfp::setKernelMode(bfp::KernelMode::CUDA_MANUAL);
    const BlockVec result = deviceA * devicex;
    bfp::setKernelMode(bfp::KernelMode::BLAS);

    checkVectorEq(result, expected);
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

    const float tol = 1e-6f * (1.0f + std::fabs(expected));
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
