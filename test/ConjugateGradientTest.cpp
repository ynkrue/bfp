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
    using namespace bfp;

    template<typename BasicTensor>
    void copyBasicHostToDevice(const BasicTensor& host, BasicTensor& device)
    {
        ASSERT_EQ(host.size(), device.size());
        const std::size_t elemBytes = host.size() * sizeof(float);

        BFP_CUDA_CHECK(cudaMemcpy(device.data(),
                                  host.data(),
                                  elemBytes,
                                  cudaMemcpyHostToDevice));
        BFP_CUDA_CHECK(cudaDeviceSynchronize());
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

    constexpr float kRelTol = 5e-2f;
    constexpr float kAbsTol = 1e-3f;

    static std::mt19937 gen(123);
    static std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    using FloatVec = bfp::Vector<float>;
    using FloatMat = bfp::Matrix<float>;

    template<int B>
    using BlockVec = bfp::BlockVector<B, bfp::Float8_E4M3, float, float>;

    template<int B>
    using BlockMat = bfp::BlockMatrix<B, bfp::Float8_E4M3, float, float>;

    void fill(FloatVec& v)
    {
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = dist(gen);
    }

    void fill(FloatMat& A)
    {
        for (size_t i = 0; i < A.rows(); ++i)
            for (size_t j = 0; j < A.cols(); ++j)
                A(i, j) = dist(gen);
    }

    float relL2(const FloatVec& a, const FloatVec& b)
    {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            double d = double(a[i]) - double(b[i]);
            num += d * d;
            den += double(b[i]) * double(b[i]);
        }
        return std::sqrt(num / den);
    }

    TEST(FP8_GPU_SingleOps, VectorQuantization)
    {
        constexpr int N = 256;
        constexpr int B = 32;

        FloatVec x_host(N);
        fill(x_host);

        FloatVec x_dev(N, bfp::MemoryType::DEVICE);
        copyBasicHostToDevice(x_host, x_dev);

        BlockVec<B> x_fp8(N, bfp::MemoryType::DEVICE);
        BlockVec<B> x_fp8_host(N, bfp::MemoryType::DEVICE);

        bfp::setKernelMode(bfp::KernelMode::CUDA_VECTORISE);
        x_fp8 = x_dev;
        cudaDeviceSynchronize();

        copyDeviceToHost(x_fp8, x_fp8_host);

        FloatVec x_back(N);
        for (int i = 0; i < N; ++i)
            x_back[i] = x_fp8(i); // ✅ correct dequant path

        EXPECT_LT(relL2(x_back, x_host), kRelTol);
    }

    TEST(FP8_GPU_SingleOps, DotProduct)
    {
        constexpr int N = 256;
        constexpr int B = 32;

        FloatVec a_host(N), b_host(N);
        fill(a_host);
        fill(b_host);

        FloatVec a_dev(N, bfp::MemoryType::DEVICE);
        FloatVec b_dev(N, bfp::MemoryType::DEVICE);
        copyBasicHostToDevice(a_host, a_dev);
        copyBasicHostToDevice(b_host, b_dev);

        BlockVec<B> a_fp8(N, bfp::MemoryType::DEVICE);
        BlockVec<B> b_fp8(N, bfp::MemoryType::DEVICE);

        bfp::setKernelMode(bfp::KernelMode::CUDA_VECTORISE);
        a_fp8 = a_dev;
        b_fp8 = b_dev;

        float fp8_dot = a_fp8.dot(b_fp8);
        cudaDeviceSynchronize();

        float ref = 0.f;
        for (int i = 0; i < N; ++i)
            ref += a_host[i] * b_host[i];

        EXPECT_NEAR(fp8_dot, ref, std::abs(ref) * kRelTol + kAbsTol);
    }
    TEST(FP8_GPU_SingleOps, Axpy)
    {
        constexpr int N = 256;
        constexpr int B = 32;

        FloatVec x_host(N), y_host(N), y_ref(N);
        fill(x_host);
        fill(y_host);
        y_ref = y_host;

        float alpha = 0.25f;
        for (int i = 0; i < N; ++i)
            y_ref[i] += alpha * x_host[i];

        FloatVec x_dev(N, bfp::MemoryType::DEVICE);
        FloatVec y_dev(N, bfp::MemoryType::DEVICE);
        copyBasicHostToDevice(x_host, x_dev);
        copyBasicHostToDevice(y_host, y_dev);

        BlockVec<B> x_fp8(N, bfp::MemoryType::DEVICE);
        BlockVec<B> y_fp8(N, bfp::MemoryType::DEVICE);

        bfp::setKernelMode(bfp::KernelMode::CUDA_VECTORISE);
        x_fp8 = x_dev;
        y_fp8 = y_dev;

        bfp::axpy(alpha, x_fp8, y_fp8);
        cudaDeviceSynchronize();

        FloatVec y_out(N);
        for (int i = 0; i < N; ++i)
            y_out[i] = y_fp8(i); // ✅ element access

        EXPECT_LT(relL2(y_out, y_ref), kRelTol);
    }

    TEST(FP8_GPU_SingleOps, Scale)
    {
        constexpr int N = 256;
        constexpr int B = 32;

        FloatVec x_host(N), ref(N);
        fill(x_host);

        float beta = -0.75f;
        for (int i = 0; i < N; ++i)
            ref[i] = beta * x_host[i];

        FloatVec x_dev(N, bfp::MemoryType::DEVICE);
        copyBasicHostToDevice(x_host, x_dev);

        BlockVec<B> x_fp8(N, bfp::MemoryType::DEVICE);

        bfp::setKernelMode(bfp::KernelMode::CUDA_VECTORISE);
        x_fp8 = x_dev;
        bfp::scale(beta, x_fp8);
        cudaDeviceSynchronize();

        FloatVec out(N);
        for (int i = 0; i < N; ++i)
            out[i] = x_fp8(i);

        EXPECT_LT(relL2(out, ref), kRelTol);
    }
    TEST(FP8_GPU_SingleOps, MatVec)
    {
        constexpr int N = 128;
        constexpr int B = 32;

        FloatMat A_host(N, N);
        FloatVec x_host(N), y_ref(N);
        fill(A_host);
        fill(x_host);

        for (int i = 0; i < N; ++i)
        {
            y_ref[i] = 0.f;
            for (int j = 0; j < N; ++j)
                y_ref[i] += A_host(i, j) * x_host[j];
        }

        FloatMat A_dev(N, N, bfp::MemoryType::DEVICE);
        FloatVec x_dev(N, bfp::MemoryType::DEVICE);
        copyBasicHostToDevice(A_host, A_dev);
        copyBasicHostToDevice(x_host, x_dev);

        BlockMat<B> A_fp8(N, N, bfp::MemoryType::DEVICE);
        BlockVec<B> x_fp8(N, bfp::MemoryType::DEVICE);
        BlockVec<B> y_fp8(N, bfp::MemoryType::DEVICE);

        bfp::setKernelMode(bfp::KernelMode::CUDA_VECTORISE);
        A_fp8 = A_dev;
        x_fp8 = x_dev;
        y_fp8 = A_fp8 * x_fp8;
        cudaDeviceSynchronize();

        FloatVec y_out(N);
        for (int i = 0; i < N; ++i)
            y_out[i] = y_fp8(i);

        EXPECT_LT(relL2(y_out, y_ref), kRelTol);
    }

}

#endif // BFP_CUDA_ENABLED
