#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/utils.h"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#if BFP_CUDA_ENABLED
#include "bfp/cu/scalar/Float8_E4M3_Utils.cuh"
#include <cuda_runtime.h>

namespace
{
    constexpr int THREADS_PER_BLOCK = 128;

    __global__ void fp32_to_fp8_kernel(const float* input, uint8_t* output, int n)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n)
        {
            output[idx] = bfp::cu::detail::fp32_to_fp8_device(input[idx]);
        }
    }

    __global__ void fp8_to_fp32_kernel(const uint8_t* input, float* output, int n)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n)
        {
            output[idx] = bfp::cu::detail::fp8_to_fp32_device(input[idx]);
        }
    }

    void launchEncodeKernel(const std::vector<float>& inputs, std::vector<uint8_t>& deviceResult)
    {
        if (inputs.empty())
        {
            deviceResult.clear();
            return;
        }

        deviceResult.resize(inputs.size());
        float* dInput = nullptr;
        uint8_t* dOutput = nullptr;
        const std::size_t bytesIn = inputs.size() * sizeof(float);
        const std::size_t bytesOut = deviceResult.size() * sizeof(uint8_t);
        BFP_CUDA_CHECK(cudaMalloc(&dInput, bytesIn));
        BFP_CUDA_CHECK(cudaMalloc(&dOutput, bytesOut));
        BFP_CUDA_CHECK(cudaMemcpy(dInput, inputs.data(), bytesIn, cudaMemcpyHostToDevice));

        const int blocks = (static_cast<int>(inputs.size()) + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        fp32_to_fp8_kernel<<<blocks, THREADS_PER_BLOCK>>>(dInput, dOutput, static_cast<int>(inputs.size()));
        BFP_CUDA_CHECK(cudaGetLastError());

        BFP_CUDA_CHECK(cudaMemcpy(deviceResult.data(), dOutput, bytesOut, cudaMemcpyDeviceToHost));
        BFP_CUDA_CHECK(cudaFree(dInput));
        BFP_CUDA_CHECK(cudaFree(dOutput));
    }

    void launchDecodeKernel(const std::vector<uint8_t>& raw, std::vector<float>& deviceResult)
    {
        if (raw.empty())
        {
            deviceResult.clear();
            return;
        }

        deviceResult.resize(raw.size());
        uint8_t* dInput = nullptr;
        float* dOutput = nullptr;
        const std::size_t bytesIn = raw.size() * sizeof(uint8_t);
        const std::size_t bytesOut = deviceResult.size() * sizeof(float);
        BFP_CUDA_CHECK(cudaMalloc(&dInput, bytesIn));
        BFP_CUDA_CHECK(cudaMalloc(&dOutput, bytesOut));
        BFP_CUDA_CHECK(cudaMemcpy(dInput, raw.data(), bytesIn, cudaMemcpyHostToDevice));

        const int blocks = (static_cast<int>(raw.size()) + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        fp8_to_fp32_kernel<<<blocks, THREADS_PER_BLOCK>>>(dInput, dOutput, static_cast<int>(raw.size()));
        BFP_CUDA_CHECK(cudaGetLastError());

        BFP_CUDA_CHECK(cudaMemcpy(deviceResult.data(), dOutput, bytesOut, cudaMemcpyDeviceToHost));
        BFP_CUDA_CHECK(cudaFree(dInput));
        BFP_CUDA_CHECK(cudaFree(dOutput));
    }

}

TEST(CudaFloat8Scalar, DeviceEncodeMatchesHostReference)
{
    const std::vector<float> inputs = {
        0.0f,
        -0.0f,
        1.0f,
        -1.0f,
        0.5f,
        -0.5f,
        0.25f,
        -0.25f,
        1e-4f,
        -1e-4f,
        1e-6f,
        -1e-6f,
        1000.0f,
        -1000.0f,
        2048.0f,
        -2048.0f,
        65504.0f,
        -65504.0f,
        1.0f / 512.0f,
        -1.0f / 512.0f,
        7.0f / 512.0f,
        -7.0f / 512.0f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()
    };

    std::vector<uint8_t> expected(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i)
    {
        bfp::Float8_E4M3 ref(inputs[i]);
        expected[i] = ref.value;
    }

    std::vector<uint8_t> deviceResult(expected.size());
    launchEncodeKernel(inputs, deviceResult);

    for (std::size_t i = 0; i < expected.size(); ++i)
    {
        EXPECT_EQ(deviceResult[i], expected[i]) << "encode mismatch at i=" << i;
    }
}

TEST(CudaFloat8Scalar, DeviceEncodeRandomized)
{
    constexpr int count = 4096;
    std::mt19937 rng(2024);
    std::uniform_real_distribution<float> wide(-5000.0f, 5000.0f);
    std::uniform_real_distribution<float> tiny(-1e-2f, 1e-2f);
    std::bernoulli_distribution pickTiny(0.4);

    std::vector<float> inputs(count);
    for (int i = 0; i < count; ++i)
    {
        inputs[i] = pickTiny(rng) ? tiny(rng) : wide(rng);
    }
    inputs[0] = std::numeric_limits<float>::infinity();
    inputs[1] = -std::numeric_limits<float>::infinity();
    inputs[2] = std::numeric_limits<float>::quiet_NaN();

    std::vector<uint8_t> expected(count);
    for (int i = 0; i < count; ++i)
    {
        bfp::Float8_E4M3 ref(inputs[i]);
        expected[i] = ref.value;
    }

    std::vector<uint8_t> deviceResult(expected.size());
    launchEncodeKernel(inputs, deviceResult);

    for (int i = 0; i < count; ++i)
    {
        EXPECT_EQ(deviceResult[i], expected[i]) << "encode mismatch at i=" << i;
    }
}

TEST(CudaFloat8Scalar, DeviceDecodeMatchesHostReference)
{
    const std::vector<uint8_t> raw = {
        0x00u, // +0
        0x80u, // -0
        0x38u, // +1
        0xb8u, // -1
        0x01u, // smallest denorm
        0x07u, // largest denorm
        0x08u, // smallest normal
        0x10u, // +2
        0x20u, // +4
        0x70u, // large normal
        0xf0u, // -large normal
        0x7fu, // +NaN (canonical)
        0xffu  // -NaN (canonical with sign)
    };

    std::vector<float> expected(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i)
    {
        bfp::Float8_E4M3 ref;
        ref.value = raw[i];
        expected[i] = static_cast<float>(ref);
    }

    std::vector<float> deviceResult(expected.size());
    launchDecodeKernel(raw, deviceResult);

    for (std::size_t i = 0; i < expected.size(); ++i)
    {
        const float ref = expected[i];
        const float got = deviceResult[i];
        if (std::isnan(ref))
        {
            EXPECT_TRUE(std::isnan(got)) << "decode mismatch at i=" << i;
        }
        else
        {
            const uint32_t refBits = std::bit_cast<uint32_t>(ref);
            const uint32_t gotBits = std::bit_cast<uint32_t>(got);
            EXPECT_EQ(gotBits, refBits) << "decode mismatch at i=" << i;
        }
    }
}

TEST(CudaFloat8Scalar, DeviceDecodeRandomized)
{
    constexpr int count = 4096;
    std::mt19937 rng(1337);
    std::uniform_int_distribution<int> dist(0, 255);

    std::vector<uint8_t> raw(count);
    for (int i = 0; i < count; ++i)
    {
        raw[i] = static_cast<uint8_t>(dist(rng));
    }

    std::vector<float> expected(count);
    for (int i = 0; i < count; ++i)
    {
        bfp::Float8_E4M3 ref;
        ref.value = raw[i];
        expected[i] = static_cast<float>(ref);
    }

    std::vector<float> deviceResult(expected.size());
    launchDecodeKernel(raw, deviceResult);

    for (int i = 0; i < count; ++i)
    {
        const float ref = expected[i];
        const float got = deviceResult[i];
        if (std::isnan(ref))
        {
            EXPECT_TRUE(std::isnan(got)) << "decode mismatch at i=" << i;
        }
        else
        {
            EXPECT_EQ(std::bit_cast<uint32_t>(ref), std::bit_cast<uint32_t>(got))
                << "decode mismatch at i=" << i;
        }
    }
}

#else

TEST(CudaFloat8Scalar, DeviceEncodeMatchesHostReference)
{
    GTEST_SKIP() << "CUDA support disabled; skipping Float8 encode test.";
}

TEST(CudaFloat8Scalar, DeviceEncodeRandomized)
{
    GTEST_SKIP() << "CUDA support disabled; skipping Float8 encode test.";
}

TEST(CudaFloat8Scalar, DeviceDecodeMatchesHostReference)
{
    GTEST_SKIP() << "CUDA support disabled; skipping Float8 decode test.";
}

TEST(CudaFloat8Scalar, DeviceDecodeRandomized)
{
    GTEST_SKIP() << "CUDA support disabled; skipping Float8 decode test.";
}

#endif // BFP_CUDA_ENABLED
