#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/utils.h"

#include <gtest/gtest.h>
#include <vector>

#if BFP_CUDA_ENABLED
#include "bfp/cu/kernel/FP8_CudaManualKernel_Vectorized.h"

#include <cuda_runtime.h>

namespace
{
    constexpr int kBlockSize = 32;
    using KernelT = bfp::cu::kernel::CudaManualKernelFloat8_Vectorized<kBlockSize>;

    void copyToDevice(const std::vector<bfp::Float8_E4M3>& host, bfp::Float8_E4M3* device)
    {
        BFP_CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(bfp::Float8_E4M3), cudaMemcpyHostToDevice));
    }

    void copyToDevice(const std::vector<float>& host, float* device)
    {
        BFP_CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    template<typename T>
    void copyToHost(const T* device, std::vector<T>& host)
    {
        BFP_CUDA_CHECK(cudaMemcpy(host.data(), device, host.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }

    TEST(CudaKernelVectorizedL1, ScaleUpdatesScaleAndBias)
    {
        KernelT kernel;
        constexpr std::size_t n = 2 * kBlockSize;
        const std::size_t blocks = n / kBlockSize;

        std::vector<float> h_scales(blocks, 1.5f);
        std::vector<float> h_biases(blocks, -0.25f);
        float* d_scales{};
        float* d_biases{};
        BFP_CUDA_CHECK(cudaMalloc(&d_scales, blocks * sizeof(float)));
        BFP_CUDA_CHECK(cudaMalloc(&d_biases, blocks * sizeof(float)));
        copyToDevice(h_scales, d_scales);
        copyToDevice(h_biases, d_biases);

        const float alpha = 2.0f;
        kernel.scale(n, &alpha, nullptr, d_scales, d_biases, /*incx=*/1);

        copyToHost(d_scales, h_scales);
        copyToHost(d_biases, h_biases);
        for (std::size_t i = 0; i < blocks; ++i)
        {
            EXPECT_FLOAT_EQ(h_scales[i], 3.0f);
            EXPECT_FLOAT_EQ(h_biases[i], -0.5f);
        }

        BFP_CUDA_CHECK(cudaFree(d_scales));
        BFP_CUDA_CHECK(cudaFree(d_biases));
    }

    TEST(CudaKernelVectorizedL1, AxpyProducesExpectedValues)
    {
        KernelT kernel;
        constexpr std::size_t n = 128;
        const std::size_t blocks = n / kBlockSize;

        std::vector<bfp::Float8_E4M3> h_x(n);
        std::vector<bfp::Float8_E4M3> h_y(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            h_x[i] = bfp::Float8_E4M3(0.5f);
            h_y[i] = bfp::Float8_E4M3(1.0f);
        }
        std::vector<float> h_scales(blocks, 1.0f);
        std::vector<float> h_biases(blocks, 0.0f);

        bfp::Float8_E4M3* d_x{};
        bfp::Float8_E4M3* d_y{};
        float* d_x_scales{};
        float* d_y_scales{};
        float* d_x_biases{};
        float* d_y_biases{};
        BFP_CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(bfp::Float8_E4M3)));
        BFP_CUDA_CHECK(cudaMalloc(&d_y, n * sizeof(bfp::Float8_E4M3)));
        BFP_CUDA_CHECK(cudaMalloc(&d_x_scales, blocks * sizeof(float)));
        BFP_CUDA_CHECK(cudaMalloc(&d_y_scales, blocks * sizeof(float)));
        BFP_CUDA_CHECK(cudaMalloc(&d_x_biases, blocks * sizeof(float)));
        BFP_CUDA_CHECK(cudaMalloc(&d_y_biases, blocks * sizeof(float)));

        copyToDevice(h_x, d_x);
        copyToDevice(h_y, d_y);
        copyToDevice(h_scales, d_x_scales);
        copyToDevice(h_scales, d_y_scales);
        copyToDevice(h_biases, d_x_biases);
        copyToDevice(h_biases, d_y_biases);

        const float alpha = 2.0f;
        kernel.axpy(n,
                    &alpha,
                    d_x,
                    d_x_scales,
                    d_x_biases,
                    /*incx=*/1,
                    d_y,
                    d_y_scales,
                    d_y_biases,
                    /*incy=*/1);

        copyToHost(d_y, h_y);
        copyToHost(d_y_biases, h_biases);
	copyToHost(d_y_scales, h_scales);

        for (std::size_t i = 0; i < n; ++i)
        {
            // Expected y = 1.0 + 2.0 * 0.5 = 2.0 (quantized to FP8)
	  EXPECT_NEAR(static_cast<float>(h_y[i])*h_scales[i/kBlockSize]+h_biases[i/kBlockSize], 2.0f, 1e-2f);
        }

        BFP_CUDA_CHECK(cudaFree(d_x));
        BFP_CUDA_CHECK(cudaFree(d_y));
        BFP_CUDA_CHECK(cudaFree(d_x_scales));
        BFP_CUDA_CHECK(cudaFree(d_y_scales));
        BFP_CUDA_CHECK(cudaFree(d_x_biases));
        BFP_CUDA_CHECK(cudaFree(d_y_biases));
    }

    TEST(CudaKernelVectorizedL1, CopyPreservesDataAndScaleBias)
    {
        KernelT kernel;
        constexpr std::size_t n = kBlockSize;
        const std::size_t blocks = n / kBlockSize;

        std::vector<bfp::Float8_E4M3> h_a(n);
        std::vector<bfp::Float8_E4M3> h_b(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            h_a[i] = bfp::Float8_E4M3(0.25f * static_cast<float>(i % 4));
            h_b[i] = bfp::Float8_E4M3(1.0f);
        }
        std::vector<float> h_scales_a(blocks, 1.0f);
        std::vector<float> h_scales_b(blocks, 2.0f);
        std::vector<float> h_biases_a(blocks, 0.0f);
        std::vector<float> h_biases_b(blocks, 0.5f);

        bfp::Float8_E4M3* d_a{};
        bfp::Float8_E4M3* d_b{};
        float* d_scales_a{};
        float* d_scales_b{};
        float* d_biases_a{};
        float* d_biases_b{};
        BFP_CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(bfp::Float8_E4M3)));
        BFP_CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(bfp::Float8_E4M3)));
        BFP_CUDA_CHECK(cudaMalloc(&d_scales_a, blocks * sizeof(float)));
        BFP_CUDA_CHECK(cudaMalloc(&d_scales_b, blocks * sizeof(float)));
        BFP_CUDA_CHECK(cudaMalloc(&d_biases_a, blocks * sizeof(float)));
        BFP_CUDA_CHECK(cudaMalloc(&d_biases_b, blocks * sizeof(float)));

        copyToDevice(h_a, d_a);
        copyToDevice(h_b, d_b);
        copyToDevice(h_scales_a, d_scales_a);
        copyToDevice(h_scales_b, d_scales_b);
        copyToDevice(h_biases_a, d_biases_a);
        copyToDevice(h_biases_b, d_biases_b);

        // Copy a -> b
        kernel.copy(n,
                    d_a,
                    d_scales_a,
                    d_biases_a,
                    /*incx=*/1,
                    d_b,
                    d_scales_b,
                    d_biases_b,
                    /*incy=*/1);

        copyToHost(d_b, h_b);
        copyToHost(d_scales_b, h_scales_b);
        copyToHost(d_biases_b, h_biases_b);
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(static_cast<float>(h_b[i]), static_cast<float>(h_a[i]), 1e-3f);
        }
        for (float s : h_scales_b) EXPECT_FLOAT_EQ(s, 1.0f);
        for (float b : h_biases_b) EXPECT_FLOAT_EQ(b, 0.0f);
    }

    TEST(CudaKernelVectorizedL1, SwapExchangesPayloadAndMetadata)
    {
        KernelT kernel;
        constexpr std::size_t n = kBlockSize;
        const std::size_t blocks = n / kBlockSize;

        std::vector<bfp::Float8_E4M3> h_a(n);
        std::vector<bfp::Float8_E4M3> h_b(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            h_a[i] = bfp::Float8_E4M3(0.25f * static_cast<float>(i % 4));
            h_b[i] = bfp::Float8_E4M3(1.0f);
        }
        std::vector<float> h_scales_a(blocks, 1.0f);
        std::vector<float> h_scales_b(blocks, 2.0f);
        std::vector<float> h_biases_a(blocks, 0.0f);
        std::vector<float> h_biases_b(blocks, 0.5f);

        bfp::Float8_E4M3* d_a{};
        bfp::Float8_E4M3* d_b{};
        float* d_scales_a{};
        float* d_scales_b{};
        float* d_biases_a{};
        float* d_biases_b{};
        BFP_CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(bfp::Float8_E4M3)));
        BFP_CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(bfp::Float8_E4M3)));
        BFP_CUDA_CHECK(cudaMalloc(&d_scales_a, blocks * sizeof(float)));
        BFP_CUDA_CHECK(cudaMalloc(&d_scales_b, blocks * sizeof(float)));
        BFP_CUDA_CHECK(cudaMalloc(&d_biases_a, blocks * sizeof(float)));
        BFP_CUDA_CHECK(cudaMalloc(&d_biases_b, blocks * sizeof(float)));

        copyToDevice(h_a, d_a);
        copyToDevice(h_b, d_b);
        copyToDevice(h_scales_a, d_scales_a);
        copyToDevice(h_scales_b, d_scales_b);
        copyToDevice(h_biases_a, d_biases_a);
        copyToDevice(h_biases_b, d_biases_b);

        kernel.swap(n,
                    d_a,
                    d_scales_a,
                    d_biases_a,
                    /*incx=*/1,
                    d_b,
                    d_scales_b,
                    d_biases_b,
                    /*incy=*/1);

        copyToHost(d_a, h_a);
        copyToHost(d_b, h_b);
        copyToHost(d_scales_a, h_scales_a);
        copyToHost(d_scales_b, h_scales_b);
        copyToHost(d_biases_a, h_biases_a);
        copyToHost(d_biases_b, h_biases_b);
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(static_cast<float>(h_a[i]), 1.0f, 1e-3f);
            EXPECT_NEAR(static_cast<float>(h_b[i]), 0.25f * static_cast<float>(i % 4), 1e-3f);
        }
        for (float s : h_scales_a) EXPECT_FLOAT_EQ(s, 2.0f);
        for (float s : h_scales_b) EXPECT_FLOAT_EQ(s, 1.0f);
        for (float b : h_biases_a) EXPECT_FLOAT_EQ(b, 0.5f);
        for (float b : h_biases_b) EXPECT_FLOAT_EQ(b, 0.0f);

        // Swap back
        BFP_CUDA_CHECK(cudaFree(d_a));
        BFP_CUDA_CHECK(cudaFree(d_b));
        BFP_CUDA_CHECK(cudaFree(d_scales_a));
        BFP_CUDA_CHECK(cudaFree(d_scales_b));
        BFP_CUDA_CHECK(cudaFree(d_biases_a));
        BFP_CUDA_CHECK(cudaFree(d_biases_b));
    }

    // TEST(CudaKernelVectorizedL1, Axpy2DMatchesFlattened)
    // {
    //     KernelT kernel;
    //     constexpr std::size_t m = kBlockSize;
    //     constexpr std::size_t n = 2; // total = 64 = 2 tensor blocks
    //     const std::size_t total = m * n;
    //     const std::size_t blocks = total / kBlockSize;

    //     std::vector<bfp::Float8_E4M3> h_x(total, bfp::Float8_E4M3(0.5f));
    //     std::vector<bfp::Float8_E4M3> h_y(total, bfp::Float8_E4M3(1.0f));
    //     std::vector<float> h_scales(blocks, 1.0f);
    //     std::vector<float> h_biases(blocks, 0.0f);

    //     bfp::Float8_E4M3* d_x{};
    //     bfp::Float8_E4M3* d_y{};
    //     float* d_x_scales{};
    //     float* d_y_scales{};
    //     float* d_x_biases{};
    //     float* d_y_biases{};
    //     BFP_CUDA_CHECK(cudaMalloc(&d_x, total * sizeof(bfp::Float8_E4M3)));
    //     BFP_CUDA_CHECK(cudaMalloc(&d_y, total * sizeof(bfp::Float8_E4M3)));
    //     BFP_CUDA_CHECK(cudaMalloc(&d_x_scales, blocks * sizeof(float)));
    //     BFP_CUDA_CHECK(cudaMalloc(&d_y_scales, blocks * sizeof(float)));
    //     BFP_CUDA_CHECK(cudaMalloc(&d_x_biases, blocks * sizeof(float)));
    //     BFP_CUDA_CHECK(cudaMalloc(&d_y_biases, blocks * sizeof(float)));

    //     copyToDevice(h_x, d_x);
    //     copyToDevice(h_y, d_y);
    //     copyToDevice(h_scales, d_x_scales);
    //     copyToDevice(h_scales, d_y_scales);
    //     copyToDevice(h_biases, d_x_biases);
    //     copyToDevice(h_biases, d_y_biases);

    //     const float alpha = 3.0f;
    //     kernel.axpy2D(m, n,
    //                   &alpha,
    //                   d_x,
    //                   d_x_scales,
    //                   d_x_biases,
    //                   /*lda=*/1,
    //                   d_y,
    //                   d_y_scales,
    //                   d_y_biases,
    //                   /*ldy=*/1);

    //     copyToHost(d_y, h_y);
    //     for (std::size_t i = 0; i < total; ++i)
    //     {
    //         EXPECT_NEAR(static_cast<float>(h_y[i]), 1.0f + alpha * 0.5f, 1e-2f);
    //     }

    //     BFP_CUDA_CHECK(cudaFree(d_x));
    //     BFP_CUDA_CHECK(cudaFree(d_y));
    //     BFP_CUDA_CHECK(cudaFree(d_x_scales));
    //     BFP_CUDA_CHECK(cudaFree(d_y_scales));
    //     BFP_CUDA_CHECK(cudaFree(d_x_biases));
    //     BFP_CUDA_CHECK(cudaFree(d_y_biases));
    // }
} // namespace
#endif // BFP_CUDA_ENABLED
