#include "bfp/kernel/FP8_ManualKernel.h"
#include "bfp/scalar/Float8_E4M3.h"

#include <gtest/gtest.h>

#include <vector>

namespace
{
    constexpr int kBlockSize = 32; // Manual kernel assumes BlockSize % 16 == 0
    using KernelT = bfp::kernel::ManualKernelFloat8<kBlockSize>;

    TEST(HostKernelL1, ScaleUpdatesScaleAndBias)
    {
        KernelT kernel;
        constexpr std::size_t n = 2 * kBlockSize;
        const std::size_t blocks = n / kBlockSize;

        std::vector<float> scales(blocks, 1.5f);
        std::vector<float> biases(blocks, -0.25f);
        const float alpha = 2.0f;

        kernel.scale(n,
                     &alpha,
                     nullptr,
                     scales.data(),
                     biases.data(),
                     /*incx=*/1);

        for (std::size_t i = 0; i < blocks; ++i)
        {
            EXPECT_FLOAT_EQ(scales[i], 3.0f);
            EXPECT_FLOAT_EQ(biases[i], -0.5f);
        }
    }

    TEST(HostKernelL1, AxpyProducesExpectedValues)
    {
        KernelT kernel;
        constexpr std::size_t n = kBlockSize;
        const std::size_t blocks = n / kBlockSize;

        std::vector<bfp::Float8_E4M3> x(n, bfp::Float8_E4M3(0.5f));
        std::vector<bfp::Float8_E4M3> y(n, bfp::Float8_E4M3(1.0f));
        std::vector<float> scales(blocks, 1.0f);
        std::vector<float> biases(blocks, 0.0f);
        const float alpha = 2.0f;

        kernel.axpy(n,
                    &alpha,
                    x.data(),
                    scales.data(),
                    biases.data(),
                    /*incx=*/1,
                    y.data(),
                    scales.data(),
                    biases.data(),
                    /*incy=*/1);

        for (std::size_t i = 0; i < n; ++i)
        {
            // Expected y = 1.0 + 2.0 * 0.5 = 2.0 (quantized to FP8)
            EXPECT_NEAR(static_cast<float>(y[i]), 2.0f, 1e-2f);
        }
    }

    TEST(HostKernelL1, CopyPreservesDataAndScaleBias)
    {
        KernelT kernel;
        constexpr std::size_t n = kBlockSize;
        const std::size_t blocks = n / kBlockSize;

        std::vector<bfp::Float8_E4M3> a(n);
        std::vector<bfp::Float8_E4M3> b(n, bfp::Float8_E4M3(1.0f));
        for (std::size_t i = 0; i < n; ++i)
        {
            a[i] = bfp::Float8_E4M3(0.25f * static_cast<float>(i % 4));
        }
        std::vector<float> scales_a(blocks, 1.0f);
        std::vector<float> scales_b(blocks, 2.0f);
        std::vector<float> biases_a(blocks, 0.0f);
        std::vector<float> biases_b(blocks, 0.5f);

        kernel.copy(n,
                    a.data(),
                    scales_a.data(),
                    biases_a.data(),
                    /*incx=*/1,
                    b.data(),
                    scales_b.data(),
                    biases_b.data(),
                    /*incy=*/1);

        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(static_cast<float>(b[i]), static_cast<float>(a[i]), 1e-3f);
        }
        for (float s : scales_b) EXPECT_FLOAT_EQ(s, 1.0f);
        for (float bval : biases_b) EXPECT_FLOAT_EQ(bval, 0.0f);
    }

    TEST(HostKernelL1, SwapExchangesPayloadAndMetadata)
    {
        KernelT kernel;
        constexpr std::size_t n = kBlockSize;
        const std::size_t blocks = n / kBlockSize;

        std::vector<bfp::Float8_E4M3> a(n);
        std::vector<bfp::Float8_E4M3> b(n, bfp::Float8_E4M3(1.0f));
        for (std::size_t i = 0; i < n; ++i)
        {
            a[i] = bfp::Float8_E4M3(0.25f * static_cast<float>(i % 4));
        }
        std::vector<float> scales_a(blocks, 1.0f);
        std::vector<float> scales_b(blocks, 2.0f);
        std::vector<float> biases_a(blocks, 0.0f);
        std::vector<float> biases_b(blocks, 0.5f);

        kernel.swap(n,
                    a.data(),
                    scales_a.data(),
                    biases_a.data(),
                    /*incx=*/1,
                    b.data(),
                    scales_b.data(),
                    biases_b.data(),
                    /*incy=*/1);

        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(static_cast<float>(a[i]), 1.0f, 1e-3f);
            EXPECT_NEAR(static_cast<float>(b[i]), 0.25f * static_cast<float>(i % 4), 1e-3f);
        }
        for (float s : scales_a) EXPECT_FLOAT_EQ(s, 2.0f);
        for (float s : scales_b) EXPECT_FLOAT_EQ(s, 1.0f);
        for (float bval : biases_a) EXPECT_FLOAT_EQ(bval, 0.5f);
        for (float bval : biases_b) EXPECT_FLOAT_EQ(bval, 0.0f);
    }

    TEST(HostKernelL1, Axpy2DMatchesFlattened)
    {
        KernelT kernel;
        constexpr std::size_t m = kBlockSize;
        constexpr std::size_t n = 2; // total = 64 = 2 tensor blocks
        const std::size_t total = m * n;
        const std::size_t blocks = total / kBlockSize;

        std::vector<bfp::Float8_E4M3> x(total, bfp::Float8_E4M3(0.5f));
        std::vector<bfp::Float8_E4M3> y(total, bfp::Float8_E4M3(1.0f));
        std::vector<float> scales(blocks, 1.0f);
        std::vector<float> biases(blocks, 0.0f);
        const float alpha = 3.0f;

        kernel.axpy2D(m, n,
                      &alpha,
                      x.data(),
                      scales.data(),
                      biases.data(),
                      /*lda=*/m,
                      y.data(),
                      scales.data(),
                      biases.data(),
                      /*ldy=*/m);

        for (std::size_t i = 0; i < total; ++i)
        {
            EXPECT_NEAR(static_cast<float>(y[i]), 1.0f + alpha * 0.5f, 1e-2f);
        }
    }
} // namespace
