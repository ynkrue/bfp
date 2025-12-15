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

    TEST(BlockMatrixAssignment, MatrixToBlockMatrixQuantization)
    {
        constexpr int BlockSize = 32;
        using ElementT = Float8_E4M3;
        using ScaleT = float;
        using BiasT = float;

        constexpr int rows = 64;
        constexpr int cols = 64;

        // ---------- create dense matrix ----------
        Matrix<float> A(rows, cols);

        for (int r = 0; r < rows; ++r)
        {
            for (int c = 0; c < cols; ++c)
            {
                // deterministic but non-trivial values
                A(r, c) = 1.f * r + 0.1f * c - 0.5f;
            }
        }

        Matrix<float> deviceA(rows, cols, bfp::MemoryType::DEVICE);

        copyBasicHostToDevice(A, deviceA);

        // ---------- quantize into block matrix ----------
        BlockMatrix<BlockSize, ElementT, ScaleT, BiasT> B(rows, cols, bfp::MemoryType::HOST);
        BlockMatrix<BlockSize, ElementT, ScaleT, BiasT> deviceB(rows, cols, bfp::MemoryType::DEVICE);
        deviceB = deviceA; // <<<<<<<<<< operator under test

        copyDeviceToHost(deviceB, B);
        // ---------- verify reconstruction ----------
        constexpr float tolerance = 2.f; // FP8 E4M3-safe

        for (int r = 0; r < rows; ++r)
        {
            for (int c = 0; c < cols; ++c)
            {
                float original = A(r, c);
                float recon = B(r, c); // uses operator()

		std::cout << original << " " << recon << "\n";

                EXPECT_NEAR(recon, original, tolerance)
                    << "Mismatch at (" << r << ", " << c << ")";
            }
        }
    }

}

#endif // BFP_CUDA_ENABLED
