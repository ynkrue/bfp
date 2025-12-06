#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <random>

#include "bfp/Memory.h"
#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/tensor/BlockVector.h"
#include "bfp/utils.h"

#if BFP_CUDA_ENABLED

#include <cuda_runtime.h>

#include "bfp/cu/kernel/FP8_CudaManualKernel_Optimized.h"

namespace
{
    template<int BlockSize>
    using BlockVec = bfp::BlockVector<BlockSize, bfp::Float8_E4M3, float, float>;

    static std::mt19937 gen(1337);
    static std::uniform_real_distribution<float> distrib(1.0f, 3.0f);

    template<int BlockSize>
    void fillBlockVector(BlockVec<BlockSize>& vec)
    {
        auto* elements = vec.elements();
        auto* scales = vec.scales();
        auto* biases = vec.biases();

        for (std::size_t i = 0; i < vec.size(); ++i)
        {
            elements[i] = distrib(gen);
        }

        const std::size_t blockCount = vec.blockCount();
        for (std::size_t i = 0; i < blockCount; ++i)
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
    void runOptDot(std::size_t n,
                   const BlockVec<BlockSize>& deviceA,
                   const BlockVec<BlockSize>& deviceB,
                   float* workspace,
                   std::size_t workspace_count)
    {
        assert(workspace);
        const std::size_t required = bfp::cu::kernel::opt::requiredWorkspaceSize<BlockSize>(n);
        (void)workspace_count;
        assert(workspace_count >= required);

        bfp::cu::kernel::opt::launchDotKernelOpt<BlockSize>(n,
                                                            deviceA.elements(),
                                                            deviceA.scales(),
                                                            deviceA.biases(),
                                                            deviceB.elements(),
                                                            deviceB.scales(),
                                                            deviceB.biases(),
                                                            workspace);

        BFP_CUDA_CHECK(cudaDeviceSynchronize());
    }
} // namespace

int main()
{
    try
    {
        constexpr int BlockSize = 32;
        constexpr std::size_t N = static_cast<std::size_t>(1) << 30;
        constexpr int WarmupIterations = 5;
        constexpr int ProfileIterations = 3;

        std::cout << "FP8 optimized dot profile (block size " << BlockSize << ")\n";
        std::cout << "Vector length: " << N << "\n";
        std::cout << "Warmup iterations: " << WarmupIterations
                  << ", profiled iterations: " << ProfileIterations << "\n";

        BlockVec<BlockSize> hostA(N, bfp::MemoryType::HOST);
        BlockVec<BlockSize> hostB(N, bfp::MemoryType::HOST);
        fillBlockVector(hostA);
        fillBlockVector(hostB);

        BlockVec<BlockSize> deviceA(N, bfp::MemoryType::DEVICE);
        BlockVec<BlockSize> deviceB(N, bfp::MemoryType::DEVICE);
        copyHostToDevice(hostA, deviceA);
        copyHostToDevice(hostB, deviceB);

        const std::size_t workspace_count =
            bfp::cu::kernel::opt::requiredWorkspaceSize<BlockSize>(N);
        float* workspace = nullptr;
        BFP_CUDA_CHECK(cudaMalloc(&workspace, workspace_count * sizeof(float)));

        for (int i = 0; i < WarmupIterations; ++i)
        {
            runOptDot<BlockSize>(N, deviceA, deviceB, workspace, workspace_count);
        }

        for (int i = 0; i < ProfileIterations; ++i)
        {
            runOptDot<BlockSize>(N, deviceA, deviceB, workspace, workspace_count);
            std::cout << "Profile iteration " << (i + 1) << " complete.\n";
        }

        BFP_CUDA_CHECK(cudaFree(workspace));

        return EXIT_SUCCESS;
    }
    catch (const std::exception& ex)
    {
        std::cerr << "dot_profile failed: " << ex.what() << '\n';
        return EXIT_FAILURE;
    }
}

#else

int main()
{
    std::fprintf(stderr, "CUDA support disabled; dot_profile is unavailable.\n");
    return 0;
}

#endif
