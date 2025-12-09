#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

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

    struct TimingStats
    {
        double minMs;
        double maxMs;
        double avgMs;
        double throughputGBs;
    };

    static std::mt19937 gen(42);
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
    TimingStats measureDotForSize(std::size_t n, int warmupIters, int timedIters)
    {
        BlockVec<BlockSize> hostA(n, bfp::MemoryType::HOST);
        BlockVec<BlockSize> hostB(n, bfp::MemoryType::HOST);
        fillBlockVector<BlockSize>(hostA);
        fillBlockVector<BlockSize>(hostB);

        BlockVec<BlockSize> deviceA(n, bfp::MemoryType::DEVICE);
        BlockVec<BlockSize> deviceB(n, bfp::MemoryType::DEVICE);
        copyHostToDevice(hostA, deviceA);
        copyHostToDevice(hostB, deviceB);

        const std::size_t workspaceCount =
            bfp::cu::kernel::opt::requiredWorkspaceSize<BlockSize>(n);
        float* workspace = nullptr;
        BFP_CUDA_CHECK(cudaMalloc(&workspace, workspaceCount * sizeof(float)));

        cudaEvent_t start{};
        cudaEvent_t stop{};
        BFP_CUDA_CHECK(cudaEventCreate(&start));
        BFP_CUDA_CHECK(cudaEventCreate(&stop));

        const auto runKernel = [&]()
        {
            BFP_CUDA_CHECK(cudaEventRecord(start));
            bfp::cu::kernel::opt::launchDotKernelOpt<BlockSize>(n,
                                                                deviceA.elements(),
                                                                deviceA.scales(),
                                                                deviceA.biases(),
                                                                deviceB.elements(),
                                                                deviceB.scales(),
                                                                deviceB.biases(),
                                                                workspace);
            BFP_CUDA_CHECK(cudaEventRecord(stop));
            BFP_CUDA_CHECK(cudaEventSynchronize(stop));
            float elapsedMs = 0.0f;
            BFP_CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, start, stop));
            return elapsedMs;
        };

        for (int i = 0; i < warmupIters; ++i)
        {
            runKernel();
        }

        std::vector<float> times;
        times.reserve(static_cast<std::size_t>(timedIters));
        for (int i = 0; i < timedIters; ++i)
        {
            times.emplace_back(runKernel());
        }

        BFP_CUDA_CHECK(cudaEventDestroy(start));
        BFP_CUDA_CHECK(cudaEventDestroy(stop));
        BFP_CUDA_CHECK(cudaFree(workspace));

        const auto [minIt, maxIt] = std::minmax_element(times.begin(), times.end());
        const double avg = std::accumulate(times.begin(), times.end(), 0.0) /
                           static_cast<double>(times.size());

        const double blockCount = static_cast<double>(deviceA.blockCount());
        const double bytesPerVector = static_cast<double>(n) * sizeof(bfp::Float8_E4M3) +
                                      2.0 * blockCount * sizeof(float);
        const double bytesProcessed = 2.0 * bytesPerVector;
        const double throughput = bytesProcessed / (avg * 1e6);

        return TimingStats{
            .minMs = static_cast<double>(*minIt),
            .maxMs = static_cast<double>(*maxIt),
            .avgMs = avg,
            .throughputGBs = throughput,
        };
    }
} // namespace

int main()
{
    constexpr int BlockSize = 32;
    constexpr int WarmupIters = 10;
    constexpr int TimedIters = 50;

    std::cout << "FP8 optimized kernel dot benchmark (block size " << BlockSize << ")\n";
    std::cout << "Warmup iterations: " << WarmupIters << ", timed iterations: "
              << TimedIters << "\n\n";
    std::cout << "          N    Min [ms]    Max [ms]    Avg [ms]  Throughput [GB/s]\n";

    for (int64_t n = (int64_t{1} << 17); n <= (int64_t{1} << 30); n <<= 1)
    {
        const auto stats =
            measureDotForSize<BlockSize>(static_cast<std::size_t>(n), WarmupIters, TimedIters);
        std::printf("%12lld %12.3f %12.3f %12.3f %18.3f\n",
                    static_cast<long long>(n),
                    stats.minMs,
                    stats.maxMs,
                    stats.avgMs,
                    stats.throughputGBs);
    }

    return 0;
}

#else

int main()
{
    std::fprintf(stderr, "CUDA support disabled; bench_dot not available.\n");
    return 0;
}

#endif
