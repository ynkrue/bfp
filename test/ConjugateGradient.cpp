#include <array>
#include <random>
#include <cassert>
#include <cstdint>
#include <utility>

#include "benchmark/benchmark.h"

#include "bfp/Tensor.h"
#include "bfp/Memory.h"
#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/utils.h"

#if BFP_CUDA_ENABLED
#include <cuda_runtime.h>
#include <cusolverDn.h>

namespace
{
    template<int BlockSize>
    using BlockVec = bfp::BlockVector<BlockSize, bfp::Float8_E4M3, float, float>;
    template<int BlockSize>
    using BlockMat = bfp::BlockMatrix<BlockSize, bfp::Float8_E4M3, float, float>;
    using FloatVec = bfp::Vector<float>;
    using FloatMat = bfp::Matrix<float>;

    constexpr int kCGRangeMin = 512;
    constexpr int kCGRangeMax = 4096 / 2;

    void ApplyCGSizes(benchmark::internal::Benchmark* bench)
    {
        bench->RangeMultiplier(2);
        bench->Range(kCGRangeMin, kCGRangeMax);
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

    template<typename BasicTensor>
    void copyBasicDeviceToHost(const BasicTensor& device, BasicTensor& host)
    {
        ASSERT_EQ(host.size(), device.size());
        const std::size_t elemBytes = host.size() * sizeof(float);

        BFP_CUDA_CHECK(cudaMemcpy(host.data(),
                                  device.data(),
                                  elemBytes,
                                  cudaMemcpyDeviceToHost));
        BFP_CUDA_CHECK(cudaDeviceSynchronize());
    }

    float computeRelativeL2(const FloatVec& a,
                            const FloatVec& b)
    {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            double d = double(a[i]) - double(b[i]);
            num += d * d;
            den += double(b[i]) * double(b[i]);
        }
        return float(std::sqrt(num / den));
    }

    template<size_t BlockSize>
    float computeRelativeL2Error(
        const BlockVec<BlockSize>& a,
        const FloatVec& b)
    {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            double d = double(a(i)) - double(b[i]);
            num += d * d;
            den += double(b[i]) * double(b[i]);
        }
        return float(std::sqrt(num / den));
    }

    static std::mt19937 gen(21330324);
    static std::uniform_real_distribution<float> distrib(-0.5f, 0.5f);

    void randomOrthonormal(FloatMat& Q)
    {
        const size_t N = Q.rows();
        std::normal_distribution<float> normal(0.f, 1.f);

        // Fill with Gaussian noise
        for (size_t i = 0; i < N; ++i)
            for (size_t j = 0; j < N; ++j)
                Q(i, j) = normal(gen);

        // Gram–Schmidt (simple but OK for testing)
        for (size_t i = 0; i < N; ++i)
        {
            for (size_t j = 0; j < i; ++j)
            {
                float dot = 0.f;
                for (size_t k = 0; k < N; ++k)
                    dot += Q(k, i) * Q(k, j);
                for (size_t k = 0; k < N; ++k)
                    Q(k, i) -= dot * Q(k, j);
            }

            float norm = 0.f;
            for (size_t k = 0; k < N; ++k)
                norm += Q(k, i) * Q(k, i);
            norm = std::sqrt(norm);

            for (size_t k = 0; k < N; ++k)
                Q(k, i) /= norm;
        }
    }

    void fillSPDWithConditionNumber(FloatMat& A, float kappa)
    {
        const size_t N = A.rows();
        FloatMat Q(N, N);
        randomOrthonormal(Q);

        std::vector<float> lambda(N);
        float lambda_min = 1.0f;
        float lambda_max = kappa * lambda_min;

        for (size_t i = 0; i < N; ++i)
        {
            float t = float(i) / float(N - 1);
            // log spacing of EigenValues
            lambda[i] = lambda_min * std::pow(lambda_max / lambda_min, t);
        }

        // A = Q Λ Qᵀ
        for (size_t i = 0; i < N; ++i)
            for (size_t j = 0; j < N; ++j)
            {
                float sum = 0.f;
                for (size_t k = 0; k < N; ++k)
                    sum += Q(i, k) * lambda[k] * Q(j, k);
                A(i, j) = sum;
            }
    }

    void fillVectorFloat(FloatVec& v)
    {
        const size_t N = v.size();
        for (size_t i = 0; i < N; ++i)
            v[i] = distrib(gen);
    }

    template<size_t BlockSize, bfp::KernelMode Mode>
    static void BM_tensor_FP8_CG_GPU(benchmark::State& state)
    {
        const size_t N = state.range(0);
        const int maxIters = 25;
        float tol = 5.e-3f;

        // --- Create FP32 reference solution ---
        FloatMat A_fp32_host(N, N);
        FloatVec x_ref_host(N);
        fillSPDWithConditionNumber(A_fp32_host, 3.f); // fill A with SPD matrix with condition number

        fillVectorFloat(x_ref_host); // fill x_ref with some values

        FloatMat A_fp32(N, N, bfp::MemoryType::DEVICE);
        FloatVec x_ref(N, bfp::MemoryType::DEVICE);
        FloatVec b(N, bfp::MemoryType::DEVICE);

        copyBasicHostToDevice(A_fp32_host, A_fp32);
        copyBasicHostToDevice(x_ref_host, x_ref);

        bfp::setKernelMode(bfp::KernelMode::CUBLAS);
        b = A_fp32 * x_ref; // initalise b with reference x

        // --- Convert to FP8 block matrices ---
        BlockMat<BlockSize> A_block(N, N, bfp::MemoryType::DEVICE);
        BlockVec<BlockSize> b_block(N, bfp::MemoryType::DEVICE);
        BlockVec<BlockSize> x_block(N, bfp::MemoryType::DEVICE); // solution
        BlockVec<BlockSize> r(N, bfp::MemoryType::DEVICE);
        BlockVec<BlockSize> p(N, bfp::MemoryType::DEVICE);
        BlockVec<BlockSize> Ap(N, bfp::MemoryType::DEVICE);

        // Assign FP32 -> FP8 (uses per-block quantization)
        A_block = A_fp32;
        b_block = b;

        BlockVec<BlockSize> b_block_host(N); // blocked RHS
        FloatVec b_host(N);                  // normal RHS
        copyDeviceToHost(b_block, b_block_host);
        copyBasicDeviceToHost(b, b_host);

        // Compute error against FP32 reference
        float errInitalRHS = computeRelativeL2Error<BlockSize>(b_block_host, b_host);
        state.counters["L2_error_initalRHS"] = errInitalRHS;

        bfp::setKernelMode(Mode);

        for (auto _ : state)
        {
            bfp::scale(0.f, x_block); // x = 0
            bfp::copy(b_block, r);    // r = b
            bfp::copy(r, p);

            float rsold = r.dot(r);
            if (!(rsold > 1e-3f))
                break;
            for (int iter = 0; iter < maxIters; ++iter)
            {
                Ap = A_block * p;
                float denom = p.dot(Ap);

                // SAFETY: avoid NaNs
                if (!(denom > 1e-3f))
                {
                    // std::cout << "denorm small or Nan\n";
                    break;
                }

                float alpha = rsold / denom;

                bfp::axpy(alpha, p, x_block);
                bfp::axpy(-alpha, Ap, r);

                float rsnew = r.dot(r);
                if (!(rsnew > tol * tol))
                {
                    //  std::cout << "converged\n";
                    break;
                }

                float beta = rsnew / rsold;
                bfp::scale(beta, p);
                bfp::axpy(1.0f, r, p);

                rsold = rsnew;
            }

            // double res_norm = sqrt(r.dot(r));
            // printf("Residual norm = %e\n", res_norm);

            cudaDeviceSynchronize();

            benchmark::DoNotOptimize(x_block);
            benchmark::DoNotOptimize(r);
            benchmark::DoNotOptimize(p);
        }

        state.SetItemsProcessed(state.iterations() * N * N * 2);

        BlockVec<BlockSize> x_block_host(N); // solution
        copyDeviceToHost(x_block, x_block_host);

        // for (int i = 0; i < N; ++i)
        // {

        //     std::cout << "actual result: " << x_ref_host[i] << "estimated_result: " << x_block_host(i) << "\n";
        // }

        // Compute error against FP32 reference
        float err = computeRelativeL2Error<BlockSize>(x_block_host, x_ref_host);
        state.counters["L2_error"] = err;

        bfp::setKernelMode(bfp::KernelMode::BLAS);
    }

    static void BM_tensor_FP32_CG(benchmark::State& state)
    {
        const size_t N = state.range(0);
        const int maxIters = 200;
        const float tol = 1e-7f;

        FloatMat hostA(N, N);
        FloatVec hostX_ref(N);
        fillSPDWithConditionNumber(hostA, 1e2); // fill A with SPD matrix with condition number
        fillVectorFloat(hostX_ref);

        FloatMat A(N, N, bfp::MemoryType::DEVICE);
        FloatVec x_ref(N, bfp::MemoryType::DEVICE);
        FloatVec b(N, bfp::MemoryType::DEVICE);
        FloatVec x(N, bfp::MemoryType::DEVICE);
        FloatVec r(N, bfp::MemoryType::DEVICE);
        FloatVec p(N, bfp::MemoryType::DEVICE);
        FloatVec Ap(N, bfp::MemoryType::DEVICE);

        copyBasicHostToDevice(hostA, A);
        copyBasicHostToDevice(hostX_ref, x_ref);

        bfp::setKernelMode(bfp::KernelMode::CUBLAS);
        b = A * x_ref; // initalise b with reference x

        // Now attempt to reconstruct x using CG
        for (auto _ : state)
        {

            bfp::scale(0.f, x); // set x to 0
            bfp::copy(b, r);
            bfp::copy(r, p);

            float rsold = r.dot(r);

            for (int it = 0; it < maxIters; ++it)
            {
                Ap = A * p;
                float denom = p.dot(Ap);

                // SAFETY: avoid NaNs
                if (denom <= 1e-12f)
                    break;

                float alpha = rsold / denom;

                bfp::axpy(alpha, p, x);
                bfp::axpy(-alpha, Ap, r);

                float rsnew = r.dot(r);
                if (sqrt(rsnew) < tol)
                    break;

                float beta = rsnew / rsold;
                bfp::scale(beta, p);
                bfp::axpy(1.0f, r, p);

                rsold = rsnew;
            }

            // double res_norm = sqrt(r.dot(r));
            // printf("Residual norm = %e\n", res_norm);

            cudaDeviceSynchronize();
            benchmark::DoNotOptimize(x);
        }

        state.SetItemsProcessed(state.iterations() * N * N * 2);

        FloatVec x_host(N); // solution
        copyBasicDeviceToHost(x, x_host);

        // for (int i = 0; i < N; ++i)
        // {
        //     std::cout << "actual result: " << hostX_ref[i] << "estimated_result: " << x_host[i] << "\n";
        // }

        float err = computeRelativeL2(x_host, hostX_ref);
        state.counters["L2_error"] = err;

        bfp::setKernelMode(bfp::KernelMode::BLAS);
    }

#define REGISTER_FP8_CONJUGATE_GRADIENT_BENCH(BLOCK, MODE, LABEL)      \
    BENCHMARK_TEMPLATE(BM_tensor_FP8_CG_GPU, BLOCK, MODE)              \
        ->Name("Tensor/CUDA/ConjugateGradient/FP8/" LABEL "/B" #BLOCK) \
        ->ArgNames({"N"})                                              \
        ->Apply(ApplyCGSizes)
}

#define REGISTER_CG_MODE(MODE, LABEL)                       \
    REGISTER_FP8_CONJUGATE_GRADIENT_BENCH(32, MODE, LABEL); \
    REGISTER_FP8_CONJUGATE_GRADIENT_BENCH(128, MODE, LABEL)

REGISTER_CG_MODE(bfp::KernelMode::CUDA_VECTORISE, "CUDA_Vectorized");

// FP32 reference CG benchmark
BENCHMARK(BM_tensor_FP32_CG)
    ->Name("Tensor/CUDA/ConjugateGradient/FP32/Reference")
    ->ArgNames({"N"})
    ->Apply(ApplyCGSizes);

#endif // BFP_CUDA_ENABLED
