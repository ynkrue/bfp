#include <array>
#include <random>
#include <cassert>
#include <cstdint>
#include <utility>

#include "bfp/Tensor.h"
#include "bfp/Memory.h"
#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/utils.h"

#include <iostream>

#ifndef BFP_CUDA_ENABLED
#error "BFP_CUDA_ENABLED is NOT defined for bfp-exp-cg"
#endif

#if BFP_CUDA_ENABLED
#include <cuda_runtime.h>

template<int BlockSize>
using BlockVec = bfp::BlockVector<BlockSize, bfp::Float8_E4M3, float, float>;
template<int BlockSize>
using BlockMat = bfp::BlockMatrix<BlockSize, bfp::Float8_E4M3, float, float>;
using FloatVec = bfp::Vector<float>;
using FloatMat = bfp::Matrix<float>;

constexpr int kCGRangeMin = 512;
constexpr int kCGRangeMax = 4096 / 2;

template<typename BlockTensor>
void copyHostToDevice(const BlockTensor& host, BlockTensor& device)
{
    assert(host.size() == device.size());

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
    assert(host.size() == device.size());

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
    assert(host.size() == device.size());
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
    assert(host.size() == device.size());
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

static std::mt19937 gen(210324);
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
float run_FP8_CG_once(size_t N, float kappa, int maxIters)
{
    // --- Generate problem ---
    FloatMat A_fp32_host(N, N);
    FloatVec x_ref_host(N);
    fillSPDWithConditionNumber(A_fp32_host, kappa);
    fillVectorFloat(x_ref_host);

    FloatMat A_fp32(N, N, bfp::MemoryType::DEVICE);
    FloatVec x_ref(N, bfp::MemoryType::DEVICE);
    FloatVec b(N, bfp::MemoryType::DEVICE);

    copyBasicHostToDevice(A_fp32_host, A_fp32);
    copyBasicHostToDevice(x_ref_host, x_ref);

    bfp::setKernelMode(bfp::KernelMode::CUBLAS);
    b = A_fp32 * x_ref;

    // --- FP8 tensors ---
    BlockMat<BlockSize> A_block(N, N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> b_block(N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> x_block(N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> r(N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> p(N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> Ap(N, bfp::MemoryType::DEVICE);

    A_block = A_fp32;
    b_block = b;

    bfp::setKernelMode(Mode);

    // --- CG ---
    bfp::scale(0.f, x_block);
    bfp::copy(b_block, r);
    bfp::copy(r, p);

    float rsold = r.dot(r);
    for (int iter = 0; iter < maxIters; ++iter)
    {
        Ap = A_block * p;
        float denom = p.dot(Ap);
        if (!(denom > 1e-6f))
            break;

        float alpha = rsold / denom;
        bfp::axpy(alpha, p, x_block);
        bfp::axpy(-alpha, Ap, r);

        float rsnew = r.dot(r);
        if (rsnew < 1e-5f)
            break;

        float beta = rsnew / rsold;
        bfp::scale(beta, p);
        bfp::axpy(1.f, r, p);

        rsold = rsnew;
    }

    // --- Measure error ---
    BlockVec<BlockSize> x_block_host(N);
    copyDeviceToHost(x_block, x_block_host);

    return computeRelativeL2Error<BlockSize>(x_block_host, x_ref_host);
}

template<size_t BlockSize, bfp::KernelMode Mode>
float run_Hybrid_CG_once(size_t N, float kappa, int maxIters)
{
    // --- Generate problem ---
    FloatMat A_fp32_host(N, N);
    FloatVec x_ref_host(N);
    fillSPDWithConditionNumber(A_fp32_host, kappa);
    fillVectorFloat(x_ref_host);

    FloatMat A_fp32(N, N, bfp::MemoryType::DEVICE);
    FloatVec x_ref(N, bfp::MemoryType::DEVICE);
    FloatVec b(N, bfp::MemoryType::DEVICE);

    copyBasicHostToDevice(A_fp32_host, A_fp32);
    copyBasicHostToDevice(x_ref_host, x_ref);

    bfp::setKernelMode(bfp::KernelMode::CUBLAS);
    b = A_fp32 * x_ref;

    // --- FP8 tensors ---
    BlockMat<BlockSize> A_block(N, N, bfp::MemoryType::DEVICE);
    FloatVec x(N, bfp::MemoryType::DEVICE);
    FloatVec r(N, bfp::MemoryType::DEVICE);
    FloatVec p(N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> p_block(N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> Ap_block(N, bfp::MemoryType::DEVICE);
    FloatVec Ap(N, bfp::MemoryType::DEVICE);

    A_block = A_fp32;

    bfp::setKernelMode(Mode);

    // --- CG ---
    bfp::scale(0.f, x);
    bfp::copy(b, r);
    bfp::copy(r, p);

    float rsold = r.dot(r);
    for (int iter = 0; iter < maxIters; ++iter)
    {
        // Do mat vec mult in FP8
        p_block = p;
        Ap = bfp::MatVecMult_to_float(A_block,p_block);

        float denom = p.dot(Ap);
        if (denom < 1e-12f)
            break;

        float alpha = rsold / denom;
        bfp::axpy(alpha, p, x);
        bfp::axpy(-alpha, Ap, r);

        float rsnew = r.dot(r);
        if (std::sqrt(rsnew) < 1e-7f)
            break;

        float beta = rsnew / rsold;
        bfp::scale(beta, p);
        bfp::axpy(1.f, r, p);

        rsold = rsnew;
    }

    // --- Measure error ---
    FloatVec x_host(N);
    copyBasicDeviceToHost(x, x_host);

    return computeRelativeL2(x_host, x_ref_host);
}

float run_FP32_CG_once(size_t N, float kappa, int maxIters, float tol = 1e-7f)
{
    // --- Generate problem ---
    FloatMat A_host(N, N);
    FloatVec x_ref_host(N);
    fillSPDWithConditionNumber(A_host, kappa);
    fillVectorFloat(x_ref_host);

    FloatMat A(N, N, bfp::MemoryType::DEVICE);
    FloatVec x_ref(N, bfp::MemoryType::DEVICE);
    FloatVec b(N, bfp::MemoryType::DEVICE);
    FloatVec x(N, bfp::MemoryType::DEVICE);
    FloatVec r(N, bfp::MemoryType::DEVICE);
    FloatVec p(N, bfp::MemoryType::DEVICE);
    FloatVec Ap(N, bfp::MemoryType::DEVICE);

    copyBasicHostToDevice(A_host, A);
    copyBasicHostToDevice(x_ref_host, x_ref);

    bfp::setKernelMode(bfp::KernelMode::CUBLAS);
    b = A * x_ref;

    // --- CG ---
    bfp::scale(0.f, x);
    bfp::copy(b, r);
    bfp::copy(r, p);

    float rsold = r.dot(r);

    for (int iter = 0; iter < maxIters; ++iter)
    {
        Ap = A * p;
        float denom = p.dot(Ap);
        if (denom <= 1e-12f)
            break;

        float alpha = rsold / denom;
        bfp::axpy(alpha, p, x);
        bfp::axpy(-alpha, Ap, r);

        float rsnew = r.dot(r);
        if (std::sqrt(rsnew) < tol)
            break;

        float beta = rsnew / rsold;
        bfp::scale(beta, p);
        bfp::axpy(1.0f, r, p);

        rsold = rsnew;
    }

    FloatVec x_host(N);
    copyBasicDeviceToHost(x, x_host);

    return computeRelativeL2(x_host, x_ref_host);
}

int main()
{
    size_t trials = 100;
    size_t N = 512;
    int maxIters = 200;

    std::cout << "BlockSize,Kappa,Trial,Error" << std::endl;

    for (float kappa = 1.f; kappa < 17.f; kappa *= 2.f)
    {
        for (int blockSize : {32, 128})
        {
            for (int i = 0; i < trials; ++i)
            {
                float error = 0.f;
                if (blockSize == 32)
                    error = run_FP8_CG_once<32, bfp::KernelMode::CUDA_VECTORISE>(N, kappa, maxIters);
                else
                    error = run_FP8_CG_once<128, bfp::KernelMode::CUDA_VECTORISE>(N, kappa, maxIters);

                std::cout << blockSize << "," << kappa << "," << i << "," << error << std::endl;
            }
        }
    }
    // refrence for fp32
    for (float kappa = 1.f; kappa < 17.f; kappa *= 2.f)
    {
        int blockSize = 0; // Sentinel value for FP32

        for (size_t i = 0; i < trials; ++i)
        {
            float error = run_FP32_CG_once(N, kappa, maxIters);
            std::cout << blockSize << "," << kappa << "," << i << "," << error << std::endl;
        }
    }

    // refrence for mixed
    // for (float kappa = 1.f; kappa < 35.f; kappa *= 2.f)
    // {
    //     int blockSize = -1;

    //     for (size_t i = 0; i < trials; ++i)
    //     {
    //         float error = run_Hybrid_CG_once<32, bfp::KernelMode::CUDA_VECTORISE>(N, kappa, maxIters);
    //         std::cout << blockSize << "," << kappa << "," << i << "," << error << std::endl;
    //     }
    // }
}

#endif // BFP_CUDA_ENABLED
