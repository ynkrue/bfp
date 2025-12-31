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

using VecInitFn = std::function<void(FloatVec&)>;
using MatInitFn = std::function<void(FloatMat&)>;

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

static std::mt19937 gen(210324);
static std::uniform_real_distribution<float> distribUniform(0.f, 1.f);
void uniformMatInit(FloatMat& m)
{
    const size_t N = m.rows();
    for (size_t i = 0; i < N; ++i)
        for (size_t j = 0; j < N; ++j)
            m[i][j] = distribUniform(gen);
}

void uniformInit(FloatVec& v)
{
    const size_t N = v.size();
    for (size_t i = 0; i < N; ++i)
        v[i] = distribUniform(gen);
}

void linearMatInit(FloatMat& m)
{
    const size_t N = m.rows();
    for (size_t i = 0; i < N; ++i)
        for (size_t j = 0; j < N; ++j)
            m[i][j] = i + j;
}

void linearInit(FloatVec& v)
{
    const size_t N = v.size();
    for (size_t i = 0; i < N; ++i)
        v[i] = i;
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

template<size_t BlockSize, bfp::KernelMode Mode>
void run_FP8_dot_once(size_t N, const std::string& expName, VecInitFn initFn)
{
    // --- Generate problem ---
    FloatVec x_ref_host(N);
    FloatVec y_ref_host(N);
    initFn(x_ref_host);
    initFn(y_ref_host);

    // move to GPU
    FloatVec x_ref(N, bfp::MemoryType::DEVICE);
    FloatVec y_ref(N, bfp::MemoryType::DEVICE);

    copyBasicHostToDevice(x_ref_host, x_ref);
    copyBasicHostToDevice(y_ref_host, y_ref);

    bfp::setKernelMode(bfp::KernelMode::CUBLAS);
    float result_ref = x_ref.dot(y_ref);

    // --- FP8 tensors ---
    BlockVec<BlockSize> x(N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> y(N, bfp::MemoryType::DEVICE);

    x = x_ref;
    y = y_ref;

    bfp::setKernelMode(Mode);

    // Calculation
    float result = x.dot(y);

    float error = std::abs(result - result_ref) / std::abs(result_ref);
    if (std::abs(result_ref) < 1.e-2f) // if the reference is tiny, use absolute error
    {
        error = std::abs(result - result_ref);
    }

    std::cout << "Dot,"
              << expName << ","
              << BlockSize << ","
              << N << ","
              << error << std::endl;
}

template<size_t BlockSize, bfp::KernelMode Mode>
void run_FP8_matVec_once(size_t N, const std::string& expName, VecInitFn vecInitFn, MatInitFn matInitFn)
{
    // --- Generate problem ---
    FloatVec x_ref_host(N);
    FloatMat A_ref_host(N, N);
    vecInitFn(x_ref_host);
    matInitFn(A_ref_host);

    // move to GPU
    FloatVec x_ref(N, bfp::MemoryType::DEVICE);
    FloatMat A_ref(N, N, bfp::MemoryType::DEVICE);

    copyBasicHostToDevice(x_ref_host, x_ref);
    copyBasicHostToDevice(A_ref_host, A_ref);

    // reference solution
    FloatVec b_ref(N, bfp::MemoryType::DEVICE);

    bfp::setKernelMode(bfp::KernelMode::CUBLAS);
    b_ref = A_ref * x_ref;

    // --- FP8 tensors ---
    BlockVec<BlockSize> x(N, bfp::MemoryType::DEVICE);
    BlockVec<BlockSize> b(N, bfp::MemoryType::DEVICE);
    BlockMat<BlockSize> A(N, N, bfp::MemoryType::DEVICE);

    x = x_ref;
    A = A_ref;

    bfp::setKernelMode(Mode);

    // Calculation
    b = A * x;

    // return to CPU, calculate error
    FloatVec b_ref_host(N);
    BlockVec<BlockSize> b_host(N);

    copyDeviceToHost(b, b_host);
    copyBasicDeviceToHost(b_ref, b_ref_host);

    float error = computeRelativeL2Error<BlockSize>(b_host, b_ref_host);
    std::cout << "MatVec,"
              << expName << ","
              << BlockSize << ","
              << N << ","
              << error << std::endl;
}

void runAll(const std::string& string, VecInitFn vecInitFn, MatInitFn matInitFn, int trials)
{
    // Dot
    for (int N = 1024; N <= 67108864; N *= 16)
    {
        for (int blockSize : {32, 128})
        {
            for (int i = 0; i < trials; ++i)
            {
                if (blockSize == 32)
                    run_FP8_dot_once<32, bfp::KernelMode::CUDA_VECTORISE>(N, string, vecInitFn);
                else
                    run_FP8_dot_once<128, bfp::KernelMode::CUDA_VECTORISE>(N, string, vecInitFn);
            }
        }
    }

    // Mat Vec with quantization
    for (int N = 512; N <= 4096; N *= 2)
    {
        for (int blockSize : {32, 128})
        {
            for (int i = 0; i < trials; ++i)
            {
                if (blockSize == 32)
                    run_FP8_matVec_once<32, bfp::KernelMode::CUDA_VECTORISE>(N, string, vecInitFn, matInitFn);
                else
                    run_FP8_matVec_once<128, bfp::KernelMode::CUDA_VECTORISE>(N, string, vecInitFn, matInitFn);
            }
        }
    }
}

int main()
{
    size_t trials = 100;
    std::cout << "Type,Initalisation,BlockSize,N,Error" << std::endl;

    runAll("Uniform(0,1)", uniformInit, uniformMatInit,100);
    runAll("LinSpace(0,N)", linearInit, linearMatInit,10);
}

#endif // BFP_CUDA_ENABLED
