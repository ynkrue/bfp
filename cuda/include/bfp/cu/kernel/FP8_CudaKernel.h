#pragma once

#include "bfp/kernel/KernelBase.h"
#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/utils.h"
#include "bfp/cu/kernel/FP8_TypeUtils.h"

#include <algorithm>
#include <cuda_runtime.h>

namespace bfp::cu::kernel
{
    using f8 = device_fp8_t;
    using f16 = __half;
    using f32 = float;

    inline constexpr int FP8_TENSOR_BLOCKS_PER_WARP = 4;

    inline int getSmCount()
    {
        int device = 0;
        BFP_CUDA_CHECK(cudaGetDevice(&device));
        static int cachedDevice = -1;
        static int cachedSmCount = 0;
        if (cachedDevice != device)
        {
            cudaDeviceProp prop{};
            BFP_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
            cachedDevice = device;
            cachedSmCount = prop.multiProcessorCount;
        }
        return cachedSmCount;
    }

    inline int computeDotGridDim(int tensorBlocks, int threadsPerBlock)
    {
        if (tensorBlocks <= 0) return 1;
        const int warpsPerBlock = threadsPerBlock / 32;
        const int blocksPerIteration = warpsPerBlock * FP8_TENSOR_BLOCKS_PER_WARP;
        int cudaBlocks =
            (tensorBlocks + blocksPerIteration - 1) / blocksPerIteration;
        const int minBlocks = std::max(1, getSmCount() * 2);
        return std::max(cudaBlocks, minBlocks);
    }

    void launchDotKernel(int blockSize, int threadsPerBlock, int n,
                            const f8* x_elements,
                            const float* x_scales,
                            const float* x_biases,
                            const f8* y_elements,
                            const float* y_scales,
                            const float* y_biases,
                            double* partials,
                            int partialCount,
                            cudaStream_t stream);

    void reduceDotPartials(const double* partials,
                           int count,
                           double* result,
                           cudaStream_t stream);


    // CUDA KERNEL CLASS
    template<int BlockSize>
    class CudaKernelFloat8 : public bfp::kernel::KernelBaseBlock<BlockSize, bfp::Float8_E4M3, float, float>
    {
    public:
        virtual ~CudaKernelFloat8() = default;

        void setContext(cudaStream_t stream) { stream_ = stream; }
    
    private:
        static constexpr int THREADS_PER_BLOCK = 512;
        cudaStream_t stream_{};

    public:
        // ----------------------
        // Level 1: Vector ops
        // ----------------------
        virtual void scale(int n,
                           const float*  alpha,
                           bfp::Float8_E4M3*  x_elements,
                           float*  x_scales,
                           float*  x_biases,
                           int incx) override
        {
            // TODO: not implemented yet
        }

        virtual void axpy(int n,
                          const float*  alpha,
                          const bfp::Float8_E4M3*  x_elements,
                          const float*  x_scales,
                          const float*  x_biases, int incx,
                          bfp::Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            // TODO: Not implmeneted yet
        }

        virtual void copy(int n,
                          const bfp::Float8_E4M3*  x_elements,
                          const float*  x_scales,
                          const float*  x_biases, int incx,
                          bfp::Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            // TODO: Not implmeneted yet
        }

        virtual void swap(int n,
                          bfp::Float8_E4M3*  x_elements,
                          float*  x_scales,
                          float*  x_biases, int incx,
                          bfp::Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            // TODO: Not implmeneted yet
        }

        virtual void dot(int n,
                         const bfp::Float8_E4M3*  x_elements,
                         const float*  x_scales,
                         const float*  x_biases, int incx,
                         const bfp::Float8_E4M3*  y_elements,
                         const float*  y_scales,
                         const float*  y_biases, int incy,
                         float*  result) override
        {
            (void)incx;
            (void)incy;
            if (n == 0)
            {
                *result = 0.0f;
                return;
            }

            const int tensorBlocks = (n + BlockSize - 1) / BlockSize;
            const int cudaBlocks = computeDotGridDim(tensorBlocks, THREADS_PER_BLOCK);

            double* partials = nullptr;
            BFP_CUDA_CHECK(cudaMalloc(&partials, cudaBlocks * sizeof(double)));
            double* deviceResult = nullptr;
            BFP_CUDA_CHECK(cudaMalloc(&deviceResult, sizeof(double)));
            BFP_CUDA_CHECK(cudaMemsetAsync(deviceResult, 0, sizeof(double),
                                           stream_));

            launchDotKernel(BlockSize,
                            THREADS_PER_BLOCK,
                            n,
                            toDevicePtr(x_elements),
                            x_scales,
                            x_biases,
                            toDevicePtr(y_elements),
                            y_scales,
                            y_biases,
                            partials,
                            cudaBlocks,
                            stream_);

            reduceDotPartials(partials, cudaBlocks, deviceResult, stream_);

            double hostResult{};
            BFP_CUDA_CHECK(cudaMemcpyAsync(&hostResult,
                                           deviceResult,
                                           sizeof(double),
                                           cudaMemcpyDeviceToHost,
                                           stream_));
            BFP_CUDA_CHECK(cudaStreamSynchronize(stream_));
            *result = static_cast<float>(hostResult);
            BFP_CUDA_CHECK(cudaFree(partials));
            BFP_CUDA_CHECK(cudaFree(deviceResult));
        }

        // ----------------------
        // GEMM
        // ----------------------
        virtual void gemm(bfp::kernel::KernelMatOp transa, bfp::kernel::KernelMatOp transb,
                          int m, int n, int k,
                          const float*  alpha,
                          const bfp::Float8_E4M3*  A_elements,
                          const float*  A_scales,
                          const float*  A_biases, int lda,
                          const bfp::Float8_E4M3*  B_elements,
                          const float*  B_scales,
                          const float*  B_biases, int ldb,
                          const float*  beta,
                          bfp::Float8_E4M3*  C_elements,
                          float*  C_scales,
                          float*  C_biases, int ldc) override
        {
            // TODO: Not implmeneted yet
        }

        // ----------------------
        // GEMV
        // ----------------------
        virtual void gemv(bfp::kernel::KernelMatOp trans,
                          int m, int n,
                          const float*  alpha,
                          const bfp::Float8_E4M3*  A_elements,
                          const float*  A_scales,
                          const float*  A_biases, int lda,
                          const bfp::Float8_E4M3*  x_elements,
                          const float*  x_scales,
                          const float*  x_biases, int incx,
                          const float*  beta,
                          bfp::Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            // TODO: Not implmeneted yet
        }
    };

} // namespace bfp::cu::kernel
