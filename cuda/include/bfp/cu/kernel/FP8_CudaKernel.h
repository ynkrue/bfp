#pragma once

#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/kernel/KernelBase.h"
#include "bfp/utils.h"

#include <cuda_runtime.h>

namespace bfp::cu::kernel
{
    namespace detail
    {
        void launchDotKernel(int blockSize, int threadsPerBlock, std::size_t n,
                             const Float8_E4M3* x_elements,
                             const float* x_scales,
                             const float* x_biases,
                             const Float8_E4M3* y_elements,
                             const float* y_scales,
                             const float* y_biases,
                             float* result,
                             cudaStream_t stream);

        void launchGemvKernel(int blockSize, int threadsPerBlock, std::size_t n, std::size_t m,
                           const Float8_E4M3* x_elements,
                           const float* x_scales,
                           const float* x_biases,
                           const Float8_E4M3* A_elements,
                           const float* A_scales,
                           const float* A_biases,
                           const Float8_E4M3* y_elements,
                           const float* y_scales,
                           const float* y_biases,
                           float* result,
                           cudaStream_t stream);

        void launchScaleKernel(int blockSize, int threadsPerBlock, std::size_t n,
                               float* x_scales,
                               float* x_biases,
                               const float* alpha,
                               cudaStream_t stream);

        void launchAxpyKernel(int blockSize, int threadsPerBlock, std::size_t n,
                              const Float8_E4M3* x_elements,
                              const float* x_scales,
                              const float* x_biases,
                              Float8_E4M3* y_elements,
                              float* y_scales,
                              float* y_biases,
                              const float* alpha,
                              cudaStream_t stream);


        void launchCopyKernel(int blockSize, int threadsPerBlock, std::size_t n,
                              const Float8_E4M3* x_elements,
                              const float* x_scales,
                              const float* x_biases,
                              Float8_E4M3* y_elements,
                              float* y_scales,
                              float* y_biases,
                              cudaStream_t stream);

        void launchSwapKernel(int blockSize, int threadsPerBlock, std::size_t n,
                              Float8_E4M3* x_elements,
                              float* x_scales,
                              float* x_biases,
                              Float8_E4M3* y_elements,
                              float* y_scales,
                              float* y_biases,
                              cudaStream_t stream);
    }

    template<int BlockSize>
    class CudaKernelFloat8 : public bfp::kernel::KernelBaseBlock<BlockSize, Float8_E4M3, float, float>
    {
    public:
        virtual ~CudaKernelFloat8() = default;

        void setContext(cudaStream_t stream) { stream_ = stream; }
    
    private:
        static constexpr int THREADS_PER_BLOCK = 256;
        cudaStream_t stream_{};

    public:
        // ----------------------
        // Level 1: Vector ops
        // ----------------------
        virtual void scale(std::size_t n,
                           const float*  alpha,
                           Float8_E4M3*  x_elements,
                           float*  x_scales,
                           float*  x_biases,
                           int incx) override
        {
            (void)x_elements;   //unused
            (void)incx;        //unused

            detail::launchScaleKernel(BlockSize,
                                    THREADS_PER_BLOCK,
                                    n,
                                    x_scales,
                                    x_biases,
                                    alpha,
                                    stream_);
        }

        virtual void axpy(std::size_t n,
                          const float*  alpha,
                          const Float8_E4M3*  x_elements,
                          const float*  x_scales,
                          const float*  x_biases, int incx,
                          Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            (void)incx;        //unused
            (void)incy;        //unused
            detail::launchAxpyKernel(BlockSize,
                                     THREADS_PER_BLOCK,
                                     n,
                                     x_elements,
                                     x_scales,
                                     x_biases,
                                     y_elements,
                                     y_scales,
                                     y_biases,
                                     alpha,
                                     stream_);
        }

        virtual void copy(std::size_t n,
                          const Float8_E4M3*  x_elements,
                          const float*  x_scales,
                          const float*  x_biases, int incx,
                          Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            (void)incx;        //unused
            (void)incy;        //unused
            detail::launchCopyKernel(BlockSize,
                                     THREADS_PER_BLOCK,
                                     n,
                                     x_elements,
                                     x_scales,
                                     x_biases,
                                     y_elements,
                                     y_scales,
                                     y_biases,
                                     stream_);
        }

        virtual void swap(std::size_t n,
                          Float8_E4M3*  x_elements,
                          float*  x_scales,
                          float*  x_biases, int incx,
                          Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            (void)incx;        //unused
            (void)incy;        //unused
            detail::launchSwapKernel(BlockSize,
                                     THREADS_PER_BLOCK,
                                     n,
                                     x_elements,
                                     x_scales,
                                     x_biases,
                                     y_elements,
                                     y_scales,
                                     y_biases,
                                     stream_);
        }

        virtual void dot(std::size_t n,
                         const Float8_E4M3*  x_elements,
                         const float*  x_scales,
                         const float*  x_biases, int incx,
                         const Float8_E4M3*  y_elements,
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

            float* deviceResult = nullptr;
            BFP_CUDA_CHECK(cudaMalloc(&deviceResult, sizeof(float)));
            BFP_CUDA_CHECK(cudaMemsetAsync(deviceResult, 0, sizeof(float),
                                           stream_));

            detail::launchDotKernel(BlockSize,
                                    THREADS_PER_BLOCK,
                                    n,
                                    x_elements,
                                    x_scales,
                                    x_biases,
                                    y_elements,
                                    y_scales,
                                    y_biases,
                                    deviceResult,
                                    stream_);

            BFP_CUDA_CHECK(cudaMemcpyAsync(result,
                                           deviceResult,
                                           sizeof(float),
                                           cudaMemcpyDeviceToHost,
                                           stream_));
            BFP_CUDA_CHECK(cudaStreamSynchronize(stream_));
            BFP_CUDA_CHECK(cudaFree(deviceResult));
        }

        // ----------------------
        // GEMM
        // ----------------------
        virtual void gemm(bfp::kernel::KernelMatOp transa, bfp::kernel::KernelMatOp transb,
                          std::size_t m, std::size_t n, std::size_t k,
                          const float*  alpha,
                          const Float8_E4M3*  A_elements,
                          const float*  A_scales,
                          const float*  A_biases, int lda,
                          const Float8_E4M3*  B_elements,
                          const float*  B_scales,
                          const float*  B_biases, int ldb,
                          const float*  beta,
                          Float8_E4M3*  C_elements,
                          float*  C_scales,
                          float*  C_biases, int ldc) override
        {
            // TODO: Not implmeneted yet
        }

        // ----------------------
        // GEMV
        // ----------------------
        virtual void gemv(bfp::kernel::KernelMatOp trans,
                          std::size_t m, std::size_t n,
                          const float*  alpha,
                          const Float8_E4M3*  A_elements,
                          const float*  A_scales,
                          const float*  A_biases, int lda,
                          const Float8_E4M3*  x_elements,
                          const float*  x_scales,
                          const float*  x_biases, int incx,
                          const float*  beta,
                          Float8_E4M3*  y_elements,
                          float*  y_scales,
                          float*  y_biases, int incy) override
        {
            //y_scales is fp32 output atm, y_elements and y_biases are ignored
            (void)lda;
            (void)incx;
            (void)incy;
            if (n == 0 || m == 0)
            {
                *y_scales = 0.0f;
                return;
            }
            BFP_CUDA_CHECK(cudaMalloc(&y_scales, sizeof(float) * n));

            detail::launchGemvKernel(BlockSize,
                                     THREADS_PER_BLOCK,
                                     n,
                                     m,
                                     x_elements,
                                     x_scales,
                                     x_biases,
                                     A_elements,
                                     A_scales,
                                     A_biases,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     y_scales,  //result
                                     stream_);

            BFP_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
    };

} // namespace bfp::cu::kernel
