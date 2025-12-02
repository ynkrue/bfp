#pragma once

#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/kernel/KernelBase.h"
#include "bfp/utils.h"
#include "bfp/cu/cuda_utils.cuh"

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 256

namespace bfp::cu::kernel
{
    using f8 = __nv_fp8_e4m3;

    namespace detail
    {
        void launchDotKernelManual(int blockSize, std::size_t n,
                                   const Float8_E4M3* x_elements,
                                   const float* x_scales,
                                   const float* x_biases,
                                   const Float8_E4M3* y_elements,
                                   const float* y_scales,
                                   const float* y_biases,
                                   float* result,
                                   cudaStream_t stream);

        template<int BlockSize>
        void launchGEMVKernelManual(bfp::kernel::KernelMatOp trans,
                                    std::size_t m, std::size_t n,
                                    const float* alpha,
                                    const Float8_E4M3* A_elements,
                                    const float* A_scales,
                                    const float* A_biases, int lda,
                                    const Float8_E4M3* x_elements,
                                    const float* x_scales,
                                    const float* x_biases, int incx,
                                    const float* beta,
                                    Float8_E4M3* y_elements,
                                    float* y_scales,
                                    float* y_biases, int incy);
    }

    template<int BlockSize>
    class CudaManualKernelFloat8 : public bfp::kernel::KernelBaseBlock<BlockSize, Float8_E4M3, float, float>
    {
    public:
        virtual ~CudaManualKernelFloat8() = default;

        void setContext(cudaStream_t stream) { stream_ = stream; }

    private:
        cudaStream_t stream_{};

    public:
        // ----------------------
        // Level 1: Vector ops
        // ----------------------
        virtual void scale(std::size_t n,
                           const float* alpha,
                           Float8_E4M3* x_elements,
                           float* x_scales,
                           float* x_biases,
                           int incx) override
        {
            // TODO: not implemented yet
        }

        virtual void axpy(std::size_t n,
                          const float* alpha,
                          const Float8_E4M3* x_elements,
                          const float* x_scales,
                          const float* x_biases, int incx,
                          Float8_E4M3* y_elements,
                          float* y_scales,
                          float* y_biases, int incy) override
        {
            // TODO: Not implmeneted yet
        }

        virtual void copy(std::size_t n,
                          const Float8_E4M3* x_elements,
                          const float* x_scales,
                          const float* x_biases, int incx,
                          Float8_E4M3* y_elements,
                          float* y_scales,
                          float* y_biases, int incy) override
        {
            // TODO: Not implmeneted yet
        }

        virtual void swap(std::size_t n,
                          Float8_E4M3* x_elements,
                          float* x_scales,
                          float* x_biases, int incx,
                          Float8_E4M3* y_elements,
                          float* y_scales,
                          float* y_biases, int incy) override
        {
            // TODO: Not implmeneted yet
        }

        virtual void dot(std::size_t n,
                         const Float8_E4M3* x_elements,
                         const float* x_scales,
                         const float* x_biases, int incx,
                         const Float8_E4M3* y_elements,
                         const float* y_scales,
                         const float* y_biases, int incy,
                         float* result) override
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

            detail::launchDotKernelManual(BlockSize,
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
                          const float* alpha,
                          const Float8_E4M3* A_elements,
                          const float* A_scales,
                          const float* A_biases, int lda,
                          const Float8_E4M3* B_elements,
                          const float* B_scales,
                          const float* B_biases, int ldb,
                          const float* beta,
                          Float8_E4M3* C_elements,
                          float* C_scales,
                          float* C_biases, int ldc) override
        {
            // TODO: Not implmeneted yet
        }

        // ----------------------
        // GEMV
        // ----------------------
        virtual void gemv(bfp::kernel::KernelMatOp trans,
                          std::size_t m, std::size_t n,
                          const float* alpha,
                          const Float8_E4M3* A_elements,
                          const float* A_scales,
                          const float* A_biases, int lda,
                          const Float8_E4M3* x_elements,
                          const float* x_scales,
                          const float* x_biases, int incx,
                          const float* beta,
                          Float8_E4M3* y_elements,
                          float* y_scales,
                          float* y_biases, int incy) override
        {
            // TODO: Not implmeneted yet
	  detail::launchGEMVKernelManual<BlockSize>(trans,
                                              m, n,
                                              alpha,
                                              A_elements,
                                              A_scales,
                                              A_biases, lda,
                                              x_elements,
                                              x_scales,
                                              x_biases, incx,
                                              beta,
                                              y_elements,
                                              y_scales,
                                              y_biases, incy);
        }

        // ----------------------
        // 2D helpers (not yet implemented)
        // ----------------------
        virtual void scale2D(std::size_t m, std::size_t n,
                             const float* alpha,
                             Float8_E4M3* x_elements,
                             float* x_scales,
                             float* x_biases,
                             int ldx) override
        {
            (void)m;
            (void)n;
            (void)alpha;
            (void)x_elements;
            (void)x_scales;
            (void)x_biases;
            (void)ldx;
            BFP_UNREACHABLE();
        }

        virtual void axpy2D(std::size_t m, std::size_t n,
                            const float* alpha,
                            const Float8_E4M3* x_elements,
                            const float* x_scales,
                            const float* x_biases, int lda,
                            Float8_E4M3* y_elements,
                            float* y_scales,
                            float* y_biases, int ldy) override
        {
            (void)m;
            (void)n;
            (void)alpha;
            (void)x_elements;
            (void)x_scales;
            (void)x_biases;
            (void)lda;
            (void)y_elements;
            (void)y_scales;
            (void)y_biases;
            (void)ldy;
            BFP_UNREACHABLE();
        }

        virtual void copy2D(std::size_t m, std::size_t n,
                            const Float8_E4M3* x_elements,
                            const float* x_scales,
                            const float* x_biases, int lda,
                            Float8_E4M3* y_elements,
                            float* y_scales,
                            float* y_biases, int ldy) override
        {
            (void)m;
            (void)n;
            (void)x_elements;
            (void)x_scales;
            (void)x_biases;
            (void)lda;
            (void)y_elements;
            (void)y_scales;
            (void)y_biases;
            (void)ldy;
            BFP_UNREACHABLE();
        }

        virtual void swap2D(std::size_t m, std::size_t n,
                            Float8_E4M3* x_elements,
                            float* x_scales,
                            float* x_biases, int lda,
                            Float8_E4M3* y_elements,
                            float* y_scales,
                            float* y_biases, int ldy) override
        {
            (void)m;
            (void)n;
            (void)x_elements;
            (void)x_scales;
            (void)x_biases;
            (void)lda;
            (void)y_elements;
            (void)y_scales;
            (void)y_biases;
            (void)ldy;
            BFP_UNREACHABLE();
        }
    };

} // namespace bfp::cu::kernel
