#pragma once

/**
 * @file FP8_CudaManualKernel_Vectorized.h
 * @brief Vectorized FP8 kernels using FP8x4 loads and warp-level reductions.
 *
 * Builds on the manual/balanced variants by loading/storing FP8 values as
 * `__nv_fp8x4_e4m3` packs where alignment allows, reducing memory transactions
 * and instruction count. Accumulation remains in FP32. Persistent device
 * buffers back dot/GEMV results to avoid per-call allocations.
 */

#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/cu/kernel/FP8_CudaKernel.h"
#include "bfp/cu/quantization/FP8_QuantizationKernels.h"
#include "bfp/utils.h"
#include "bfp/cu/cuda_utils.cuh"

#include <cuda_runtime.h>

namespace bfp::cu::kernel
{
    using f8 = __nv_fp8_e4m3;

    namespace vec
    {
        inline constexpr int kGemvElementsPerThread = bfp::cu::ElementsPerThreadConfig::vectorized_gemv;

        template<int BlockSize>
        void launchDOTKernelVec(std::size_t n,
                                const Float8_E4M3* x_elements,
                                const float* x_scales,
                                const float* x_biases,
                                const Float8_E4M3* y_elements,
                                const float* y_scales,
                                const float* y_biases,
                                float* result);

        template<int BlockSize, int ElementsPerThread = kGemvElementsPerThread>
        void launchAxpyKernelVec(std::size_t n,
                                 const Float8_E4M3* x_elements,
                                 const float* x_scales,
                                 const float* x_biases,
                                 Float8_E4M3* y_elements,
                                 float* y_scales,
                                 float* y_biases,
                                 float* result,
                                 const float* alpha);

        template<int BlockSize, int ElementsPerThread = vec::kGemvElementsPerThread>
        void launchGEMVKernelVectorized(bfp::kernel::KernelMatOp trans,
                                        std::size_t m, std::size_t n,
                                        const float* alpha,
                                        const Float8_E4M3* A_elements,
                                        const float* A_scales,
                                        const float* A_biases,
                                        const Float8_E4M3* x_elements,
                                        const float* x_scales,
                                        const float* x_biases,
                                        const float* beta,
                                        float* scratch_result);
    }

    template<int BlockSize, int ElementsPerThread = vec::kGemvElementsPerThread>
    class CudaManualKernelFloat8_Vectorized : public CudaKernelFloat8<BlockSize>
    {
    public:
        CudaManualKernelFloat8_Vectorized()
        {
            BFP_CUDA_CHECK(cudaMalloc(&d_result_dot_, sizeof(float)));
        }
        ~CudaManualKernelFloat8_Vectorized() override
        {
            if (d_result_dot_)
            {
                cudaError_t status = cudaFree(d_result_dot_);
                if (status == cudaErrorCudartUnloading)
                {
                    (void)cudaGetLastError();
                }
                else
                {
                    BFP_CUDA_CHECK(status);
                }
            }
            if (d_result_gemv_)
            {
                cudaError_t status = cudaFree(d_result_gemv_);
                if (status == cudaErrorCudartUnloading)
                {
                    (void)cudaGetLastError();
                }
                else
                {
                    BFP_CUDA_CHECK(status);
                }
            }
        }

    public:
        void dot(std::size_t n,
                 const Float8_E4M3* x_elements,
                 const float* x_scales,
                 const float* x_biases, int incx,
                 const Float8_E4M3* y_elements,
                 const float* y_scales,
                 const float* y_biases, int incy,
                 float* result) override final
        {
            (void)incx;
            (void)incy;
            BFP_CUDA_CHECK(cudaMemset(d_result_dot_, 0, sizeof(float)));

            vec::launchDOTKernelVec<BlockSize>(n,
                                               x_elements,
                                               x_scales,
                                               x_biases,
                                               y_elements,
                                               y_scales,
                                               y_biases,
                                               d_result_dot_);

            BFP_CUDA_CHECK(cudaMemcpy(result,
                                      d_result_dot_,
                                      sizeof(float),
                                      cudaMemcpyDeviceToHost));
        }

        // ----------------------
        // GEMM
        // ----------------------
        void gemm(bfp::kernel::KernelMatOp transa, bfp::kernel::KernelMatOp transb,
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
                  float* C_biases, int ldc) override final
        {
            // TODO: Not implmeneted yet
        }

        // ----------------------
        // GEMV
        // ----------------------
        void gemv(bfp::kernel::KernelMatOp trans,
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
                  float* y_biases, int incy) override final
        {
            // Plain matvec: alpha applied in kernel; beta/y accumulation handled on host side.
            (void)lda;
            (void)incx;
            (void)incy;

            ensureGemvScratch(m);
            BFP_CUDA_CHECK(cudaMemset(d_result_gemv_, 0, m * sizeof(float)));

            vec::launchGEMVKernelVectorized<BlockSize, ElementsPerThread>(trans,
                                                                          m, n,
                                                                          alpha,
                                                                          A_elements,
                                                                          A_scales,
                                                                          A_biases,
                                                                          x_elements,
                                                                          x_scales,
                                                                          x_biases,
                                                                          beta,
                                                                          d_result_gemv_);

            bfp::cu::quantization::launchEncodeKernel<BlockSize>(m,
                                                                 d_result_gemv_,
                                                                 y_scales,
                                                                 y_biases,
                                                                 detail::toDevicePtr(y_elements));

            BFP_CUDA_CHECK(cudaGetLastError());
        }

        // ----------------------
        // GEMV
        // ----------------------
        void gemvFloat(bfp::kernel::KernelMatOp trans,
                  std::size_t m, std::size_t n,
                  const float* alpha,
                  const Float8_E4M3* A_elements,
                  const float* A_scales,
                  const float* A_biases, int lda,
                  const Float8_E4M3* x_elements,
                  const float* x_scales,
                  const float* x_biases, int incx,
                  const float* beta,
                  float* y, int incy)        {
            // Plain matvec: alpha applied in kernel; beta/y accumulation handled on host side.
            (void)lda;
            (void)incx;
            (void)incy;

            ensureGemvScratch(m);
            BFP_CUDA_CHECK(cudaMemset(d_result_gemv_, 0, m * sizeof(float)));

            vec::launchGEMVKernelVectorized<BlockSize, ElementsPerThread>(trans,
                                                                          m, n,
                                                                          alpha,
                                                                          A_elements,
                                                                          A_scales,
                                                                          A_biases,
                                                                          x_elements,
                                                                          x_scales,
                                                                          x_biases,
                                                                          beta,
                                                                          y);

            BFP_CUDA_CHECK(cudaGetLastError());
        }

        void axpy(std::size_t n,
                  const float* alpha,
                  const Float8_E4M3* x_elements,
                  const float* x_scales,
                  const float* x_biases, int incx,
                  Float8_E4M3* y_elements,
                  float* y_scales,
                  float* y_biases, int incy) override final
        {
            (void)incx;
            (void)incy;

            ensureGemvScratch(n);
            BFP_CUDA_CHECK(cudaMemset(d_result_gemv_, 0, n * sizeof(float)));

            vec::launchAxpyKernelVec<BlockSize, ElementsPerThread>(
                n,
                x_elements,
                x_scales,
                x_biases,
                y_elements,
                y_scales,
                y_biases,
                d_result_gemv_,
                alpha);

            bfp::cu::quantization::launchEncodeKernel<BlockSize>(
                n,
                d_result_gemv_,
                y_scales,
                y_biases,
                detail::toDevicePtr(y_elements));
        }

        void axpy2D(std::size_t m, std::size_t n,
                    const float* alpha,
                    const Float8_E4M3* x_elements,
                    const float* x_scales,
                    const float* x_biases, int lda,
                    Float8_E4M3* y_elements,
                    float* y_scales,
                    float* y_biases, int ldy) override final
        {
            (void)lda; // contiguous assumption
            (void)ldy;

            // Needs a specialised launch axpy2D

            // const std::size_t total = m * n;
            // if (total == 0)
            // {
            //     return;
            // }
            // vec::launchAxpyKernelVec<BlockSize, ElementsPerThread>(
            //     total,
            //     x_elements,
            //     x_scales,
            //     x_biases,
            //     y_elements,
            //     y_scales,
            //     y_biases,
            //     result,
            //     alpha);
        }

    private:
        float* d_result_dot_ = nullptr;
        float* d_result_gemv_ = nullptr;
        std::size_t d_result_gemv_capacity_ = 0;

        void ensureGemvScratch(std::size_t m)
        {
            if (d_result_gemv_capacity_ >= m)
            {
                return;
            }
            if (d_result_gemv_)
            {
                cudaError_t status = cudaFree(d_result_gemv_);
                if (status == cudaErrorCudartUnloading)
                {
                    (void)cudaGetLastError();
                }
                else
                {
                    BFP_CUDA_CHECK(status);
                }
            }
            d_result_gemv_capacity_ = m;
            BFP_CUDA_CHECK(cudaMalloc(&d_result_gemv_, m * sizeof(float)));
        }
    };

} // namespace bfp::cu::kernel
