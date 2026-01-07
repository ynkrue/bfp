#pragma once

/**
 * @file FP8_CudaManualKernel.h
 * @brief Naïve/manual CUDA FP8 block kernels.
 *
 * This kernel family maps roughly one element (or a small pack) per thread with
 * straightforward memory access, focusing on correctness and simplicity. It is
 * the first step in the optimisation ladder:
 *   - Manual (this file): simple mapping, minimal tuning; watch for bank
 *     conflicts/warp divergence but no heavy latency hiding.
 *   - Balanced: increase work per thread to overlap math and memory latency.
 *   - Vectorized: use FP8x4 vector loads/stores and wider math where alignment
 *     permits.
 *
 * The manual variant uses persistent scratch buffers for dot/GEMV results to
 * avoid per-call cudaMalloc overhead while keeping the mapping simple.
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

    namespace manual
    {
        template<int BlockSize>
        void launchDOTKernelManual(std::size_t n,
                                   const Float8_E4M3* x_elements,
                                   const float* x_scales,
                                   const float* x_biases,
                                   const Float8_E4M3* y_elements,
                                   const float* y_scales,
                                   const float* y_biases,
                                   float* result);

        template<int BlockSize>
        void launchGEMVKernelManual(bfp::kernel::KernelMatOp trans,
                                    std::size_t m, std::size_t n,
                                    const float* alpha,
                                    const Float8_E4M3* A_elements,
                                    const float* A_scales,
                                    const float* A_biases,
                                    const Float8_E4M3* x_elements,
                                    const float* x_scales,
                                    const float* x_biases,
                                    const float* beta,
                                    float* scratch);
    }

    /**
     * @brief Baseline manual FP8 kernel (simple mapping, minimal tuning).
     *
     * Intended as the starting point before balanced/vectorised variants. Uses
     * per-call temporary allocation for dot and launches custom GEMV kernels
     * that operate on FP8 elements plus FP32 scale/bias.
     */
    template<int BlockSize>
    class CudaManualKernelFloat8 final : public CudaKernelFloat8<BlockSize>
    {
    public:
        CudaManualKernelFloat8()
        {
            BFP_CUDA_CHECK(cudaMalloc(&d_result_dot_, sizeof(float)));
        }
        ~CudaManualKernelFloat8() override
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

            manual::launchDOTKernelManual<BlockSize>(n,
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
            BFP_CUDA_CHECK(cudaStreamSynchronize(0));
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
            // TODO: Not implemented yet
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
            // Plain matvec: alpha is applied; beta/y update is handled on the host side.
            (void)lda;
            (void)incx;
            (void)incy;
            ensureGemvScratch(m);
            BFP_CUDA_CHECK(cudaMemset(d_result_gemv_, 0, m * sizeof(float)));

            manual::launchGEMVKernelManual<BlockSize>(trans,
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

    private:
        void ensureGemvScratch(std::size_t m)
        {
            if (d_result_gemv_capacity_ >= m)
                return;
            if (d_result_gemv_)
                BFP_CUDA_CHECK(cudaFree(d_result_gemv_));
            d_result_gemv_capacity_ = m;
            BFP_CUDA_CHECK(cudaMalloc(&d_result_gemv_, m * sizeof(float)));
        }

        float* d_result_dot_ = nullptr;
        float* d_result_gemv_ = nullptr;
        std::size_t d_result_gemv_capacity_ = 0;
    };

} // namespace bfp::cu::kernel
