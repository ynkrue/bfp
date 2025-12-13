#pragma once

/**
 * @file FP8_CudaManualKernel_Balanced.h
 * @brief Balanced FP8 kernels with increased work per thread.
 *
 * Compared to the manual variant, the balanced kernels assign more elements
 * per thread to hide global-memory latency and overlap casting/conversion with
 * outstanding loads. This trades some occupancy for better instruction/memory
 * balance and reduced atomic pressure.
 */

#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/cu/kernel/FP8_CudaKernel.h"
#include "bfp/utils.h"
#include "bfp/cu/quantization/FP8_QuantizationKernels.h"
#include "bfp/cu/cuda_utils.cuh"

#include <cuda_runtime.h>

namespace bfp::cu::kernel
{
    using f8 = __nv_fp8_e4m3;

    namespace balance
    {
        inline constexpr int DEFAULT_EPT = 32;

        template<int BlockSize, int ElementsPerThread = DEFAULT_EPT>
        void launchGEMVKernelBalanced(bfp::kernel::KernelMatOp trans,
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
        template<int BlockSize>
        void launchDOTKernelBalanced(std::size_t n,
                             const Float8_E4M3* x_elements,
                             const float* x_scales,
                             const float* x_biases,
                             const Float8_E4M3* y_elements,
                             const float* y_scales,
                             const float* y_biases,
                             float* result);
    }

    /**
     * @brief Balanced FP8 kernel: more work per thread to hide latency.
     *
     * Uses the balanced DOT/GEMV launchers that stage more data per CTA to
     * reduce atomics and improve occupancy/latency balance.
     */
    template<int BlockSize, int ElementsPerThread = 32>
    class CudaManualKernelFloat8_Balanced final : public CudaKernelFloat8<BlockSize>
    {
    public:
        CudaManualKernelFloat8_Balanced()
        {
            BFP_CUDA_CHECK(cudaMalloc(&d_result_dot_, sizeof(float)));
        }

        ~CudaManualKernelFloat8_Balanced() override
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
        
        // ----------------------
        // DOT
        // ----------------------
        void dot(std::size_t n,
                         const Float8_E4M3*  x_elements,
                         const float*  x_scales,
                         const float*  x_biases, int incx,
                         const Float8_E4M3*  y_elements,
                         const float*  y_scales,
                         const float*  y_biases, int incy,
                         float*  result) override final
        {
            (void)incx;
            (void)incy;
            BFP_CUDA_CHECK(cudaMemset(d_result_dot_, 0, sizeof(float)));

            balance::launchDOTKernelBalanced<BlockSize>(n,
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
            // Plain matvec: alpha is applied; beta/y update is encoded on the host side.
            (void)lda;
            (void)incx;
            (void)incy;
            ensureGemvScratch(m);
            BFP_CUDA_CHECK(cudaMemset(d_result_gemv_, 0, m * sizeof(float)));

            balance::launchGEMVKernelBalanced<BlockSize, ElementsPerThread>(trans,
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

        float* d_result_dot_ = nullptr;
        float* d_result_gemv_ = nullptr;
        std::size_t d_result_gemv_capacity_ = 0;
    };

} // namespace bfp::cu::kernel
