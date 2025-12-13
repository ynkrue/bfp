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
                                    const float* A_biases, int lda,
                                    const Float8_E4M3* x_elements,
                                    const float* x_scales,
                                    const float* x_biases, int incx,
                                    const float* beta,
                                    Float8_E4M3* y_elements,
                                    float* y_scales,
                                    float* y_biases, int incy);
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
        ~CudaManualKernelFloat8_Balanced() override = default;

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
            if (n == 0)
            {
                *result = 0.0f;
                return;
            }

            float* deviceResult = nullptr;
            BFP_CUDA_CHECK(cudaMalloc(&deviceResult, sizeof(float)));
            BFP_CUDA_CHECK(cudaMemset(deviceResult, 0, sizeof(float)));

            balance::launchDOTKernelBalanced<BlockSize>(n,
                                                   x_elements,
                                                   x_scales,
                                                   x_biases,
                                                   y_elements,
                                                   y_scales,
                                                   y_biases,
                                                   deviceResult);

            BFP_CUDA_CHECK(cudaMemcpy(result,
                                           deviceResult,
                                           sizeof(float),
                                           cudaMemcpyDeviceToHost));
            BFP_CUDA_CHECK(cudaFree(deviceResult));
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
            balance::launchGEMVKernelBalanced<BlockSize, ElementsPerThread>(trans,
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
    };

} // namespace bfp::cu::kernel
