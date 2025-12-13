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
 * The manual variant currently allocates a temporary result buffer per dot call
 * and uses the default stream; callers should be aware of the overhead.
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
                                    const float* A_biases, int lda,
                                    const Float8_E4M3* x_elements,
                                    const float* x_scales,
                                    const float* x_biases, int incx,
                                    const float* beta,
                                    Float8_E4M3* y_elements,
                                    float* y_scales,
                                    float* y_biases, int incy);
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
        ~CudaManualKernelFloat8() override = default;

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
            float* deviceResult = nullptr;
            BFP_CUDA_CHECK(cudaMalloc(&deviceResult, sizeof(float)));
            BFP_CUDA_CHECK(cudaMemset(deviceResult, 0, sizeof(float)));

            manual::launchDOTKernelManual<BlockSize>(n,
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
            BFP_CUDA_CHECK(cudaStreamSynchronize(0));
            BFP_CUDA_CHECK(cudaFree(deviceResult));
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
            manual::launchGEMVKernelManual<BlockSize>(trans,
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
