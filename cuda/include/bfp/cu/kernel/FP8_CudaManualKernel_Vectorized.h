#pragma once

/**
 * @file FP8_CudaManualKernel_Vectorized.h
 * @brief Vectorized FP8 kernels using FP8x4 loads and warp-level reductions.
 *
 * Builds on the manual/balanced variants by loading/storing FP8 values as
 * `__nv_fp8x4_e4m3` packs where alignment allows, reducing memory transactions
 * and instruction count. Accumulation remains in FP32. A persistent device
 * buffer is used for dot results to avoid per-call allocations.
 */

#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/cu/kernel/FP8_CudaKernel.h"
#include "bfp/utils.h"
#include "bfp/cu/cuda_utils.cuh"

#include <cuda_runtime.h>

namespace bfp::cu::kernel
{
    using f8 = __nv_fp8_e4m3;

    namespace vec
    {

        template<int BlockSize>
        void launchDOTKernelVec(std::size_t n,
                                const Float8_E4M3* x_elements,
                                const float* x_scales,
                                const float* x_biases,
                                const Float8_E4M3* y_elements,
                                const float* y_scales,
                                const float* y_biases,
                                float* result);

        template<int BlockSize, int ElementsPerThread>
        void launchGEMVKernelVectorized(bfp::kernel::KernelMatOp trans,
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
     * @brief Vectorized FP8 kernel leveraging FP8x4 memory ops and shared scale/bias caching.
     */
    template<int BlockSize>
    class CudaManualKernelFloat8_Vectorized final : public CudaKernelFloat8<BlockSize>
    {
    public:
        CudaManualKernelFloat8_Vectorized()
        {
            BFP_CUDA_CHECK(cudaMalloc(&d_result_, sizeof(float)));
        }
        ~CudaManualKernelFloat8_Vectorized()
        {
            if (d_result_)
            {
                cudaError_t err = cudaFree(d_result_);
                if (err == cudaErrorCudartUnloading)
                {
                    (void)cudaGetLastError();
                }
                else
                {
                    BFP_CUDA_CHECK(err);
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
            BFP_CUDA_CHECK(cudaMemset(d_result_, 0, sizeof(float)));

            vec::launchDOTKernelVec<BlockSize>(n,
                                               x_elements,
                                               x_scales,
                                               x_biases,
                                               y_elements,
                                               y_scales,
                                               y_biases,
                                               d_result_);

            BFP_CUDA_CHECK(cudaMemcpy(result,
                                      d_result_,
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
            vec::launchGEMVKernelVectorized<BlockSize, 32>(trans,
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

    private:
        float* d_result_ = nullptr;
    };

} // namespace bfp::cu::kernel
