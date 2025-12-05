#pragma once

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
        void launchDotKernelManual(std::size_t n,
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
                                    float* y_biases, int incy,
                                    cudaStream_t stream);
    }

    template<int BlockSize>
    class CudaManualKernelFloat8 : public CudaKernelFloat8<BlockSize>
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
            BFP_CUDA_CHECK(cudaMemsetAsync(deviceResult, 0, sizeof(float),
                                           this->stream_));

            manual::launchDotKernelManual<BlockSize>(n,
                                                     x_elements,
                                                     x_scales,
                                                     x_biases,
                                                     y_elements,
                                                     y_scales,
                                                     y_biases,
                                                     deviceResult,
                                                     this->stream_);

            BFP_CUDA_CHECK(cudaMemcpyAsync(result,
                                           deviceResult,
                                           sizeof(float),
                                           cudaMemcpyDeviceToHost,
                                           this->stream_));
            BFP_CUDA_CHECK(cudaStreamSynchronize(this->stream_));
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
                                                      y_biases, incy,
                                                      this->stream());
        }
    };

} // namespace bfp::cu::kernel
