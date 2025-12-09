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
        void launchGEMVKernelManual_Reduction(bfp::kernel::KernelMatOp trans,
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
    class CudaManualKernelFloat8_Reduction : public CudaKernelFloat8<BlockSize>
    {
    public:
        ~CudaManualKernelFloat8_Reduction() override = default;

    public:
        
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
            manual::launchGEMVKernelManual_Reduction<BlockSize>(trans,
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
