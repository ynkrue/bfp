#pragma once

#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/cu/kernel/FP8_CudaKernel.h"
#include "bfp/utils.h"
#include "bfp/cu/cuda_utils.cuh"

#include <cuda_runtime.h>

namespace bfp::cu::kernel
{
    using f8 = __nv_fp8_e4m3;

    namespace opt
    {
        template<int BlockSize>
        std::size_t requiredWorkspaceSize(std::size_t n)
        {
            if (n == 0)
            {
                return 1;
            }
            constexpr std::size_t elements_per_cta = bfp::cu::THREADS_PER_BLOCK * 4;
            const std::size_t blocks = (n + elements_per_cta - 1) / elements_per_cta;
            return blocks == 0 ? 1 : blocks;
        }

        template<int BlockSize>
        void launchDotKernelOpt(std::size_t n,
                                const Float8_E4M3* x_elements,
                                const float* x_scales,
                                const float* x_biases,
                                const Float8_E4M3* y_elements,
                                const float* y_scales,
                                const float* y_biases,
                                float* partial_vec);
    }

    template<int BlockSize>
    class CudaManualKernelFloat8_Optimized : public CudaKernelFloat8<BlockSize>
    {
    public:
        CudaManualKernelFloat8_Optimized() = default;
        ~CudaManualKernelFloat8_Optimized() override
        {
            releaseWorkspace();
        }

    public:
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

            const std::size_t required = opt::requiredWorkspaceSize<BlockSize>(n);
            ensureWorkspace(required);

            opt::launchDotKernelOpt<BlockSize>(n,
                                               x_elements,
                                               x_scales,
                                               x_biases,
                                               y_elements,
                                               y_scales,
                                               y_biases,
                                               workspace_);

            BFP_CUDA_CHECK(cudaMemcpyAsync(result,
                                           workspace_,
                                           sizeof(float),
                                           cudaMemcpyDeviceToHost,
                                           0));
            BFP_CUDA_CHECK(cudaStreamSynchronize(0));
        }

        // ----------------------
        // GEMM
        // ----------------------
        void gemm(bfp::kernel::KernelMatOp transa, bfp::kernel::KernelMatOp transb,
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
                          float*  C_biases, int ldc) override final
        {
            // TODO: Not implmeneted yet
        }

        // ----------------------
        // GEMV
        // ----------------------
        void gemv(bfp::kernel::KernelMatOp trans,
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
                          float*  y_biases, int incy) override final
        {
            // TODO: Not implmeneted yet
        }

    private:
        void ensureWorkspace(std::size_t required)
        {
            if (required <= workspace_size_)
            {
                return;
            }
            releaseWorkspace();
            BFP_CUDA_CHECK(cudaMalloc(&workspace_, required * sizeof(float)));
            workspace_size_ = required;
        }

        void releaseWorkspace()
        {
            if (!workspace_)
            {
                return;
            }
            BFP_CUDA_CHECK(cudaFree(workspace_));
            workspace_ = nullptr;
            workspace_size_ = 0;
        }

    private:
        float* workspace_{nullptr};
        std::size_t workspace_size_{0};
    };

} // namespace bfp::cu::kernel
