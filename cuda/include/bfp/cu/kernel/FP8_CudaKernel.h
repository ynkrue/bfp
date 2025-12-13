/**
 * @file FP8_CudaKernel.h
 * @brief Common CUDA FP8 kernel interface and Level-1 helpers.
 *
 * This header hosts the abstract FP8 block kernel used by all CUDA
 * implementations and the L1 launchers shared between manual/balanced/vectorised
 * variants. The design layers are:
 *   1) `CudaKernelFloat8` (this file) – adapts the block-aware `KernelBaseBlock`
 *      interface to CUDA, providing default Level-1 (scale/axpy/copy/swap)
 *      implementations and stubs for higher-level ops. It assumes device-resident
 *      pointers, FP8 elements (`Float8_E4M3` / `__nv_fp8_e4m3`), and per-block
 *      scale/bias in FP32. Alpha/beta are FP32 and accumulation is FP32.
 *   2) Derived kernels:
 *        - Manual: naïve mapping (1 element or small pack per thread), focused on
 *          correctness and simple control flow.
 *        - Balanced: increase work per thread to hide global-memory latency and
 *          overlap casting/arithmetics with memory stalls.
 *        - Vectorized: uses `__nv_fp8x4` vector loads and wider math to reduce
 *          instruction count and memory transactions when alignment permits.
 *   3) cuBLAS-backed FP8/FP32 bridges live separately.
 *
 * When extending kernels, ensure the alignment/stride requirements for FP8x4
 * vector loads are respected and keep accumulation in FP32 unless explicitly
 * documented otherwise.
 */
#pragma once

#include "bfp/cu/Config.h"
#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/kernel/KernelBase.h"
#include "bfp/utils.h"
#include "bfp/cu/cuda_utils.cuh"

#include <cuda_runtime.h>

namespace bfp::cu::kernel
{
    using cu::ELEMENTS_PER_THREAD;
    using cu::THREADS_PER_BLOCK;
    using cu::WARP_SIZE;

    namespace l1
    {
        /**
         * Launch vector scale (blockwise scale/bias untouched, alpha applied to scales).
         * Operates on device-resident inputs; alignment handled in the implementation.
         */
        template<int BlockSize>
        void launchScaleKernel(std::size_t n,
                               float* x_scales,
                               float* x_biases,
                               const float* alpha);

        /**
         * Launch y = alpha * x + y for blockwise FP8 vectors.
         * Scale/bias are applied in the kernel; alpha is FP32.
         */
        template<int BlockSize>
        void launchAxpyKernel(std::size_t n,
                              const Float8_E4M3* x_elements,
                              const float* x_scales,
                              const float* x_biases,
                              Float8_E4M3* y_elements,
                              float* y_scales,
                              float* y_biases,
                              const float* alpha);

        /**
         * Launch y = x copy for blockwise FP8 vectors.
         */
        template<int BlockSize>
        void launchCopyKernel(std::size_t n,
                              const Float8_E4M3* x_elements,
                              const float* x_scales,
                              const float* x_biases,
                              Float8_E4M3* y_elements,
                              float* y_scales,
                              float* y_biases);

        /**
         * Launch x <-> y swap for blockwise FP8 vectors.
         */
        template<int BlockSize>
        void launchSwapKernel(std::size_t n,
                              Float8_E4M3* x_elements,
                              float* x_scales,
                              float* x_biases,
                              Float8_E4M3* y_elements,
                              float* y_scales,
                              float* y_biases);
    }

    template<int BlockSize>
    class CudaKernelFloat8 : public bfp::kernel::KernelBaseBlock<BlockSize, Float8_E4M3, float, float>
    {
    public:
        ~CudaKernelFloat8() override = default;

    public:
        // ----------------------
        // Level 1: Vector ops
        // ----------------------
        void scale(std::size_t n,
                   const float* alpha,
                   Float8_E4M3* x_elements,
                   float* x_scales,
                   float* x_biases,
                   int incx) override
        {
            (void)x_elements; // unused
            (void)incx;       // unused

            l1::launchScaleKernel<BlockSize>(
                n,
                x_scales,
                x_biases,
                alpha);
        }

        void axpy(std::size_t n,
                  const float* alpha,
                  const Float8_E4M3* x_elements,
                  const float* x_scales,
                  const float* x_biases, int incx,
                  Float8_E4M3* y_elements,
                  float* y_scales,
                  float* y_biases, int incy) override
        {
            (void)incx; // unused
            (void)incy; // unused
            l1::launchAxpyKernel<BlockSize>(
                n,
                x_elements,
                x_scales,
                x_biases,
                y_elements,
                y_scales,
                y_biases,
                alpha);
        }

        void copy(std::size_t n,
                  const Float8_E4M3* x_elements,
                  const float* x_scales,
                  const float* x_biases, int incx,
                  Float8_E4M3* y_elements,
                  float* y_scales,
                  float* y_biases, int incy) override
        {
            (void)incx; // unused
            (void)incy; // unused
            l1::launchCopyKernel<BlockSize>(
                n,
                x_elements,
                x_scales,
                x_biases,
                y_elements,
                y_scales,
                y_biases);
        }

        void swap(std::size_t n,
                  Float8_E4M3* x_elements,
                  float* x_scales,
                  float* x_biases, int incx,
                  Float8_E4M3* y_elements,
                  float* y_scales,
                  float* y_biases, int incy) override
        {
            (void)incx; // unused
            (void)incy; // unused
            l1::launchSwapKernel<BlockSize>(
                n,
                x_elements,
                x_scales,
                x_biases,
                y_elements,
                y_scales,
                y_biases);
        }


        void dot(std::size_t n,
                 const Float8_E4M3* x_elements,
                 const float* x_scales,
                 const float* x_biases, int incx,
                 const Float8_E4M3* y_elements,
                 const float* y_scales,
                 const float* y_biases, int incy,
                 float* result) override
        {
            BFP_UNREACHABLE();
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
                  float* C_biases, int ldc) override

        {
            BFP_UNREACHABLE();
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
                  float* y_biases, int incy) override
        {
            BFP_UNREACHABLE();
        }

        void scale2D(std::size_t m, std::size_t n,
                     const float* alpha,
                     Float8_E4M3* x_elements,
                     float* x_scales,
                     float* x_biases,
                     int ldx) override
        {
            (void)ldx; // contiguous assumption
            if (m == 0 || n == 0)
                return;
            const std::size_t total = m * n;
            l1::launchScaleKernel<BlockSize>(
                total,
                x_scales,
                x_biases,
                alpha);
        }

        void axpy2D(std::size_t m, std::size_t n,
                    const float* alpha,
                    const Float8_E4M3* x_elements,
                    const float* x_scales,
                    const float* x_biases, int lda,
                    Float8_E4M3* y_elements,
                    float* y_scales,
                    float* y_biases, int ldy) override
        {
            (void)lda; // contiguous assumption
            (void)ldy;
            if (m == 0 || n == 0)
                return;
            const std::size_t total = m * n;
            l1::launchAxpyKernel<BlockSize>(
                total,
                x_elements,
                x_scales,
                x_biases,
                y_elements,
                y_scales,
                y_biases,
                alpha);
        }

        void copy2D(std::size_t m, std::size_t n,
                    const Float8_E4M3* x_elements,
                    const float* x_scales,
                    const float* x_biases, int lda,
                    Float8_E4M3* y_elements,
                    float* y_scales,
                    float* y_biases, int ldy) override
        {
            (void)lda; // contiguous assumption
            (void)ldy;
            if (m == 0 || n == 0)
                return;
            const std::size_t total = m * n;
            l1::launchCopyKernel<BlockSize>(
                total,
                x_elements,
                x_scales,
                x_biases,
                y_elements,
                y_scales,
                y_biases);
        }

        void swap2D(std::size_t m, std::size_t n,
                    Float8_E4M3* x_elements,
                    float* x_scales,
                    float* x_biases, int lda,
                    Float8_E4M3* y_elements,
                    float* y_scales,
                    float* y_biases, int ldy) override
        {
            (void)lda; // contiguous assumption
            (void)ldy;
            if (m == 0 || n == 0)
                return;
            const std::size_t total = m * n;
            l1::launchSwapKernel<BlockSize>(
                total,
                x_elements,
                x_scales,
                x_biases,
                y_elements,
                y_scales,
                y_biases);
        }
    };

} // namespace bfp::cu::kernel
