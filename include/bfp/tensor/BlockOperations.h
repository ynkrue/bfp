#pragma once

#include <memory>
#include <cassert>
#include "bfp/tensor/BlockVector.h"
#include "bfp/tensor/BlockMatrix.h"
#include "bfp/kernel/FP8_CBlasKernel.h"
#include "bfp/kernel/FP8_ManualKernel.h"
#include "bfp/kernel/FP8_ManualKernel_Accumulate.h"
#include "bfp/kernel/FP8_ManualKernel_Vectorised.h"
//#include "bfp/kernel/FP8_ManualKernel_Vectorised_Alternative.h"
#if BFP_CUDA_ENABLED
#include "bfp/cu/kernel/FP8_CudaManualKernel.h"
#include "bfp/cu/kernel/FP8_CudaManualKernel_Tiled.h"
#include "bfp/cu/kernel/FP8_CudaManualKernel_Vectorized.h"
#include "bfp/cu/kernel/FP8_CudaManualKernel_Optimized.h"
#include "bfp/cu/kernel/FP8_CudaManualKernel_BalancedGEMV.h"
#include "bfp/cu/kernel/FP8_CudaManualKernel_ReductionGEMV.h"
#endif


namespace bfp
{

    // ==================== TYPE DEFINITIONS ====================

    using ElementT = Float8_E4M3;
    using ScaleT = float;
    using BiasT = float;

    // ==================== KERNEL FACTORY ====================

    enum KernelMode
    {
        BLAS,
        MANUAL,
        ACCUMULATE,
        VECTORISE,
        ALTERNATIVE,
#if BFP_CUDA_ENABLED
        CUBLAS,
        CUDA_MANUAL,
        CUDA_TILED,
        CUDA_VECTORISE,
        CUDA_OPT,
        CUDA_BALANCED,
        CUDA_REDUCTION
#endif
    };

    inline KernelMode g_kernelMode = KernelMode::BLAS;

    inline void
    setKernelMode(KernelMode value)
    {
        g_kernelMode = value;
    }

    namespace detail
    {
        template<int BlockSize>
        inline std::unique_ptr<kernel::KernelBaseBlock<BlockSize, ElementT, ScaleT, BiasT>>
        createBlockKernel(KernelMode mode)
        {
            switch (mode)
            {
            case (BLAS):
                return std::make_unique<kernel::CBlasKernelFloat8<BlockSize>>();
            case (MANUAL):
                return std::make_unique<kernel::ManualKernelFloat8<BlockSize>>();
            case (ACCUMULATE):
                return std::make_unique<kernel::ManualKernelFloat8_Accumulate<BlockSize>>();
            case (VECTORISE):
                return std::make_unique<kernel::ManualKernelFloat8_Vectorised<BlockSize>>();
            // case (ALTERNATIVE):
            // TODO: Not currently implmented
            //return std::make_unique<kernel::ManualKernelFloat8_Vectorised_Alternative<BlockSize>>();
#if BFP_CUDA_ENABLED
            case (CUBLAS):
            {
                auto kernel = std::make_unique<cu::kernel::CuBlasKernelFloat8<BlockSize>>();
                cublasHandle_t handle{};
                BFP_CUBLAS_CHECK(cublasCreate(&handle));
                kernel->setHandle(handle);
                return kernel;
            }
            case (CUDA_MANUAL):
                return std::make_unique<cu::kernel::CudaManualKernelFloat8<BlockSize>>();
            case (CUDA_TILED):
                return std::make_unique<cu::kernel::CudaManualKernelFloat8_Tiled<BlockSize>>();
            case (CUDA_VECTORISE):
                return std::make_unique<cu::kernel::CudaManualKernelFloat8_Vectorized<BlockSize>>();
            case (CUDA_OPT):
                return std::make_unique<cu::kernel::CudaManualKernelFloat8_Optimized<BlockSize>>();
            case (CUDA_BALANCED):
                return std::make_unique<cu::kernel::CudaManualKernelFloat8_Balanced<BlockSize>>();
            case (CUDA_REDUCTION):
                return std::make_unique<cu::kernel::CudaManualKernelFloat8_Reduction<BlockSize>>();
#endif
            default:
                return std::make_unique<kernel::CBlasKernelFloat8<BlockSize>>();
            }
        }
    }

    template<int BlockSize>
    inline kernel::KernelBaseBlock<BlockSize, ElementT, ScaleT, BiasT>&
    makeBlockKernel(KernelMode mode = g_kernelMode)
    {
        using KernelT = kernel::KernelBaseBlock<BlockSize, ElementT, ScaleT, BiasT>;
        thread_local std::unique_ptr<KernelT> kernel;
        thread_local KernelMode cachedMode = KernelMode::BLAS;
        thread_local bool initialized = false;

        if (!initialized || cachedMode != mode)
        {
            kernel = detail::createBlockKernel<BlockSize>(mode);
            cachedMode = mode;
            initialized = true;
        }
        assert(kernel);
        return *kernel;
    }

    // ==================== VECTOR OPERATORS ====================

    // x = alpha * x
    template<int BlockSize>
    inline BlockVector<BlockSize, ElementT, ScaleT, BiasT>&
    operator*=(BlockVector<BlockSize, ElementT, ScaleT, BiasT>& x, float alpha) noexcept
    {
        auto& kernel = makeBlockKernel<BlockSize>();
        kernel.scale((int)x.size(),
                     &alpha,
                     x.elements(), x.scales(), x.biases(), 1);
        return x;
    }

    // y = a + b
    template<int BlockSize>
    inline BlockVector<BlockSize, ElementT, ScaleT, BiasT>
    operator+(const BlockVector<BlockSize, ElementT, ScaleT, BiasT>& a,
              const BlockVector<BlockSize, ElementT, ScaleT, BiasT>& b) noexcept
    {
        assert(a.size() == b.size());
        BlockVector<BlockSize, ElementT, ScaleT, BiasT> c(a.size());
        auto& kernel = makeBlockKernel<BlockSize>();

        const ScaleT alpha = 1.0f;
        kernel.copy((int)a.size(),
                    a.elements(), a.scales(), a.biases(), 1,
                    c.elements(), c.scales(), c.biases(), 1);
        kernel.axpy((int)b.size(),
                    &alpha,
                    b.elements(), b.scales(), b.biases(), 1,
                    c.elements(), c.scales(), c.biases(), 1);
        return std::move(c);
    }

    // y = a - b
    template<int BlockSize>
    inline BlockVector<BlockSize, ElementT, ScaleT, BiasT>
    operator-(const BlockVector<BlockSize, ElementT, ScaleT, BiasT>& a,
              const BlockVector<BlockSize, ElementT, ScaleT, BiasT>& b) noexcept
    {
        assert(a.size() == b.size());
        BlockVector<BlockSize, ElementT, ScaleT, BiasT> c(a.size());
        auto& kernel = makeBlockKernel<BlockSize>();

        const ScaleT alpha = -1.0f;
        kernel.copy((int)a.size(),
                    a.elements(), a.scales(), a.biases(), 1,
                    c.elements(), c.scales(), c.biases(), 1);
        kernel.axpy((int)b.size(),
                    &alpha,
                    b.elements(), b.scales(), b.biases(), 1,
                    c.elements(), c.scales(), c.biases(), 1);
        return std::move(c);
    }

    // a += b
    template<int BlockSize>
    inline BlockVector<BlockSize, ElementT, ScaleT, BiasT>&
    operator+=(BlockVector<BlockSize, ElementT, ScaleT, BiasT>& a,
               const BlockVector<BlockSize, ElementT, ScaleT, BiasT>& b) noexcept
    {
        assert(a.size() == b.size());
        auto& kernel = makeBlockKernel<BlockSize>();
        const ScaleT alpha = 1.0f;
        kernel.axpy((int)b.size(),
                    &alpha,
                    b.elements(), b.scales(), b.biases(), 1,
                    a.elements(), a.scales(), a.biases(), 1);
        return a;
    }

    // a -= b
    template<int BlockSize>
    inline BlockVector<BlockSize, ElementT, ScaleT, BiasT>&
    operator-=(BlockVector<BlockSize, ElementT, ScaleT, BiasT>& a,
               const BlockVector<BlockSize, ElementT, ScaleT, BiasT>& b) noexcept
    {
        assert(a.size() == b.size());
        auto& kernel = makeBlockKernel<BlockSize>();
        const ScaleT alpha = -1.0f;
        kernel.axpy((int)b.size(),
                    &alpha,
                    b.elements(), b.scales(), b.biases(), 1,
                    a.elements(), a.scales(), a.biases(), 1);
        return a;
    }

    // scalar * vector
    template<int BlockSize>
    inline BlockVector<BlockSize, ElementT, ScaleT, BiasT>
    operator*(float alpha, const BlockVector<BlockSize, ElementT, ScaleT, BiasT>& x) noexcept
    {
        BlockVector<BlockSize, ElementT, ScaleT, BiasT> c(x.size());
        auto& kernel = makeBlockKernel<BlockSize>();

        kernel.copy((int)x.size(),
                    x.elements(), x.scales(), x.biases(), 1,
                    c.elements(), c.scales(), c.biases(), 1);
        kernel.scale((int)x.size(),
                     &alpha,
                     c.elements(), c.scales(), c.biases(), 1);
        return std::move(c);
    }

    // ===== Dot products =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr float BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::dot(
        const BlockVector<BlockSize, Element_T, Scale_T, Bias_T>& other) const noexcept
    {
        assert(length == other.size());

        float result;
        auto& kernel = makeBlockKernel<BlockSize>();
        kernel.dot(length,
                   storageElement.ptr(),
                   storageScale.ptr(),
                   storageBias.ptr(), 1,
                   other.storageElement.ptr(),
                   other.storageScale.ptr(),
                   other.storageBias.ptr(), 1,
                   &result);

        return result;
    }

    // ==================== MATRIX OPERATORS ====================

    template<int BlockSize>
    inline BlockMatrix<BlockSize, ElementT, ScaleT, BiasT>
    operator+(const BlockMatrix<BlockSize, ElementT, ScaleT, BiasT>& A,
              const BlockMatrix<BlockSize, ElementT, ScaleT, BiasT>& B) noexcept
    {
        assert(A.rows() == B.rows() && A.cols() == B.cols());
        BlockMatrix<BlockSize, ElementT, ScaleT, BiasT> C(A.rows(), A.cols());
        auto& kernel = makeBlockKernel<BlockSize>();

        const ScaleT alpha = 1.0f;

        //
        kernel.copy2D((int)A.rows(), (int)A.cols(),
                      A.elements(), A.scales(), A.biases(), 1,
                      C.elements(), C.scales(), C.biases(), 1);
        kernel.axpy2D((int)A.rows(), (int)A.cols(),
                      &alpha,
                      B.elements(), B.scales(), B.biases(), 1,
                      C.elements(), C.scales(), C.biases(), 1);
        return std::move(C);
    }

    template<int BlockSize>
    inline BlockMatrix<BlockSize, ElementT, ScaleT, BiasT>
    operator-(const BlockMatrix<BlockSize, ElementT, ScaleT, BiasT>& A,
              const BlockMatrix<BlockSize, ElementT, ScaleT, BiasT>& B) noexcept
    {
        assert(A.rows() == B.rows() && A.cols() == B.cols());
        BlockMatrix<BlockSize, ElementT, ScaleT, BiasT> C(A.rows(), A.cols());
        auto& kernel = makeBlockKernel<BlockSize>();

        const ScaleT alpha = -1.0f;
        kernel.copy2D((int)A.rows(), (int)A.cols(),
                      A.elements(), A.scales(), A.biases(), 1,
                      C.elements(), C.scales(), C.biases(), 1);
        kernel.axpy2D((int)A.rows(), (int)A.cols(),
                      &alpha,
                      B.elements(), B.scales(), B.biases(), 1,
                      C.elements(), C.scales(), C.biases(), 1);
        return std::move(C);
    }

    // ==================== MATRIX × MATRIX ====================

    template<int BlockSize>
    inline BlockMatrix<BlockSize, ElementT, ScaleT, BiasT>
    operator*(const BlockMatrix<BlockSize, ElementT, ScaleT, BiasT>& A,
              const BlockMatrix<BlockSize, ElementT, ScaleT, BiasT>& B) noexcept
    {
        assert(A.cols() == B.rows());
        BlockMatrix<BlockSize, ElementT, ScaleT, BiasT> C(A.rows(), B.cols());
        auto& kernel = makeBlockKernel<BlockSize>();

        const ScaleT alpha = 1.0f;
        const ScaleT beta = 0.0f;

        kernel.gemm(kernel::KernelMatOp::N, kernel::KernelMatOp::N,
                    (int)A.rows(), (int)B.cols(), (int)A.cols(),
                    &alpha,
                    A.elements(), A.scales(), A.biases(), (int)A.rows(),
                    B.elements(), B.scales(), B.biases(), (int)B.rows(),
                    &beta,
                    C.elements(), C.scales(), C.biases(), (int)C.rows());

        return std::move(C);
    }

    // ==================== MATRIX × VECTOR ====================

    template<int BlockSize>
    inline BlockVector<BlockSize, ElementT, ScaleT, BiasT>
    operator*(const BlockMatrix<BlockSize, ElementT, ScaleT, BiasT>& A,
              const BlockVector<BlockSize, ElementT, ScaleT, BiasT>& x) noexcept
    {
        assert(A.cols() == x.size());
        BlockVector<BlockSize, ElementT, ScaleT, BiasT> y(A.rows());
        auto& kernel = makeBlockKernel<BlockSize>();

        const ScaleT alpha = 1.0f;
        const ScaleT beta = 0.0f;

        kernel.gemv(kernel::KernelMatOp::N,
                    (int)A.rows(), (int)A.cols(),
                    &alpha,
                    A.elements(), A.scales(), A.biases(), (int)A.rows(),
                    x.elements(), x.scales(), x.biases(), 1,
                    &beta,
                    y.elements(), y.scales(), y.biases(), 1);

        return std::move(y);
    }

} // namespace bfp
