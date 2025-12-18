#pragma once

#include <cassert>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include "bfp/tensor/BlockVector.h"
#include "bfp/tensor/BasicVector.h"
#include "bfp/tensor/BlockMatrix.h"
#include "bfp/kernel/FP8_CBlasKernel.h"
#include "bfp/kernel/FP8_ManualKernel.h"
#include "bfp/kernel/FP8_ManualKernel_Accumulate.h"
#include "bfp/kernel/FP8_ManualKernel_Vectorised.h"
#if BFP_CUDA_ENABLED
#include "bfp/cu/kernel/FP8_CudaManualKernel.h"
#include "bfp/cu/kernel/FP8_CudaManualKernel_Balanced.h"
#include "bfp/cu/kernel/FP8_CudaManualKernel_Vectorized.h"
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
#if BFP_CUDA_ENABLED
        CUBLAS,
        CUDA_MANUAL,
        CUDA_BALANCED,
        CUDA_VECTORISE
#endif
    };

    inline KernelMode g_hostKernelMode = KernelMode::BLAS;
#if BFP_CUDA_ENABLED
    inline KernelMode g_deviceKernelMode = KernelMode::CUBLAS;
#endif

    namespace detail
    {
        constexpr bool isHostMode(KernelMode mode)
        {
            switch (mode)
            {
            case BLAS:
            case MANUAL:
            case ACCUMULATE:
            case VECTORISE:
                return true;
            default:
                return false;
            }
        }

        inline KernelMode currentKernelMode(MemoryType memType)
        {
            switch (memType)
            {
            case MemoryType::HOST:
                return g_hostKernelMode;
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
                return g_deviceKernelMode;
#endif
            default:
                BFP_UNREACHABLE();
            }
        }

        inline void setKernelModeValue(MemoryType memType, KernelMode mode)
        {
            switch (memType)
            {
            case MemoryType::HOST:
                g_hostKernelMode = mode;
                break;
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
                g_deviceKernelMode = mode;
                break;
#endif
            default:
                BFP_UNREACHABLE();
            }
        }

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
            case (CUDA_BALANCED):
                return std::make_unique<cu::kernel::CudaManualKernelFloat8_Balanced<BlockSize>>();
            case (CUDA_VECTORISE):
                return std::make_unique<cu::kernel::CudaManualKernelFloat8_Vectorized<BlockSize>>();
#endif
            default:
                return std::make_unique<kernel::CBlasKernelFloat8<BlockSize>>();
            }
        }

        template<int BlockSize>
        using KernelT = kernel::KernelBaseBlock<BlockSize, ElementT, ScaleT, BiasT>;

        template<int BlockSize>
        inline std::unordered_map<KernelMode, std::unique_ptr<KernelT<BlockSize>>>&
        kernelStore(MemoryType memType)
        {
            static std::unordered_map<KernelMode, std::unique_ptr<KernelT<BlockSize>>> hostKernels;
#if BFP_CUDA_ENABLED
            static std::unordered_map<KernelMode, std::unique_ptr<KernelT<BlockSize>>> deviceKernels;
#endif
            switch (memType)
            {
            case MemoryType::HOST:
                return hostKernels;
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
                return deviceKernels;
#endif
            default:
                BFP_UNREACHABLE();
            }
        }

        template<int BlockSize>
        inline std::mutex& kernelStoreMutex(MemoryType memType)
        {
            static std::mutex hostMutex;
#if BFP_CUDA_ENABLED
            static std::mutex deviceMutex;
#endif
            switch (memType)
            {
            case MemoryType::HOST:
                return hostMutex;
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
                return deviceMutex;
#endif
            default:
                BFP_UNREACHABLE();
            }
        }

        template<int BlockSize>
        inline KernelT<BlockSize>&
        getOrCreateKernel(MemoryType memType, KernelMode mode)
        {
            auto& store = kernelStore<BlockSize>(memType);
            auto& mutex = kernelStoreMutex<BlockSize>(memType);
            std::lock_guard<std::mutex> lock(mutex);
            auto& entry = store[mode];
            if (!entry)
            {
                entry = createBlockKernel<BlockSize>(mode);
            }
            assert(entry);
            return *entry;
        }

        inline void validateKernelSelection(KernelMode mode, MemoryType memType)
        {
            switch (memType)
            {
            case MemoryType::HOST:
                assert(isHostMode(mode) && "Selected kernel requires device memory");
                break;
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
                assert(!isHostMode(mode) && "Selected kernel requires CUDA memory");
                break;
#endif
            default:
                BFP_UNREACHABLE();
            }
        }
    } // namespace detail

    inline void setKernelMode(MemoryType memType, KernelMode value);

    inline void setKernelMode(KernelMode value)
    {
        if (detail::isHostMode(value))
        {
            setKernelMode(MemoryType::HOST, value);
        }
#if BFP_CUDA_ENABLED
        else
        {
            setKernelMode(MemoryType::DEVICE, value);
        }
#else
        else
        {
            BFP_UNREACHABLE();
        }
#endif
    }

    inline void setKernelMode(MemoryType memType, KernelMode value)
    {
        detail::validateKernelSelection(value, memType);
        detail::setKernelModeValue(memType, value);
    }

    template<int BlockSize>
    inline kernel::KernelBaseBlock<BlockSize, ElementT, ScaleT, BiasT>&
    makeBlockKernel(MemoryType memType, std::optional<KernelMode> mode = std::nullopt)
    {
        const auto desiredMode = mode.value_or(detail::currentKernelMode(memType));
        detail::validateKernelSelection(desiredMode, memType);
        return detail::getOrCreateKernel<BlockSize>(memType, desiredMode);
    }

    // ==================== VECTOR OPERATORS ====================
    // scale x = alpha * x
    template<int BlockSize>
    inline void scale(float alpha, BlockVector<BlockSize, ElementT, ScaleT, BiasT>& x) noexcept
    {
        auto memType = x.memType();
        auto& kernel = makeBlockKernel<BlockSize>(memType);
        kernel.scale((int)x.size(),
                     &alpha,
                     x.elements(), x.scales(), x.biases(), 1);
    }

    // axpy
    template<int BlockSize>
    inline void axpy(const float alpha, BlockVector<BlockSize, ElementT, ScaleT, BiasT>& x, BlockVector<BlockSize, ElementT, ScaleT, BiasT>& y) noexcept
    {
        auto memType = x.memType();
        auto& kernel = makeBlockKernel<BlockSize>(memType);
        kernel.axpy((int)x.size(),
                    &alpha,
                    x.elements(), x.scales(), x.biases(), 1,
                    y.elements(), y.scales(), y.biases(), 1);
    }

    template<int BlockSize>

    // copy
    inline void copy(BlockVector<BlockSize, ElementT, ScaleT, BiasT>& x, BlockVector<BlockSize, ElementT, ScaleT, BiasT>& y) noexcept
    {
        auto memType = x.memType();
        auto& kernel = makeBlockKernel<BlockSize>(memType);
        kernel.copy((int)x.size(),
                    x.elements(), x.scales(), x.biases(), 1,
                    y.elements(), y.scales(), y.biases(), 1);
    }

    // x = alpha * x
    template<int BlockSize>
    inline BlockVector<BlockSize, ElementT, ScaleT, BiasT>&
    operator*=(BlockVector<BlockSize, ElementT, ScaleT, BiasT>& x, float alpha) noexcept
    {
        auto memType = x.memType();
        auto& kernel = makeBlockKernel<BlockSize>(memType);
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
        assert(a.memType() == b.memType());
        auto memType = a.memType();
        BlockVector<BlockSize, ElementT, ScaleT, BiasT> c(a.size(), memType);
        auto& kernel = makeBlockKernel<BlockSize>(memType);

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
        assert(a.memType() == b.memType());
        auto memType = a.memType();
        BlockVector<BlockSize, ElementT, ScaleT, BiasT> c(a.size(), memType);
        auto& kernel = makeBlockKernel<BlockSize>(memType);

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
        assert(a.memType() == b.memType());
        auto memType = a.memType();
        auto& kernel = makeBlockKernel<BlockSize>(memType);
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
        assert(a.memType() == b.memType());
        auto memType = a.memType();
        auto& kernel = makeBlockKernel<BlockSize>(memType);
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
        auto memType = x.memType();
        BlockVector<BlockSize, ElementT, ScaleT, BiasT> c(x.size(), memType);
        auto& kernel = makeBlockKernel<BlockSize>(memType);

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
        assert(memType() == other.memType());

        float result;
        auto memTypeValue = memType();
        auto& kernel = makeBlockKernel<BlockSize>(memTypeValue);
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
        assert(A.memType() == B.memType());
        auto memType = A.memType();
        BlockMatrix<BlockSize, ElementT, ScaleT, BiasT> C(A.rows(), A.cols(), memType);
        auto& kernel = makeBlockKernel<BlockSize>(memType);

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
        assert(A.memType() == B.memType());
        auto memType = A.memType();
        BlockMatrix<BlockSize, ElementT, ScaleT, BiasT> C(A.rows(), A.cols(), memType);
        auto& kernel = makeBlockKernel<BlockSize>(memType);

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
        assert(A.memType() == B.memType());
        auto memType = A.memType();
        BlockMatrix<BlockSize, ElementT, ScaleT, BiasT> C(A.rows(), B.cols(), memType);
        auto& kernel = makeBlockKernel<BlockSize>(memType);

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
        assert(A.memType() == x.memType());
        auto memType = A.memType();
        BlockVector<BlockSize, ElementT, ScaleT, BiasT> y(A.rows(), memType);
        auto& kernel = makeBlockKernel<BlockSize>(memType);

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

    // return value float vector
    template<int BlockSize>
    inline Vector<float>
    MatVecMult_to_float(const BlockMatrix<BlockSize, ElementT, ScaleT, BiasT>& A,
                        const BlockVector<BlockSize, ElementT, ScaleT, BiasT>& x) noexcept
    {
        assert(A.cols() == x.size());
        assert(A.memType() == x.memType());
        auto memType = A.memType();
        Vector<float> y(A.rows(), memType);

        const ScaleT alpha = 1.0f;
        const ScaleT beta = 0.0f;

        std::make_unique<cu::kernel::CudaManualKernelFloat8_Vectorized<BlockSize>>()->gemvFloat(kernel::KernelMatOp::N,
                                                                                                (int)A.rows(), (int)A.cols(),
                                                                                                &alpha,
                                                                                                A.elements(), A.scales(), A.biases(), (int)A.rows(),
                                                                                                x.elements(), x.scales(), x.biases(), 1,
                                                                                                &beta,
                                                                                                y.data(), 1);

        return std::move(y);
    }

} // namespace bfp
