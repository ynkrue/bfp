#pragma once
#include "bfp/tensor/BasicMatrix.h"
#include "bfp/tensor/BasicVector.h"
#include "bfp/kernel/CBlasKernel.h"
#include "bfp/Memory.h"
#include "bfp/kernel/CBlasKernel.h"
#if BFP_CUDA_ENABLED
#include "bfp/cu/kernel/CuBlasKernel.h"
#endif

namespace bfp
{

    using bfp::Matrix;
    using bfp::Vector;

    inline std::unique_ptr<kernel::KernelBase<float>> makeBasicKernel(MemoryType memType)
    {
        if (memType == bfp::MemoryType::HOST)
        {
            return std::make_unique<kernel::CBlasKernel<float>>();
        }
#if BFP_CUDA_ENABLED
        else if (memType == bfp::MemoryType::DEVICE)
        {

            // TODO: Move create handle to higher level
            cublasHandle_t handle{};
            BFP_CUBLAS_CHECK(cublasCreate(&handle));
            auto kernel = std::make_unique<cu::kernel::CuBlasKernel<float>>(handle);

            return kernel;
        }
#endif
        else
        {
            assert(false && "basic vetor does not support other memory types than HOST and DEVICE");
            return nullptr;
        }
    }

    // ==================== VECTOR OPERATORS ====================
    // scale x = alpha * x
    inline void scale(float alpha, Vector<float>& x) noexcept
    {
        auto kernel = makeBasicKernel(x.memType());
        kernel->scale((int)x.size(),
                     &alpha,
                     x.data(), 1);
    }

    // axpy
    inline void axpy(const float alpha, const Vector<float>& x, Vector<float>& y) noexcept
    {
        auto kernel = makeBasicKernel(x.memType());
        kernel->axpy((int)x.size(),
                    &alpha,
                    x.data(), 1,
                    y.data(), 1);
    }

    // copy
    inline void copy(const Vector<float>& x, Vector<float>& y) noexcept
    {
        auto kernel = makeBasicKernel(x.memType());
        kernel->copy((int)x.size(),
                    x.data(), 1,
                    y.data(), 1);
    }

    inline Vector<float> operator+(const Vector<float>& a, const Vector<float>& b) noexcept
    {
        assert(a.size() == b.size());
        auto kernel = makeBasicKernel(a.memType());
        Vector<float> c(a.size());
        kernel->copy((int)a.size(), a.data(), 1, c.data(), 1);
        const float alpha = 1.0f;
        kernel->axpy((int)b.size(), &alpha, b.data(), 1, c.data(), 1);
        return std::move(c);
    }

    inline Vector<float> operator-(const Vector<float>& a, const Vector<float>& b) noexcept
    {
        assert(a.size() == b.size());
        auto kernel = makeBasicKernel(a.memType());
        Vector<float> c(a.size());
        kernel->copy((int)a.size(), a.data(), 1, c.data(), 1);
        const float alpha = -1.0f;
        kernel->axpy((int)b.size(), &alpha, b.data(), 1, c.data(), 1);
        return std::move(c);
    }

    inline Vector<float>& operator+=(Vector<float>& a, const Vector<float>& b) noexcept
    {
        assert(a.size() == b.size());
        auto kernel = makeBasicKernel(a.memType());
        const float alpha = 1.0f;
        kernel->axpy((int)b.size(), &alpha, b.data(), 1, a.data(), 1);
        return a;
    }

    inline Vector<float>& operator-=(Vector<float>& a, const Vector<float>& b) noexcept
    {
        assert(a.size() == b.size());
        auto kernel = makeBasicKernel(a.memType());
        const float alpha = -1.0f;
        kernel->axpy((int)b.size(), &alpha, b.data(), 1, a.data(), 1);
        return a;
    }

    // ==================== MATRIX OPERATORS ====================
    // scale x = alpha * x
    inline void scale(Matrix<float>& x, float alpha) noexcept
    {
        auto kernel = makeBasicKernel(x.memType());
        kernel->scale((int)x.size(),
                     &alpha,
                     x.data(), 1);
    }

    // axpy
    inline void axpy(const float alpha, const Matrix<float>& x, Matrix<float>& y) noexcept
    {
        auto kernel = makeBasicKernel(x.memType());
        kernel->axpy((int)x.size(),
                    &alpha,
                    x.data(), 1,
                    y.data(), 1);
    }

    // copy
    inline void copy(const Matrix<float>& x, Matrix<float>& y) noexcept
    {
        auto kernel = makeBasicKernel(x.memType());
        kernel->copy((int)x.size(),
                    x.data(), 1,
                    y.data(), 1);
    }

    inline Matrix<float> operator+(const Matrix<float>& A, const Matrix<float>& B) noexcept
    {
        assert(A.rows() == B.rows() && A.cols() == B.cols());
        auto kernel = makeBasicKernel(A.memType());
        Matrix<float> C(A.rows(), A.cols());
        kernel->copy((int)A.size(), A.data(), 1, C.data(), 1);
        const float alpha = 1.0f;
        kernel->axpy((int)B.size(), &alpha, B.data(), 1, C.data(), 1);
        return std::move(C);
    }

    inline Matrix<float> operator-(const Matrix<float>& A, const Matrix<float>& B) noexcept
    {
        assert(A.rows() == B.rows() && A.cols() == B.cols());
        auto kernel = makeBasicKernel(A.memType());
        Matrix<float> C(A.rows(), A.cols());
        kernel->copy((int)A.size(), A.data(), 1, C.data(), 1);
        const float alpha = -1.0f;
        kernel->axpy((int)B.size(), &alpha, B.data(), 1, C.data(), 1);
        return std::move(C);
    }

    inline Matrix<float>& operator+=(Matrix<float>& A, const Matrix<float>& B) noexcept
    {
        assert(A.rows() == B.rows() && A.cols() == B.cols());
        auto kernel = makeBasicKernel(A.memType());
        const float alpha = 1.0f;
        kernel->axpy((int)B.size(), &alpha, B.data(), 1, A.data(), 1);
        return A;
    }

    inline Matrix<float>& operator-=(Matrix<float>& A, const Matrix<float>& B) noexcept
    {
        assert(A.rows() == B.rows() && A.cols() == B.cols());
        auto kernel = makeBasicKernel(A.memType());
        const float alpha = -1.0f;
        kernel->axpy((int)B.size(), &alpha, B.data(), 1, A.data(), 1);
        return A;
    }

    // ==================== MATRIX × MATRIX ====================

    inline Matrix<float> operator*(const Matrix<float>& A, const Matrix<float>& B) noexcept
    {
        assert(A.cols() == B.rows());
        auto kernel = makeBasicKernel(A.memType());
        Matrix<float> C(A.rows(), B.cols());
        const float alpha = 1.0f;
        const float beta = 0.0f;
        kernel->gemm(kernel::KernelMatOp::N, kernel::KernelMatOp::N,
                     (int)A.rows(), (int)B.cols(), (int)A.cols(),
                     &alpha,
                     A.data(), (int)A.rows(),
                     B.data(), (int)B.rows(),
                     &beta,
                     C.data(), (int)C.rows());
        return std::move(C);
    }

    inline Matrix<float>& operator*=(Matrix<float>& A, const Matrix<float>& B) noexcept
    {
        A = A * B;
        return A;
    }

    // ==================== MATRIX × VECTOR ====================

    inline Vector<float> operator*(const Matrix<float>& A, const Vector<float>& x) noexcept
    {
        assert(A.cols() == x.size());
        auto kernel = makeBasicKernel(A.memType());
        Vector<float> y(A.rows(), A.memType());
        const float alpha = 1.0f;
        const float beta = 0.0f;
        kernel->gemv(kernel::KernelMatOp::N,
                     (int)A.rows(), (int)A.cols(),
                     &alpha,
                     A.data(), (int)A.rows(),
                     x.data(), 1,
                     &beta,
                     y.data(), 1);
        return std::move(y);
    }

} // namespace bfp
