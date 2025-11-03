#pragma once

namespace bfp::kernel
{
    enum class KernelMatOp
    {
        N = 0,
        T = 1,
        C = 2,
        HERMITAN = 2, /* synonym if CUBLAS_OP_C */
        CONJG = 3     /* conjugate, placeholder - not supported in the current release */
    };

    /**
     * @brief An abstract interface for cuBLAS-like kernel operations.
     * @tparam S The scalar data type (e.g., float, double, cuComplex).
     */
    template<typename S>
    class KernelBase
    {
    public:
        /**
         * @brief Virtual destructor.
         * Required for a base class with virtual functions.
         */
        virtual ~KernelBase() {}

        /**
         * @brief BLAS Level 1: y = alpha * x (element-wise scaling)
         * Corresponds to cublasSscale, cublasDscale, etc.
         * @param handle The cuBLAS library handle.
         * @param n The number of elements in the vector.
         * @param alpha Pointer to the scalar alpha (host or device, per pointer mode).
         * @param x Device pointer to the vector x.
         * @param incx Stride between elements of x.
         */
        virtual void scale(int n,
                           const S* alpha,
                           S* x, int incx) = 0;

        /**
         * @brief BLAS Level 1: y = alpha * x + y
         * Corresponds to cublasSaxpy, cublasDaxpy, etc.
         * @param handle The cuBLAS library handle.
         * @param n The number of elements in the vectors.
         * @param alpha Pointer to the scalar alpha (host or device).
         * @param x Device pointer to the vector x.
         * @param incx Stride between elements of x.
         * @param y Device pointer to the vector y (input/output).
         * @param incy Stride between elements of y.
         */
        virtual void axpy(int n,
                          const S* alpha,
                          const S* x, int incx,
                          S* y, int incy) = 0;

        /**
         * @brief BLAS Level 1: y = x
         * Corresponds to cublasScopy, cublasDcopy, etc.
         * @param handle The cuBLAS library handle.
         * @param n The number of elements to copy.
         * @param x Device pointer to the source vector x.
         * @param incx Stride between elements of x.
         * @param y Device pointer to the destination vector y.
         * @param incy Stride between elements of y.
         */
        virtual void copy(int n,
                          const S* x, int incx,
                          S* y, int incy) = 0;

        /**
         * @brief BLAS Level 1: y <-> x (swap vectors)
         * Corresponds to cublasSswap, cublasDswap, etc.
         * @param handle The cuBLAS library handle.
         * @param n The number of elements to swap.
         * @param x Device pointer to the vector x.
         * @param incx Stride between elements of x.
         * @param y Device pointer to the vector y.
         * @param incy Stride between elements of y.
         */
        virtual void swap(int n,
                          S* x, int incx,
                          S* y, int incy) = 0;

        /**
         * @brief BLAS Level 1: result = x^T * y (dot product)
         * Corresponds to cublasSdot, cublasDdot (or more modern cublasSdotu, etc.)
         * @param handle The cuBLAS library handle.
         * @param n The number of elements in the vectors.
         * @param x Device pointer to the vector x.
         * @param incx Stride between elements of x.
         * @param y Device pointer to the vector y.
         * @param incy Stride between elements of y.
         * @param result Pointer to the scalar result (host or device).
         */
        virtual void dot(int n,
                         const S* x, int incx,
                         const S* y, int incy,
                         S* result) = 0;

        /**
         * @brief BLAS Level 3: C = alpha * op(A) * op(B) + beta * C (matrix-matrix multiply)
         * Corresponds to cublasSgemm, cublasDgemm, etc.
         * @param handle The cuBLAS library handle.
         * @param transa Transpose operation for matrix A (CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_C).
         * @param transb Transpose operation for matrix B.
         * @param m Number of rows of op(A) and C.
         * @param n Number of columns of op(B) and C.
         * @param k Number of columns of op(A) and rows of op(B).
         * @param alpha Pointer to the scalar alpha.
         * @param A Device pointer to matrix A.
         * @param lda Leading dimension of A.
         * @param B Device pointer to matrix B.
         * @param ldb Leading dimension of B.
         * @param beta Pointer to the scalar beta.
         * @param C Device pointer to matrix C (input/output).
         * @param ldc Leading dimension of C.
         */
        virtual void gemm(
            KernelMatOp transa, KernelMatOp transb,
            int m, int n, int k,
            const S* alpha,
            const S* A, int lda,
            const S* B, int ldb,
            const S* beta,
            S* C, int ldc) = 0;

        /**
         * @brief BLAS Level 2: y = alpha * op(A) * x + beta * y (matrix-vector multiply)
         * Corresponds to cublasSgemv, cublasDgemv, etc.
         * @param handle The cuBLAS library handle.
         * @param trans Transpose operation for matrix A.
         * @param m Number of rows of matrix A.
         * @param n Number of columns of matrix A.
         * @param alpha Pointer to the scalar alpha.
         * @param A Device pointer to matrix A.
         * @param lda Leading dimension of A.
         * @param x Device pointer to vector x.
         * @param incx Stride between elements of x.
         * @param beta Pointer to the scalar beta.
         * @param y Device pointer to vector y (input/output).
         * @param incy Stride between elements of y.
         */
        virtual void gemv(
            KernelMatOp trans,
            int m, int n,
            const S* alpha,
            const S* A, int lda,
            const S* x, int incx,
            const S* beta,
            S* y, int incy) = 0;
    };
}
