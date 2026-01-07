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
        virtual void scale(std::size_t n,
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
        virtual void axpy(std::size_t n,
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
        virtual void copy(std::size_t n,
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
        virtual void swap(std::size_t n,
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
        virtual void dot(std::size_t n,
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
            std::size_t m, std::size_t n, std::size_t k,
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
            std::size_t m, std::size_t n,
            const S* alpha,
            const S* A, int lda,
            const S* x, int incx,
            const S* beta,
            S* y, int incy) = 0;
    };

    /**
     * @brief An abstract interface for BLAS-like kernel operations on block matrices/vectors.
     *        Operates directly on raw pointers to elements, scales, and biases.
     *        Supports block-size aware operations.
     * @tparam BlockSize Number of elements per block.
     * @tparam Element_T Type of the main matrix/vector elements.
     * @tparam Scale_T   Type of scaling factors (alpha, beta, etc.).
     * @tparam Bias_T    Type of biases or accumulation values.
     */
  template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    class KernelBaseBlock
    {
    public:
        /**
         * @brief Virtual destructor.
         * Required for a base class with virtual functions.
         */
        virtual ~KernelBaseBlock() {}

        // ----------------------------------------
        // BLAS Level 1 operations (vector operations)
        // ----------------------------------------

        /**
         * @brief x = alpha * x (element-wise scaling)
         * @param n Number of elements in the vector.
         * @param alpha Pointer to the scalar alpha.
         * @param x_elements Pointer to vector x elements.
         * @param x_scales Pointer to vector x scales.
         * @param x_biases Pointer to vector x biases.
         * @param incx Stride between elements of x.
         */
        virtual void scale(std::size_t n,
                           const Scale_T* alpha,
                           Element_T* x_elements, Scale_T* x_scales, Bias_T* x_biases, int incx) = 0;

        /**
         * @brief y = alpha * x + y
         * @param n Number of elements in the vectors.
         * @param alpha Pointer to the scalar alpha.
         * @param x_elements Pointer to vector x elements.
         * @param x_scales Pointer to vector x scales.
         * @param x_biases Pointer to vector x biases.
         * @param incx Stride between elements of x.
         * @param y_elements Pointer to vector y elements.
         * @param y_scales Pointer to vector y scales.
         * @param y_biases Pointer to vector y biases.
         * @param incy Stride between elements of y.
         */
        virtual void axpy(std::size_t n,
                          const Scale_T* alpha,
                          const Element_T* x_elements, const Scale_T* x_scales, const Bias_T* x_biases, int incx,
                          Element_T* y_elements, Scale_T* y_scales, Bias_T* y_biases, int incy) = 0;

        /**
         * @brief Copy vector: y = x
         * @param n Number of elements to copy.
         * @param x_elements Pointer to vector x elements.
         * @param x_scales Pointer to vector x scales.
         * @param x_biases Pointer to vector x biases.
         * @param incx Stride between elements of x.
         * @param y_elements Pointer to vector y elements.
         * @param y_scales Pointer to vector y scales.
         * @param y_biases Pointer to vector y biases.
         * @param incy Stride between elements of y.
         */
        virtual void copy(std::size_t n,
                          const Element_T* x_elements, const Scale_T* x_scales, const Bias_T* x_biases, int incx,
                          Element_T* y_elements, Scale_T* y_scales, Bias_T* y_biases, int incy) = 0;

        /**
         * @brief Swap vectors: x <-> y
         * @param n Number of elements to swap.
         * @param x_elements Pointer to vector x elements.
         * @param x_scales Pointer to vector x scales.
         * @param x_biases Pointer to vector x biases.
         * @param incx Stride between elements of x.
         * @param y_elements Pointer to vector y elements.
         * @param y_scales Pointer to vector y scales.
         * @param y_biases Pointer to vector y biases.
         * @param incy Stride between elements of y.
         */
        virtual void swap(std::size_t n,
                          Element_T* x_elements, Scale_T* x_scales, Bias_T* x_biases, int incx,
                          Element_T* y_elements, Scale_T* y_scales, Bias_T* y_biases, int incy) = 0;

        /**
         * @brief Same as functions above, but for structures out of 2d Blocks
         * @param m Number of rows of x.
         * @param n Number of columns of x.
         * @param alpha Pointer to the scalar alpha.
         * @param x_elements Pointer to vector x elements.
         * @param x_scales Pointer to vector x scales.
         * @param x_biases Pointer to vector x biases.
         * @param incx Stride between elements of x.
         */
        virtual void scale2D(std::size_t m, std::size_t n,
                             const Scale_T* alpha,
                             Element_T* x_elements, Scale_T* x_scales, Bias_T* x_biases, int incx) = 0;

        /**
         * @brief Same as functions above, but for structures out of 2d Blocks
         * @param m Number of rows of x.
         * @param n Number of columns of x.
         * @param alpha Pointer to the scalar alpha.
         * @param x_elements Pointer to vector x elements.
         * @param x_scales Pointer to vector x scales.
         * @param x_biases Pointer to vector x biases.
         * @param incx Stride between elements of x.
         * @param y_elements Pointer to vector y elements.
         * @param y_scales Pointer to vector y scales.
         * @param y_biases Pointer to vector y biases.
         * @param incy Stride between elements of y.
         */
        virtual void axpy2D(std::size_t m, std::size_t n,
                            const Scale_T* alpha,
                            const Element_T* x_elements, const Scale_T* x_scales, const Bias_T* x_biases, int incx,
                            Element_T* y_elements, Scale_T* y_scales, Bias_T* y_biases, int incy) = 0;

        /**
         * @brief Same as functions above, but for structures out of 2d Blocks
         * @param m Number of rows of x.
         * @param n Number of columns of x.
         * @param x_elements Pointer to vector x elements.
         * @param x_scales Pointer to vector x scales.
         * @param x_biases Pointer to vector x biases.
         * @param incx Stride between elements of x.
         * @param y_elements Pointer to vector y elements.
         * @param y_scales Pointer to vector y scales.
         * @param y_biases Pointer to vector y biases.
         * @param incy Stride between elements of y.
         */
        virtual void copy2D(std::size_t m, std::size_t n,
                            const Element_T* x_elements, const Scale_T* x_scales, const Bias_T* x_biases, int incx,
                            Element_T* y_elements, Scale_T* y_scales, Bias_T* y_biases, int incy) = 0;

        /**
         * @brief Same as functions above, but for structures out of 2d Blocks
         * @param n Number of elements to swap.
         * @param x_elements Pointer to vector x elements.
         * @param x_scales Pointer to vector x scales.
         * @param x_biases Pointer to vector x biases.
         * @param incx Stride between elements of x.
         * @param y_elements Pointer to vector y elements.
         * @param y_scales Pointer to vector y scales.
         * @param y_biases Pointer to vector y biases.
         * @param incy Stride between elements of y.
         */
        virtual void swap2D(std::size_t m, std::size_t n,
                            Element_T* x_elements, Scale_T* x_scales, Bias_T* x_biases, int incx,
                            Element_T* y_elements, Scale_T* y_scales, Bias_T* y_biases, int incy) = 0;
        /**
         * @brief Dot product: result = x^T * y
         * @param n Number of elements in the vectors.
         * @param x_elements Pointer to vector x elements.
         * @param x_scales Pointer to vector x scales.
         * @param x_biases Pointer to vector x biases.
         * @param incx Stride between elements of x.
         * @param y_elements Pointer to vector y elements.
         * @param y_scales Pointer to vector y scales.
         * @param y_biases Pointer to vector y biases.
         * @param incy Stride between elements of y.
         * @param result Pointer to the result (Bias_T).
         */
        virtual void dot(std::size_t n,
                         const Element_T* x_elements, const Scale_T* x_scales, const Bias_T* x_biases, int incx,
                         const Element_T* y_elements, const Scale_T* y_scales, const Bias_T* y_biases, int incy,
                         Bias_T* result) = 0;

        // ----------------------------------------
        // BLAS Level 3: GEMM (matrix-matrix multiply)
        // ----------------------------------------

        /**
         * @brief C = alpha * op(A) * op(B) + beta * C
         *        Operates on pointers to elements, scales, and biases.
         *        BlockSize can be used for blocked optimizations.
         * @param transa Transpose operation for A (KernelMatOp).
         * @param transb Transpose operation for B.
         * @param m Number of rows of op(A) and C.
         * @param n Number of columns of op(B) and C.
         * @param k Number of columns of op(A) and rows of op(B).
         * @param alpha Pointer to scalar alpha.
         * @param A_elements Pointer to matrix A elements.
         * @param A_scales Pointer to matrix A scales.
         * @param A_biases Pointer to matrix A biases.
         * @param lda Leading dimension of A.
         * @param B_elements Pointer to matrix B elements.
         * @param B_scales Pointer to matrix B scales.
         * @param B_biases Pointer to matrix B biases.
         * @param ldb Leading dimension of B.
         * @param beta Pointer to scalar beta.
         * @param C_elements Pointer to matrix C elements (input/output).
         * @param C_scales Pointer to matrix C scales.
         * @param C_biases Pointer to matrix C biases.
         * @param ldc Leading dimension of C.
         */
        virtual void gemm(KernelMatOp transa, KernelMatOp transb,
                          std::size_t m, std::size_t n, std::size_t k,
                          const Scale_T* alpha,
                          const Element_T* A_elements, const Scale_T* A_scales, const Bias_T* A_biases, int lda,
                          const Element_T* B_elements, const Scale_T* B_scales, const Bias_T* B_biases, int ldb,
                          const Scale_T* beta,
                          Element_T* C_elements, Scale_T* C_scales, Bias_T* C_biases, int ldc) = 0;

        // ----------------------------------------
        // BLAS Level 2: GEMV (matrix-vector multiply)
        // ----------------------------------------

        /**
         * @brief y = alpha * op(A) * x + beta * y
         *        Operates on pointers to elements, scales, and biases.
         *        BlockSize can be used for blocked optimizations.
         * @param trans Transpose operation for A.
         * @param m Number of rows of A.
         * @param n Number of columns of A.
         * @param alpha Pointer to scalar alpha.
         * @param A_elements Pointer to matrix A elements.
         * @param A_scales Pointer to matrix A scales.
         * @param A_biases Pointer to matrix A biases.
         * @param lda Leading dimension of A.
         * @param x_elements Pointer to vector x elements.
         * @param x_scales Pointer to vector x scales.
         * @param x_biases Pointer to vector x biases.
         * @param incx Stride between elements of x.
         * @param beta Pointer to scalar beta.
         * @param y Pointer to vector y elements (input/output).
         * @param y_scales Pointer to vector y scales.
         * @param y_biases Pointer to vector y biases.
         * @param incy Stride between elements of y.
         */
        virtual void gemv(KernelMatOp trans,
                          std::size_t m, std::size_t n,
                          const Scale_T* alpha,
                          const Element_T* A_elements, const Scale_T* A_scales, const Bias_T* A_biases, int lda,
                          const Element_T* x_elements, const Scale_T* x_scales, const Bias_T* x_biases, int incx,
                          const Scale_T* beta,
                          Element_T* y, Scale_T* y_scales, Bias_T* y_biases, int incy) = 0;
    };
}
