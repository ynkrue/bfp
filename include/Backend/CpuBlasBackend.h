#pragma once
#include "Types.h"
#include "Tensor/BlockVector.h"
#include "Tensor/BlockMatrix.h"
#include "Backend/LinearAlgebraBackend.h"
#include "Quantization/Quantizer.h"
#include <vector>
// blas headers

namespace Backend
{

    class CpuBlasBackend : public LinearAlgebraBackend
    {

        // this does not mean anything yet
        cblas::Context handle;
        Quantization::Quantizer</*...*/> quantizer;

        DenseMatrix_t upload(const Tensor::BlockMatrix& A) { /*...*/ }
        DenseMatrix_t run_gemm(const DenseMatrix_t& A, const DenseMatrix_t& B) { /*...*/ }

    public:
        CpuBlasBackend() { /*...*/ }
        virtual ~CpuBlasBackend() override = default;

        // disallow copying etc.
        CpuBlasBackend(const CpuBlasBackend&) = delete;
        CpuBlasBackend& operator=(const CpuBlasBackend&) = delete;
        CpuBlasBackend(CpuBlasBackend&&) = delete;
        CpuBlasBackend& operator=(CpuBlasBackend&&) = delete;

        float dot(Tensor::BlockVector& a, Tensor::BlockVector& b) override { /*...*/ };
        void matvec(Tensor::BlockMatrix& A, Tensor::BlockVector& b, Tensor::BlockVector& res) override { /*...*/ };
        void matmul(Tensor::BlockMatrix& A, Tensor::BlockMatrix& B, Tensor::BlockMatrix& res) override { /*...*/ };
    };
}
