#pragma once
#include "Types.h"
#include "Tensor/BlockVector.h"
#include "Tensor/BlockMatrix.h"
#include "Backend/LinearAlgebraBackend.h"
// Cuda headers

namespace Backend
{

    class CudaBackend : public LinearAlgebraBackend
    {

        cublasLtHandle_t handle;

        void ensure_device_buffers(QuantizedBlock& block) { /*...*/ }
        void launch_fp8_matmul(const Tensor::BlockMatrix& A, const Tensor::BlockMatrix& B, Tensor::BlockMatrix& res) { /*...*/ }

    public:
        CudaBackend() { /*...*/ }
        virtual ~CudaBackend() override { /*...*/ }

        // dissalow copying etc.
        CudaBackend(const CudaBackend&) = delete;
        CudaBackend& operator=(const CudaBackend&) = delete;
        CudaBackend(CudaBackend&&) = delete;
        CudaBackend& operator=(CudaBackend&&) = delete;

        // what type of float should this output be?
        float dot(Tensor::BlockVector& a, Tensor::BlockVector& b) override { /*...*/ };
        void matvec(Tensor::BlockMatrix& A, Tensor::BlockVector& b, Tensor::BlockVector& res) override { /*...*/ };
        void matmul(Tensor::BlockMatrix& A, Tensor::BlockMatrix& B, Tensor::BlockMatrix& res) override { /*...*/ };
    };
}