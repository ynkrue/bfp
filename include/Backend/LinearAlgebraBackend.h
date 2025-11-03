#pragma once
#include "Types.h"
#include "Tensor/BlockVector.h"
#include "Tensor/BlockMatrix.h"

namespace Backend
{

    class LinearAlgebraBackend
    {

    public:
        virtual ~LinearAlgebraBackend() = default;

        // what type of float should this output be?
        // not const on purpose - if this could be made const, it would be desirable
        virtual float dot(Tensor::BlockVector& a, Tensor::BlockVector& b) = 0;
        virtual void matvec(Tensor::BlockMatrix& A, Tensor::BlockVector& b, Tensor::BlockVector& res) = 0;
        virtual void matmul(Tensor::BlockMatrix& A, Tensor::BlockMatrix& B, Tensor::BlockMatrix& res) = 0;
    };
}