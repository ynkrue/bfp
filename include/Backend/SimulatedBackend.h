#pragma once
#include "Types.h"
#include "Tensor/BlockVector.h"
#include "Tensor/BlockMatrix.h"
#include "Storage/QuantizedBlock.h"
#include "Backend/LinearAlgebraBackend.h"
#include "Quantization/Quatnizer.h"
#include <span>
#include <vector>

namespace Backend
{

    class SimulatedBackend : public LinearAlgebraBackend
    {

        std::vector<float> scratch_buffer;
        Quantization::Quantizer</*...*/> quantizer;

        std::span<float> decode_to_fp32(const Storage::QuantizedBlock& block) { /*...*/ }
        void accumulate_fp32(std::span<float>& lhs, std::span<float> rhs) { /*...*/ }

    public:
        SimulatedBackend() { /*...*/ }
        virtual ~SimulatedBackend() override = default;

        // dissalow copying etc.
        SimulatedBackend(const SimulatedBackend&) = delete;
        SimulatedBackend& operator=(const SimulatedBackend&) = delete;
        SimulatedBackend(SimulatedBackend&&) = delete;
        SimulatedBackend& operator=(SimulatedBackend&&) = delete;

        float dot(Tensor::BlockVector& a, Tensor::BlockVector& b) override { /*...*/ };
        void matvec(Tensor::BlockMatrix& A, Tensor::BlockVector& b, Tensor::BlockVector& res) override { /*...*/ };
        void matmul(Tensor::BlockMatrix& A, Tensor::BlockMatrix& B, Tensor::BlockMatrix& res) override { /*...*/ };
    };
}