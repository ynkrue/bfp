#pragma once

#include <cstdint>
#include <vector>

namespace bfp
{
    using size_t = std::uint64_t;
    using index_t = std::uint64_t;

    namespace scalar
    {
        using e4m3_t = std::uint8_t;
        using scale_t = float;
        using bias_t = float;
    }

    namespace storage
    {
        using size_t = std::uint64_t;
    }

    namespace tensor
    {
        using size_t = std::uint64_t;
    }

    namespace quantization
    {
        using size_t = std::uint64_t;
    }

    namespace backend
    {
        // Decide on matrix type here
        using DenseMatrix_t = std::vector<std::vector<float>>;
    }
}
    

