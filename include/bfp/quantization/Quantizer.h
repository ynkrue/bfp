#pragma once

#include <bfp/storage/BlockView.h>
#include <bfp/quantization/QuantPolicy.h>

#include <span>

namespace bfp::quantization
{
    template<typename ElementT>
    void encode(std::span<const float>, storage::BlockView<ElementT>)
    {
        // TODO: implement block encoding once quantisation math is available.
    }

    template<typename ElementT>
    void decode(storage::ConstBlockView<ElementT>, std::span<float>)
    {
        // TODO: implement block decoding once quantisation math is available.
    }

    template<typename ElementT>
    void requantize(storage::BlockView<ElementT>, const QuantPolicy&)
    {
        // TODO: implement block requantisation once quantisation math is available.
    }
}

