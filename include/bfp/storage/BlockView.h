#pragma once

#include "bfp/Types.h"

#include <span>

namespace bfp::storage
{
    template<typename ValueT>
    struct BlockView
    {
        std::span<ValueT> values;
        bfp::scalar::scale_t* scale = nullptr;
        bfp::scalar::bias_t* bias = nullptr;
    };

    template<typename ValueT>
    struct ConstBlockView
    {
        std::span<const ValueT> values;
        const bfp::scalar::scale_t* scale = nullptr;
        const bfp::scalar::bias_t* bias = nullptr;
    };
}

