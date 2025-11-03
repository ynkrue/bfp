#pragma once

#include <bfp/Types.h>

namespace bfp::quantization
{
    struct QuantParams
    {
        bfp::scalar::scale_t scale = 1.0F;
        bfp::scalar::bias_t bias = 0.0F;
    };
}

