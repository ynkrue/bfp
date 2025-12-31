#pragma once
#include "bfp/scalar/Float8_E4M3.h"
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace bfp::cu::quantization
{
    using f8 = __nv_fp8_e4m3;

    inline constexpr std::size_t MAX_BLOCKS = 2147483647; // TODO: what does this mean?

    template<int BlockSize>
    void launchDecodeKernel(std::size_t n,
                            const f8* elements,
                            const float* scales,
                            const float* biases,
                            float* out);

    template<int BlockSize>
    void launchEncodeKernel(std::size_t n,
                            const float* in,
                            float* scales,
                            float* biases,
                            f8* elements);

    // BFP float 8 version
    template<int BlockSize>
    void launchEncodeKernel(std::size_t n,
                            const float* in,
                            float* scales,
                            float* biases,
                            bfp::Float8_E4M3* elements);

    template<int BlockSize>
    void launchEncode2D(
        std::size_t rows,
        std::size_t cols,
        const float* input,
        float* outScales,
        float* outBiases,
        bfp::Float8_E4M3* outElements);

#define DECLARE_FP8_QUANT(BLOCK_SIZE)                                                                                  \
    extern template void launchDecodeKernel<BLOCK_SIZE>(std::size_t, const f8*, const float*, const float*, float*);   \
    extern template void launchEncodeKernel<BLOCK_SIZE>(std::size_t, const float*, float*, float*, f8*);               \
    extern template void launchEncodeKernel<BLOCK_SIZE>(std::size_t, const float*, float*, float*, bfp::Float8_E4M3*); \
    extern template void launchEncode2D<BLOCK_SIZE>(std::size_t, std::size_t, const float*, float*, float*, bfp::Float8_E4M3*);

    DECLARE_FP8_QUANT(2)
    DECLARE_FP8_QUANT(4)
    DECLARE_FP8_QUANT(8)
    DECLARE_FP8_QUANT(16)
    DECLARE_FP8_QUANT(32)
    DECLARE_FP8_QUANT(64)
    DECLARE_FP8_QUANT(128)
    DECLARE_FP8_QUANT(256)

#undef DECLARE_FP8_QUANT
}
