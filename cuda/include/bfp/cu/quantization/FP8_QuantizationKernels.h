#pragma once

#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace bfp::cu::quantization
{
    using f8 = __nv_fp8_e4m3;

  inline constexpr std::size_t MAX_BLOCKS = 65535; // TODO: what does this mean?

    template<int BlockSize>
    void launchDecodeKernel(std::size_t n,
                            const f8* elements,
                            const float* scales,
                            const float* biases,
                            float* out,
                            cudaStream_t stream);

    template<int BlockSize>
    void launchEncodeKernel(std::size_t n,
                            const float* in,
                            const float* scales,
                            const float* biases,
                            f8* elements,
                            cudaStream_t stream);

#define DECLARE_FP8_QUANT(BLOCK_SIZE)                                                                 \
    extern template void launchDecodeKernel<BLOCK_SIZE>(std::size_t, const f8*, const float*, const float*, float*, cudaStream_t); \
    extern template void launchEncodeKernel<BLOCK_SIZE>(std::size_t, const float*, const float*, const float*, f8*, cudaStream_t);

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
