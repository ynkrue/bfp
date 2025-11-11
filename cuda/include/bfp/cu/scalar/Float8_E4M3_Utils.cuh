#pragma once

#if defined(__CUDA_ARCH__)

namespace bfp::cu::detail
{
    __device__ __forceinline__ float fp8_e4m3_decode_raw(uint8_t raw) noexcept
    {
        const uint32_t sign = (raw & 0x80u) ? 0x80000000u : 0u;
        const uint32_t exp = (raw >> 3) & 0x0Fu;
        const uint32_t mant = raw & 0x07u;

        if (exp == 0)
        {
            if (mant == 0u)
            {
                return __uint_as_float(sign);
            }

            const float base = static_cast<float>(mant) * (1.0f / 512.0f);
            return (sign != 0u) ? -base : base;
        }

        if (exp == 0x0Fu && mant == 0x07u)
        {
            return __uint_as_float(0x7fc00000u);
        }

        const uint32_t fp32Exp = exp + (127 - 7);
        const uint32_t bits = sign | (fp32Exp << 23) | (mant << 20);
        return __uint_as_float(bits);
    }

    __device__ __forceinline__ uint8_t fp8_e4m3_encode_raw(float value) noexcept
    {
        constexpr uint32_t signMask = 0x80000000u;
        constexpr uint32_t fp8Max = 1087u << 20;
        constexpr uint32_t fp8Small = 121u << 23;
        constexpr uint32_t denormMask = 141u << 23;
        constexpr uint32_t exponentBiasAdjust = static_cast<uint32_t>(7 - 127) << 23;

        uint32_t bits = __float_as_uint(value);
        const uint32_t sign = bits & signMask;
        bits ^= sign;

        uint8_t encoded;

        if (bits >= fp8Max)
        {
            encoded = 0x7f;
        }
        else if (bits < fp8Small)
        {
            if (bits == 0)
            {
                encoded = 0;
            }
            else
            {
                const float denorm = fabsf(__uint_as_float(bits)) +
                                     __uint_as_float(denormMask);
                const uint32_t denormBits = __float_as_uint(denorm);
                encoded = static_cast<uint8_t>(denormBits - denormMask);
            }
        }
        else
        {
            bits += exponentBiasAdjust;
            const uint8_t mantOdd = (bits >> 20) & 1u;
            bits += 0x7FFFFu + mantOdd;
            encoded = static_cast<uint8_t>(bits >> 20);
        }

        encoded |= static_cast<uint8_t>(sign >> 24);
        return encoded;
    }
} // namespace bfp::cu::detail

#endif
