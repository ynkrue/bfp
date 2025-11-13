#pragma once

#include <cuda_runtime.h>

namespace bfp::cu::detail
{
    __device__ __forceinline__ uint32_t bool_mask(bool pred) noexcept
    {
        return static_cast<uint32_t>(-static_cast<int>(pred));
    }

    __device__ __forceinline__ float fp8_to_fp32_device(uint8_t raw) noexcept
    {
        const uint32_t sign = (raw & 0x80u) ? 0x80000000u : 0u;
        const uint32_t exp = (raw >> 3) & 0x0Fu;
        const uint32_t mant = raw & 0x07u;

        const uint32_t expZeroMask = bool_mask(exp == 0u);
        const uint32_t mantZeroMask = bool_mask(mant == 0u);
        const uint32_t mantNonZeroMask = ~mantZeroMask;
        const uint32_t zeroMask = expZeroMask & mantZeroMask;
        const uint32_t denormMask = expZeroMask & mantNonZeroMask;
        const uint32_t nanMask = bool_mask(exp == 0x0Fu) & bool_mask(mant == 0x07u);
        const uint32_t normalMask = ~(zeroMask | denormMask | nanMask);

        const float denormVal = static_cast<float>(mant) * (1.0f / 512.0f);
        const uint32_t denormBits = __float_as_uint(denormVal) | sign;
        const uint32_t zeroBits = sign;
        const uint32_t nanBits = 0x7fc00000u;
        const uint32_t normalBits =
            sign | ((exp + (127 - 7)) << 23) | (mant << 20);

        const uint32_t bits =
            (zeroMask & zeroBits) |
            (denormMask & denormBits) |
            (normalMask & normalBits) |
            (nanMask & nanBits);

        return __uint_as_float(bits);
    }

    __device__ __forceinline__ uint8_t fp32_to_fp8_device(float value) noexcept
    {
        constexpr uint32_t signMask = 0x80000000u;
        constexpr uint32_t fp8Max = 1087u << 20;
        constexpr uint32_t fp8Small = 121u << 23;
        constexpr uint32_t denormMask = 141u << 23;
        constexpr uint32_t exponentBiasAdjust = static_cast<uint32_t>(7 - 127) << 23;

        uint32_t bits = __float_as_uint(value);
        const uint32_t sign = bits & signMask;
        bits ^= sign;

        const uint32_t zeroMask = bool_mask(bits == 0u);
        const uint32_t ltSmallMask = bool_mask(bits < fp8Small);
        const uint32_t ltMaxMask = bool_mask(bits < fp8Max);
        const uint32_t denormMaskSel = ltSmallMask & ~zeroMask;
        const uint32_t normalMask = ltMaxMask & ~ltSmallMask;
        const uint32_t saturateMask = ~(zeroMask | denormMaskSel | normalMask);

        const float absVal = __uint_as_float(bits);
        const float denormVal = absVal + __uint_as_float(denormMask);
        const uint32_t denormBits = (__float_as_uint(denormVal) - denormMask) & 0xFFu;

        uint32_t normalBits = bits + exponentBiasAdjust;
        const uint32_t mantOdd = (bits >> 20) & 1u;
        normalBits += 0x7FFFFu + mantOdd;
        const uint32_t normalVal = (normalBits >> 20) & 0x7Fu;

        const uint32_t magnitude =
            (zeroMask & 0u) |
            (denormMaskSel & denormBits) |
            (normalMask & normalVal) |
            (saturateMask & 0x7Fu);

        uint8_t encoded = static_cast<uint8_t>(magnitude);
        encoded |= static_cast<uint8_t>(sign >> 24);
        return encoded;
    }
} // namespace bfp::cu::detail
