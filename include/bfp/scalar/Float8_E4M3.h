#pragma once
#include "bfp/Types.h"
#include <bit>
#include <limits>
#include <cstdint>
#include <cmath>
#include <iostream>
#include <ostream>

#if defined(BFP_CUDA_ENABLED) && BFP_CUDA_ENABLED && defined(__CUDACC__)
#define BFP_HOST_DEVICE __host__ __device__
#else
#define BFP_HOST_DEVICE
#endif

namespace bfp
{
    struct alignas(1) Float8_E4M3
    {
    public:
        uint8_t value;

        BFP_HOST_DEVICE constexpr inline void fp32_to_fp8(float f) noexcept;
        BFP_HOST_DEVICE constexpr inline float fp8_to_fp32() const noexcept;

        // Constructor
        BFP_HOST_DEVICE Float8_E4M3() = default;
        BFP_HOST_DEVICE constexpr inline Float8_E4M3(float f) noexcept { fp32_to_fp8(f); };
        BFP_HOST_DEVICE constexpr inline Float8_E4M3(const Float8_E4M3& other) noexcept = default;

        // Assignment
        BFP_HOST_DEVICE constexpr inline Float8_E4M3& operator=(const Float8_E4M3& other) noexcept = default;
        BFP_HOST_DEVICE constexpr inline Float8_E4M3& operator=(float f) noexcept
        {
            fp32_to_fp8(f);
            return *this;
        };

        // Conversion to flaot
        BFP_HOST_DEVICE constexpr inline operator float() const noexcept { return fp8_to_fp32(); };

        // Helper Function
        BFP_HOST_DEVICE constexpr inline bool isnan() const { return ((value & 0x7F) == 0x7F); };
    };

    BFP_HOST_DEVICE constexpr inline void Float8_E4M3::fp32_to_fp8(float input) noexcept
    {

        uint32_t inputBit = std::bit_cast<uint32_t>(input);

        // Extract sign, then remove it from input bit for further evaluation
        constexpr uint32_t signMask = 1u << 31;
        constexpr uint32_t fp8Max = 1087 << 20;
        constexpr uint32_t fp8Small = 121 << 23;
        constexpr uint32_t denormMask = 141 << 23;
        constexpr uint32_t exponentBiasAdjust = static_cast<uint32_t>(7 - 127) << 23;

        const uint32_t sign = inputBit & signMask;
        inputBit ^= sign;

        // TODO: Maybe give compiler hits that normal numbers is the most likely branch

        if (inputBit >= fp8Max) [[unlikely]]
        {
            // NaN - all exponent and mantissa bits set to 1
            this->value = 0x7f;
        }
        else
        {
            if (inputBit < fp8Small) [[unlikely]]
            {
                // Denormalised, input number is smaller than the smallest fp8 normal number
                inputBit =
                    std::bit_cast<uint32_t>(std::abs(input) + std::bit_cast<float>(denormMask));
                this->value = static_cast<uint8_t>(inputBit - denormMask);
            }
            else [[likely]]
            {
                // Normal
                // Reencode exponent range so that the last 4 bits of
                // exponent hold the important information
                inputBit += exponentBiasAdjust;

                // Round to even, with 3 bit mantissa precission
                const uint8_t mantOdd = (inputBit >> 20) & 1;
                inputBit += 0x7FFFF + mantOdd;

                // trunctate number, shift it from bits 26-20 to bits 6-0
                this->value = static_cast<uint8_t>(inputBit >> 20);
            }
        }
        // shift sign by 24 to move from bit 31 to bit 7 and add it to result
        this->value |= static_cast<uint8_t>(sign >> 24);
    }

    BFP_HOST_DEVICE constexpr inline float Float8_E4M3::fp8_to_fp32(void) const noexcept
    {

        // interpret value as bits and shift
        const uint8_t valueBit = std::bit_cast<uint8_t>(this->value);
        constexpr uint32_t exponentBiasAdjust = (127 - 7) << 23;

        // extract the sign bit
        const uint8_t sign = valueBit & 0x80;

        const uint8_t exp = valueBit & 0x78;
        const uint8_t mant = valueBit & 0x07;

        float result;

        if (exp == 0) [[unlikely]]
        {
            // Denormalized, hardcode float values in a look up table
            switch (mant)
            {
            case 0:
                result = 0.0f;
                break;
            case 1:
                result = 1.0f / 512.0f;
                break;
            case 2:
                result = 2.0f / 512.0f;
                break;
            case 3:
                result = 3.0f / 512.0f;
                break;
            case 4:
                result = 4.0f / 512.0f;
                break;
            case 5:
                result = 5.0f / 512.0f;
                break;
            case 6:
                result = 6.0f / 512.0f;
                break;
            case 7:
                result = 7.0f / 512.0f;
                break;
            }
        }
        else [[likely]]
        {
            if (exp == 0x78 && mant == 0x07) [[unlikely]]
            {
                result = std::numeric_limits<float>::quiet_NaN();
            }
            else [[likely]]
            {
                uint32_t valueLongBit = static_cast<uint32_t>(valueBit & 0x7F);
                result = std::bit_cast<float>((valueLongBit << 20) + exponentBiasAdjust);
            }
        }

        if (sign)
        {
            result = -result;
        }

        return result;
    }

    // FP8 op FP8
    BFP_HOST_DEVICE constexpr inline float operator+(Float8_E4M3 lhs, Float8_E4M3 rhs) noexcept
    {
        return static_cast<float>(lhs) + static_cast<float>(rhs);
    }
    BFP_HOST_DEVICE constexpr inline float operator-(Float8_E4M3 lhs, Float8_E4M3 rhs) noexcept
    {
        return static_cast<float>(lhs) - static_cast<float>(rhs);
    }
    BFP_HOST_DEVICE constexpr inline float operator*(Float8_E4M3 lhs, Float8_E4M3 rhs) noexcept
    {
        return static_cast<float>(lhs) * static_cast<float>(rhs);
    }
    BFP_HOST_DEVICE constexpr inline float operator/(Float8_E4M3 lhs, Float8_E4M3 rhs) noexcept
    {
        return static_cast<float>(lhs) / static_cast<float>(rhs);
    }
    BFP_HOST_DEVICE constexpr inline Float8_E4M3& operator+=(Float8_E4M3& lhs, Float8_E4M3 rhs) noexcept
    {
        lhs = Float8_E4M3(lhs + rhs);
        return lhs;
    }
    BFP_HOST_DEVICE constexpr inline Float8_E4M3& operator-=(Float8_E4M3& lhs, Float8_E4M3 rhs) noexcept
    {
        lhs = Float8_E4M3(lhs - rhs);
        return lhs;
    }
    BFP_HOST_DEVICE constexpr inline Float8_E4M3& operator*=(Float8_E4M3& lhs, Float8_E4M3 rhs) noexcept
    {
        lhs = Float8_E4M3(lhs * rhs);
        return lhs;
    }
    BFP_HOST_DEVICE constexpr inline Float8_E4M3& operator/=(Float8_E4M3& lhs, Float8_E4M3 rhs) noexcept
    {
        lhs = Float8_E4M3(lhs / rhs);
        return lhs;
    }

    // FP8 op float
    BFP_HOST_DEVICE constexpr inline float operator+(Float8_E4M3 lhs, float rhs) noexcept
    {
        return static_cast<float>(lhs) + rhs;
    }
    BFP_HOST_DEVICE constexpr inline float operator-(Float8_E4M3 lhs, float rhs) noexcept
    {
        return static_cast<float>(lhs) - rhs;
    }
    BFP_HOST_DEVICE constexpr inline float operator*(Float8_E4M3 lhs, float rhs) noexcept
    {
        return static_cast<float>(lhs) * rhs;
    }
    BFP_HOST_DEVICE constexpr inline float operator/(Float8_E4M3 lhs, float rhs) noexcept
    {
        return static_cast<float>(lhs) / rhs;
    }
    BFP_HOST_DEVICE constexpr inline Float8_E4M3& operator+=(Float8_E4M3& lhs, float rhs) noexcept
    {
        lhs = static_cast<Float8_E4M3>(lhs + rhs);
        return lhs;
    }
    BFP_HOST_DEVICE constexpr inline Float8_E4M3& operator-=(Float8_E4M3& lhs, float rhs) noexcept
    {
        lhs = static_cast<Float8_E4M3>(lhs - rhs);
        return lhs;
    }
    BFP_HOST_DEVICE constexpr inline Float8_E4M3& operator*=(Float8_E4M3& lhs, float rhs) noexcept
    {
        lhs = static_cast<Float8_E4M3>(lhs * rhs);
        return lhs;
    }
    BFP_HOST_DEVICE constexpr inline Float8_E4M3& operator/=(Float8_E4M3& lhs, float rhs) noexcept
    {
        lhs = static_cast<Float8_E4M3>(lhs / rhs);
        return lhs;
    }

    // float op FP8
    BFP_HOST_DEVICE constexpr inline float operator+(float lhs, Float8_E4M3 rhs) noexcept
    {
        return lhs + static_cast<float>(rhs);
    }
    BFP_HOST_DEVICE constexpr inline float operator-(float lhs, Float8_E4M3 rhs) noexcept
    {
        return lhs - static_cast<float>(rhs);
    }
    BFP_HOST_DEVICE constexpr inline float operator*(float lhs, Float8_E4M3 rhs) noexcept
    {
        return lhs * static_cast<float>(rhs);
    }
    BFP_HOST_DEVICE constexpr inline float operator/(float lhs, Float8_E4M3 rhs) noexcept
    {
        return lhs / static_cast<float>(rhs);
    }
    BFP_HOST_DEVICE constexpr inline float& operator+=(float& lhs, Float8_E4M3 rhs) noexcept
    {
        lhs = lhs + rhs;
        return lhs;
    }
    BFP_HOST_DEVICE constexpr inline float& operator-=(float& lhs, Float8_E4M3 rhs) noexcept
    {
        lhs = lhs - rhs;
        return lhs;
    }
    BFP_HOST_DEVICE constexpr inline float& operator*=(float& lhs, Float8_E4M3 rhs) noexcept
    {
        lhs = lhs * rhs;
        return lhs;
    }
    BFP_HOST_DEVICE constexpr inline float& operator/=(float& lhs, Float8_E4M3 rhs) noexcept
    {
        lhs = lhs / rhs;
        return lhs;
    }

    // Iostream
    inline std::ostream& operator<<(std::ostream& out, const Float8_E4M3& value)
    {
        out << (float)value;
        return out;
    }

#if defined(BFP_CUDA_ENABLED) && BFP_CUDA_ENABLED && defined(__CUDA_ARCH__)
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
#endif

} // namespace bfp::scalar

#undef BFP_HOST_DEVICE
