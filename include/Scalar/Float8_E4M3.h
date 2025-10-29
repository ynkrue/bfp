#pragma once
#include "../Types.h"
#include <bit>
#include <climits>
#include <cstdint>

struct alignas(1) Float8_E4M3
{
public:
    uint8_t value;

    constexpr inline void encode(float f) noexcept;
    constexpr inline float decode() const noexcept;

    // Constructor
    Float8_E4M3() = default;
    constexpr inline Float8_E4M3(float f) noexcept { encode(f); };
    constexpr inline Float8_E4M3(const Float8_E4M3& other) noexcept = default;

    // Assignment
    constexpr inline Float8_E4M3& operator=(const Float8_E4M3& other) noexcept = default;
    constexpr inline Float8_E4M3& operator=(float f) noexcept
    {
        encode(f);
        return *this;
    };

    // Conversion to flaot
    constexpr inline operator float() const noexcept { return decode(); };

    // Helper Function
    constexpr inline bool isnan() const { return ((value & 0x7F) == 0x7F); };
};

constexpr inline void Float8_E4M3::encode(float input) noexcept
{

    uint32_t inputBit = std::bit_cast<uint32_t>(input);

    // Extract sign, then remove it from input bit for further evaluation
    constexpr uint32_t signMask = 1 << 31;
    constexpr uint32_t fp8Max = 1087 << 20;
    constexpr uint32_t fp8Small = 121 << 23;
    constexpr uint32_t denormMask = 141 << 23;
    constexpr uint32_t exponentBiasAdjust = (7 - 127) << 23;

    const uint32_t sign = inputBit & signMask;
    inputBit ^= sign;

    // TODO: Maybe give compiler hits that normal numbers is the most likely branch

    if (inputBit >= fp8Max)
    {
        // NaN - all exponent and mantissa bits set to 1
        this->value = 0x7f;
    }
    else
    {
        if (inputBit < fp8Small)
        {
            // Denormalised, input number is smaller than the smallest fp8 normal number
            inputBit =
                std::bit_cast<uint32_t>(input + std::bit_cast<float>(denormMask));
            this->value = static_cast<uint8_t>(inputBit - denormMask);
        }
        else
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

        // shift sign by 24 to move from bit 31 to bit 7 and add it to result
        this->value |= static_cast<uint8_t>(sign >> 24);
    }
}

constexpr inline float Float8_E4M3::decode(void) const noexcept
{

    // interpret value as bits and shift them to the front
    const uint32_t valueBit = static_cast<uint32_t>(this->value) << 24;

    // extract the sign bit
    const uint32_t sign = valueBit & 0x80000000;

    // extract the remaining bits
    const uint32_t nosign = valueBit & 0x7FFFFFFF;

    // find out how large the shift for renormalisation is if denormalised.
    // if not denormalised shift will be 0
    uint32_t renormShift = nosign != 0 ? __builtin_clz(nosign) : sizeof(uint32_t) * CHAR_BIT;
    renormShift = renormShift > 4 ? renormShift - 4 : 0;

    // using int to overflow into bit 31 in case all mantissa and exponent bits are 0
    // then use that to create a mask
    const int32_t infNanMask = ((int32_t)(nosign + 0x01000000) >> 8) & 0x7F800000;

    // Create a Mask of 0xFFFFFFFF iff nonsign was zero and 0x00000000 else
    const int32_t zeroMask = (int32_t)(nosign - 1) >> 31;

    constexpr uint32_t exponentBiasAdjust = (127 - 7);

    // do the following:
    // - normalise number and move exponent and mantissa bits to the correct place
    // - correct exponent bias from fp8 to fp32
    // - appy infNanMask and zeroMask to handle special fp values

    uint32_t result = sign |
                      ((((nosign << renormShift >> 4) + ((exponentBiasAdjust - renormShift) << 23)) |
                        infNanMask) &
                       ~zeroMask);

    return std::bit_cast<float>(result);
}

// FP8 op FP8
constexpr inline float operator+(Float8_E4M3 lhs, Float8_E4M3 rhs) noexcept
{
    return static_cast<float>(lhs) + static_cast<float>(rhs);
}
constexpr inline float operator-(Float8_E4M3 lhs, Float8_E4M3 rhs) noexcept
{
    return static_cast<float>(lhs) - static_cast<float>(rhs);
}
constexpr inline Float8_E4M3 operator*(Float8_E4M3 lhs, Float8_E4M3 rhs) noexcept
{
    return static_cast<float>(lhs) * static_cast<float>(rhs);
}
constexpr inline Float8_E4M3 operator/(Float8_E4M3 lhs, Float8_E4M3 rhs) noexcept
{
    return static_cast<float>(lhs) / static_cast<float>(rhs);
}
constexpr inline Float8_E4M3& operator+=(Float8_E4M3& lhs, Float8_E4M3 rhs) noexcept
{
    lhs = Float8_E4M3(lhs + rhs);
    return lhs;
}
constexpr inline Float8_E4M3& operator-=(Float8_E4M3& lhs, Float8_E4M3 rhs) noexcept
{
    lhs = Float8_E4M3(lhs - rhs);
    return lhs;
}
constexpr inline Float8_E4M3& operator*=(Float8_E4M3& lhs, Float8_E4M3 rhs) noexcept
{
    lhs = Float8_E4M3(lhs * rhs);
    return lhs;
}
constexpr inline Float8_E4M3& operator/=(Float8_E4M3& lhs, Float8_E4M3 rhs) noexcept
{
    lhs = Float8_E4M3(lhs / rhs);
    return lhs;
}

// FP8 op float
constexpr inline float operator+(Float8_E4M3 lhs, float rhs) noexcept
{
    return static_cast<float>(lhs) + rhs;
}
constexpr inline float operator-(Float8_E4M3 lhs, float rhs) noexcept
{
    return static_cast<float>(lhs) - rhs;
}
constexpr inline float operator*(Float8_E4M3 lhs, float rhs) noexcept
{
    return static_cast<float>(lhs) * rhs;
}
constexpr inline float operator/(Float8_E4M3 lhs, float rhs) noexcept
{
    return static_cast<float>(lhs) / rhs;
}
constexpr inline Float8_E4M3& operator+=(Float8_E4M3& lhs, float rhs) noexcept
{
    lhs = static_cast<Float8_E4M3>(lhs + rhs);
    return lhs;
}
constexpr inline Float8_E4M3& operator-=(Float8_E4M3& lhs, float rhs) noexcept
{
    lhs = static_cast<Float8_E4M3>(lhs - rhs);
    return lhs;
}
constexpr inline Float8_E4M3& operator*=(Float8_E4M3& lhs, float rhs) noexcept
{
    lhs = static_cast<Float8_E4M3>(lhs * rhs);
    return lhs;
}
constexpr inline Float8_E4M3& operator/=(Float8_E4M3& lhs, float rhs) noexcept
{
    lhs = static_cast<Float8_E4M3>(lhs / rhs);
    return lhs;
}

// float op FP8
constexpr inline float operator+(float lhs, Float8_E4M3 rhs) noexcept
{
    return lhs + static_cast<float>(rhs);
}
constexpr inline float operator-(float lhs, Float8_E4M3 rhs) noexcept
{
    return lhs - static_cast<float>(rhs);
}
constexpr inline float operator*(float lhs, Float8_E4M3 rhs) noexcept
{
    return lhs * static_cast<float>(rhs);
}
constexpr inline float operator/(float lhs, Float8_E4M3 rhs) noexcept
{
    return lhs / static_cast<float>(rhs);
}
constexpr inline float& operator+=(float& lhs, Float8_E4M3 rhs) noexcept
{
    lhs = lhs + rhs;
    return lhs;
}
constexpr inline float& operator-=(float& lhs, Float8_E4M3 rhs) noexcept
{
    lhs = lhs - rhs;
    return lhs;
}
constexpr inline float& operator*=(float& lhs, Float8_E4M3 rhs) noexcept
{
    lhs = lhs * rhs;
    return lhs;
}
constexpr inline float& operator/=(float& lhs, Float8_E4M3 rhs) noexcept
{
    lhs = lhs / rhs;
    return lhs;
}

// Iostream
constexpr inline std::ostream& operator<<(std::ostream& out, const Float8_E4M3& value)
{
    out << (float)value;
    return out;
}
