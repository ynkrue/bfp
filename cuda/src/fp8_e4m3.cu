#include "bfp/cu/fp8_e4m3.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{
    constexpr int THREADS_PER_BLOCK = 256;

    inline int computeGridSize(std::size_t count)
    {
        if (count == 0)
            return 0;
        const std::size_t raw = (count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        constexpr int maxBlocks = 65535;
        return static_cast<int>(std::min<std::size_t>(raw, maxBlocks));
    }
}

namespace bfp::cu::detail
{
    __device__ __forceinline__ float decodeValue(std::uint8_t value)
    {
        constexpr std::uint32_t exponentBiasAdjust = (127 - 7) << 23;
        constexpr std::uint32_t qnanBits = 0x7fc0'0000;

        const std::uint8_t sign = value & 0x80;
        const std::uint8_t exp = value & 0x78;
        const std::uint8_t mant = value & 0x07;

        float result;

        if (exp == 0)
        {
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
            default:
                result = 7.0f / 512.0f;
                break;
            }
        }
        else
        {
            if (exp == 0x78 && mant == 0x07)
            {
                result = __uint_as_float(qnanBits);
            }
            else
            {
                const std::uint32_t base = static_cast<std::uint32_t>(value & 0x7F);
                result = __uint_as_float((base << 20) + exponentBiasAdjust);
            }
        }

        if (sign)
            result = -result;

        return result;
    }

    __device__ __forceinline__ std::uint8_t encodeValue(float input)
    {
        std::uint32_t bits = __float_as_uint(input);

        constexpr std::uint32_t signMask = 1u << 31;
        constexpr std::uint32_t fp8Max = 1087u << 20;
        constexpr std::uint32_t fp8Small = 121u << 23;
        constexpr std::uint32_t denormMask = 141u << 23;
        constexpr std::uint32_t exponentBiasAdjust = static_cast<std::uint32_t>(7 - 127) << 23;

        const std::uint32_t sign = bits & signMask;
        bits ^= sign;

        std::uint8_t result;

        if (bits >= fp8Max)
        {
            result = 0x7f;
        }
        else if (bits < fp8Small)
        {
            float adjusted = fabsf(__uint_as_float(bits)) + __uint_as_float(denormMask);
            std::uint32_t denormBits = __float_as_uint(adjusted);
            result = static_cast<std::uint8_t>(denormBits - denormMask);
        }
        else
        {
            bits += exponentBiasAdjust;
            const std::uint8_t mantOdd = (bits >> 20) & 1u;
            bits += 0x7ffffu + mantOdd;
            result = static_cast<std::uint8_t>(bits >> 20);
        }

        result |= static_cast<std::uint8_t>(sign >> 24);
        return result;
    }

    __global__ void decodeKernel(const std::uint8_t* __restrict__ src,
                                 float* __restrict__ dst,
                                 std::size_t count)
    {
        const std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        const std::size_t stride = blockDim.x * gridDim.x;

        for (std::size_t i = idx; i < count; i += stride)
        {
            dst[i] = decodeValue(src[i]);
        }
    }

    __global__ void encodeKernel(const float* __restrict__ src,
                                 std::uint8_t* __restrict__ dst,
                                 std::size_t count)
    {
        const std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        const std::size_t stride = blockDim.x * gridDim.x;

        for (std::size_t i = idx; i < count; i += stride)
        {
            dst[i] = encodeValue(src[i]);
        }
    }
}

namespace bfp::cu
{
    cudaError_t decodeFp8ToFp32Async(const std::uint8_t* d_src,
                                     float* d_dst,
                                     std::size_t count,
                                     cudaStream_t stream)
    {
        if (count == 0)
            return cudaSuccess;

        const int grid = computeGridSize(count);
        if (grid == 0)
            return cudaSuccess;

        detail::decodeKernel<<<grid, THREADS_PER_BLOCK, 0, stream>>>(d_src, d_dst, count);
        return cudaGetLastError();
    }

    cudaError_t encodeFp32ToFp8Async(const float* d_src,
                                     std::uint8_t* d_dst,
                                     std::size_t count,
                                     cudaStream_t stream)
    {
        if (count == 0)
            return cudaSuccess;

        const int grid = computeGridSize(count);
        if (grid == 0)
            return cudaSuccess;

        detail::encodeKernel<<<grid, THREADS_PER_BLOCK, 0, stream>>>(d_src, d_dst, count);
        return cudaGetLastError();
    }

    cudaError_t decodeFp8ToFp32(const std::uint8_t* d_src,
                                float* d_dst,
                                std::size_t count,
                                cudaStream_t stream)
    {
        cudaError_t err = decodeFp8ToFp32Async(d_src, d_dst, count, stream);
        if (err != cudaSuccess)
            return err;
        return cudaStreamSynchronize(stream);
    }

    cudaError_t encodeFp32ToFp8(const float* d_src,
                                std::uint8_t* d_dst,
                                std::size_t count,
                                cudaStream_t stream)
    {
        cudaError_t err = encodeFp32ToFp8Async(d_src, d_dst, count, stream);
        if (err != cudaSuccess)
            return err;
        return cudaStreamSynchronize(stream);
    }
}
