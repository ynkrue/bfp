#pragma once

#include <cuda_runtime.h>
#include <cuda_fp8.h>

#include "bfp/cu/Config.h"
#include "bfp/scalar/Float8_E4M3.h"

namespace bfp::cu::kernel::detail
{
    using f8 = __nv_fp8_e4m3;

    __device__ __forceinline__ float warpReduceSum(float val)
    {
#if defined(__CUDA_ARCH__)
        constexpr unsigned int fullMask = 0xffffffffu;

        for (int offset =  cu::WARP_SIZE / 2; offset > 0; offset >>= 1)
        {
            val += __shfl_down_sync(fullMask, val, offset);
        }
#endif
        return val;
    }

    __device__ __forceinline__ float warpReduceSum(float val, unsigned mask)
    {
#if defined(__CUDA_ARCH__)
        for (int offset = cu::WARP_SIZE / 2; offset > 0; offset >>= 1)
        {
            val += __shfl_down_sync(mask, val, offset);
        }
#endif
        return val;
    }

    __device__ __forceinline__ float warpReduceMax(float val, unsigned mask)
    {
#if defined(__CUDA_ARCH__)
        for (int offset = cu::WARP_SIZE / 2; offset > 0; offset >>= 1)
        {
            val = fmaxf(val, __shfl_down_sync(mask, val, offset));
        }
#endif
        return val;
    }

    struct WarpMinMax
    {
        float min;
        float max;
    };

    __device__ __forceinline__ WarpMinMax warpReduceMinMax(WarpMinMax local, unsigned mask)
    {
#if defined(__CUDA_ARCH__)
        for (int offset = cu::WARP_SIZE / 2; offset > 0; offset >>= 1)
        {
            local.min = fminf(local.min, __shfl_down_sync(mask, local.min, offset));
            local.max = fmaxf(local.max, __shfl_down_sync(mask, local.max, offset));
        }
#endif
        return local;
    }

    __device__ __forceinline__ void warpReduceShared(float* cta_sum, int tid)
    {
#if defined(__CUDA_ARCH__)
        float v = cta_sum[tid];
        v += cta_sum[tid + 32]; __syncwarp();
        cta_sum[tid] = v; __syncwarp();
        v += cta_sum[tid + 16]; __syncwarp();
        cta_sum[tid] = v; __syncwarp();
        v += cta_sum[tid + 8]; __syncwarp();
        cta_sum[tid] = v; __syncwarp();
        v += cta_sum[tid + 4]; __syncwarp();
        cta_sum[tid] = v; __syncwarp();
        v += cta_sum[tid + 2]; __syncwarp();
        cta_sum[tid] = v; __syncwarp();
        v += cta_sum[tid + 1]; __syncwarp();
        cta_sum[tid] = v;
#endif
    }

    __host__ __device__ inline const f8* toDevicePtr(const bfp::Float8_E4M3* ptr)
    {
        return reinterpret_cast<const f8*>(ptr);
    }

    __host__ __device__ inline f8* toDevicePtr(bfp::Float8_E4M3* ptr)
    {
        return reinterpret_cast<f8*>(ptr);
    }

    __host__ __device__ inline const __nv_fp8x4_e4m3* toPackedDevicePtr(const bfp::Float8_E4M3* ptr)
    {
        return reinterpret_cast<const __nv_fp8x4_e4m3*>(ptr);
    }

    __host__ __device__ inline __nv_fp8x4_e4m3* toPackedDevicePtr(bfp::Float8_E4M3* ptr)
    {
        return reinterpret_cast<__nv_fp8x4_e4m3*>(ptr);
    }

    __host__ __device__ inline const float4* toPackedDevicePtr(const float* ptr)
    {
        return reinterpret_cast<const float4*>(ptr);
    }

    __host__ __device__ inline float4* toPackedDevicePtr(float* ptr)
    {
        return reinterpret_cast<float4*>(ptr);
    }
}
