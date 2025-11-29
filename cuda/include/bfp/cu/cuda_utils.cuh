#pragma once

#include <cuda_runtime.h>
#include <cuda_fp8.h>

#include "bfp/scalar/Float8_E4M3.h"

namespace bfp::cu::kernel::detail
{
    using f8 = __nv_fp8_e4m3;

    __device__ __forceinline__ float warpReduceSum(float val)
    {
#if defined(__CUDA_ARCH__)
        constexpr unsigned int fullMask = 0xffffffffu;
        constexpr unsigned int warpSize = 32;

        for (int offset =  warpSize / 2; offset > 0; offset >>= 1)
        {
            val += __shfl_down_sync(fullMask, val, offset);
        }
#endif
        return val;
    }

    __device__ __forceinline__ void warpReduceRegister(float* cta_sum, int tid) {
    #if defined(__CUDA_ARCH__)
        constexpr unsigned mask = 0xffffffffu;
        float val = cta_sum[tid];
        val += __shfl_down_sync(mask, val, 16);
        val += __shfl_down_sync(mask, val, 8);
        val += __shfl_down_sync(mask, val, 4);
        val += __shfl_down_sync(mask, val, 2);
        val += __shfl_down_sync(mask, val, 1);
        if ((threadIdx.x & 31) == 0) {
            cta_sum[tid] = val;
        }
    #endif
    }

    __device__ __forceinline__ void warpReduceShared(float* cta_sum, int tid)
    {
#if defined(__CUDA_ARCH__)
        int v = cta_sum[tid];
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
        static_assert(sizeof(f8) == sizeof(bfp::Float8_E4M3));
        return reinterpret_cast<const f8*>(ptr);
    }

    __host__ __device__ inline f8* toDevicePtr(bfp::Float8_E4M3* ptr)
    {
        static_assert(sizeof(f8) == sizeof(bfp::Float8_E4M3));
        return reinterpret_cast<f8*>(ptr);
    }
}
