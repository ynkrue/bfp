#pragma once

#include <cuda_runtime.h>
#include <cuda_fp8.h>

#include "bfp/scalar/Float8_E4M3.h"

namespace bfp::cu::kernel::detail
{
    using f8 = __nv_fp8_e4m3;

    // __device__ __forceinline__ float warpReduceSum(float val)
    // {
    //     constexpr unsigned int kFullMask = 0xffffffffu;
    //     for (int offset = warpSize / 2; offset > 0; offset >>= 1)
    //     {
    //         val += __shfl_down_sync(kFullMask, val, offset);
    //     }
    //     return val;
    // }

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
