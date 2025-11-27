#pragma once

#include <cuda_runtime.h>
#include <cuda_fp8.h>

#include "bfp/scalar/Float8_E4M3.h"

namespace bfp::cu::kernel::detail
{
    using f8 = __nv_fp8_e4m3;

    // /**
    //  * @brief Sums the values held by all lanes of the current warp.
    //  *
    //  * Uses shuffle intrinsics so the reduction stays entirely in registers
    //  * (no shared-memory traffic and no extra synchronisation beyond the warp).
    //  */
    // __inline__ __device__ float warpReduceSum(float val)
    // {
    //     for (int offset = 16; offset > 0; offset >>= 1)
    //     {
    //         val += __shfl_down_sync(0xffffffff, val, offset);
    //     }
    //     return val;
    // }

//     __device__ inline float4 loadFp8x4(const f8* ptr, int base)
//     {
//         __nv_fp8x4_e4m3 packed{};
//         __nv_fp8x4_storage_t raw = 0;
// #pragma unroll
//         for (int i = 0; i < 4; ++i)
//         {
//             raw |= static_cast<__nv_fp8x4_storage_t>(
//                         reinterpret_cast<const unsigned char*>(ptr)[base + i])
//                     << (8 * i);
//         }
//         packed.__x = raw;
//         return static_cast<float4>(packed);
//     }

    inline const f8* toDevicePtr(const bfp::Float8_E4M3* ptr)
    {
        static_assert(sizeof(f8) == sizeof(bfp::Float8_E4M3));
        return reinterpret_cast<const f8*>(ptr);
    }

    inline f8* toDevicePtr(bfp::Float8_E4M3* ptr)
    {
        static_assert(sizeof(f8) == sizeof(bfp::Float8_E4M3));
        return reinterpret_cast<f8*>(ptr);
    }
}
