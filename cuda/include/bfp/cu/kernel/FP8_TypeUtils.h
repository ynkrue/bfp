#pragma once

#include "bfp/scalar/Float8_E4M3.h"

#include <cuda_fp8.h>

namespace bfp::cu::kernel
{
    using device_fp8_t = __nv_fp8_e4m3;

    inline const device_fp8_t* toDevicePtr(const bfp::Float8_E4M3* ptr)
    {
        static_assert(sizeof(device_fp8_t) == sizeof(bfp::Float8_E4M3));
        return reinterpret_cast<const device_fp8_t*>(ptr);
    }

    inline device_fp8_t* toDevicePtr(bfp::Float8_E4M3* ptr)
    {
        static_assert(sizeof(device_fp8_t) == sizeof(bfp::Float8_E4M3));
        return reinterpret_cast<device_fp8_t*>(ptr);
    }
}
