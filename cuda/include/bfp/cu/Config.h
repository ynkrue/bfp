#pragma once

namespace bfp::cu
{
    inline constexpr int THREADS_PER_BLOCK = 256;
    inline constexpr int WARP_SIZE = 32;
    inline constexpr int ELEMENTS_PER_THREAD = 32;
}

