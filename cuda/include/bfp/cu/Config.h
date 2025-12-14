#pragma once

namespace bfp::cu
{
    inline constexpr int THREADS_PER_BLOCK = 256;
    inline constexpr int WARP_SIZE = 32;

    /**
     * Elements processed per CUDA thread for each kernel flavor.
     * Values can diverge per kernel type while sharing the same definition point.
     */
    struct ElementsPerThreadConfig
    {
        static constexpr int balanced_dot = 32;
        static constexpr int vectorized_dot = 32;
        static constexpr int balanced_gemv = 32;
        static constexpr int vectorized_gemv = 32;
    };

    // Backward-compatible default; prefer the structured config above.
    inline constexpr int ELEMENTS_PER_THREAD = ElementsPerThreadConfig::balanced_dot;
}
