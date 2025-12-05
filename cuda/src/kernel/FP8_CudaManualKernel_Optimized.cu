#include "bfp/cu/kernel/FP8_CudaManualKernel_Optimized.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/utils.h"

namespace bfp::cu::kernel::opt
{
    using bfp::cu::THREADS_PER_BLOCK;
    using bfp::cu::ELEMENTS_PER_THREAD;
    using bfp::cu::WARP_SIZE;
    using detail::f8;

    template<int BlockSize>
    __global__ void dotKernel0(std::size_t n,
                               const __nv_fp8x4_e4m3* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               const __nv_fp8x4_e4m3* __restrict__ y_elements,
                               const float* __restrict__ y_scales,
                               const float* __restrict__ y_biases,
                               float* __restrict__ result)
    {
        if (threadIdx.x == 0) atomicAdd(result, x_biases[0]);
    }

    template<int BlockSize>
    void launchDotKernelOpt(std::size_t n,
                            const Float8_E4M3* x_elements,
                            const float* x_scales,
                            const float* x_biases,
                            const Float8_E4M3* y_elements,
                            const float* y_scales,
                            const float* y_biases,
                            float* result,
                            cudaStream_t stream)
    {
        if (n == 0)
            return;

        const std::size_t num_ctas = (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK; // number of cuda thread blocks
        const std::size_t shared_bytes = THREADS_PER_BLOCK * sizeof(float);

        const __nv_fp8x4_e4m3* packed_x = detail::toPackedDevicePtr(x_elements);
        const __nv_fp8x4_e4m3* packed_y = detail::toPackedDevicePtr(y_elements);

        dotKernel0<BlockSize><<<num_ctas, THREADS_PER_BLOCK, shared_bytes, stream>>>(n,
            packed_x, x_scales, x_biases,
            packed_y, y_scales, y_biases,
            result);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

    template void launchDotKernelOpt<2>(std::size_t,
                                        const Float8_E4M3*,
                                        const float*,
                                        const float*,
                                        const Float8_E4M3*,
                                        const float*,
                                        const float*,
                                        float*,
                                        cudaStream_t);
    template void launchDotKernelOpt<4>(std::size_t,
                                        const Float8_E4M3*,
                                        const float*,
                                        const float*,
                                        const Float8_E4M3*,
                                        const float*,
                                        const float*,
                                        float*,
                                        cudaStream_t);
    template void launchDotKernelOpt<8>(std::size_t,
                                        const Float8_E4M3*,
                                        const float*,
                                        const float*,
                                        const Float8_E4M3*,
                                        const float*,
                                        const float*,
                                        float*,
                                        cudaStream_t);
    template void launchDotKernelOpt<16>(std::size_t,
                                         const Float8_E4M3*,
                                         const float*,
                                         const float*,
                                         const Float8_E4M3*,
                                         const float*,
                                         const float*,
                                         float*,
                                         cudaStream_t);
    template void launchDotKernelOpt<32>(std::size_t,
                                         const Float8_E4M3*,
                                         const float*,
                                         const float*,
                                         const Float8_E4M3*,
                                         const float*,
                                         const float*,
                                         float*,
                                         cudaStream_t);
    template void launchDotKernelOpt<64>(std::size_t,
                                         const Float8_E4M3*,
                                         const float*,
                                         const float*,
                                         const Float8_E4M3*,
                                         const float*,
                                         const float*,
                                         float*,
                                         cudaStream_t);
    template void launchDotKernelOpt<128>(std::size_t,
                                          const Float8_E4M3*,
                                          const float*,
                                          const float*,
                                          const Float8_E4M3*,
                                          const float*,
                                          const float*,
                                          float*,
                                          cudaStream_t);
    template void launchDotKernelOpt<256>(std::size_t,
                                          const Float8_E4M3*,
                                          const float*,
                                          const float*,
                                          const Float8_E4M3*,
                                          const float*,
                                          const float*,
                                          float*,
                                          cudaStream_t);
}
