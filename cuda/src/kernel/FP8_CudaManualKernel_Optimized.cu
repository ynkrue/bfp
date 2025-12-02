#include "bfp/cu/kernel/FP8_CudaManualKernel_Optimized.h"
#include "bfp/cu/cuda_utils.cuh"
#include "bfp/utils.h"

namespace bfp::cu::kernel::opt
{
    using bfp::cu::THREADS_PER_BLOCK;
    using bfp::cu::WARP_SIZE;

    /**
     * @brief Manual naive block vector dot product.
     *
     * Reduction optimization

     * TODO: fix for 2 and 4 blocksizes
    */
    template<int BlockSize>
    __global__ void dotKernel0(std::size_t n,
                               const f8* __restrict__ x_elements,
                               const float4* __restrict__ x_scales_vec,
                               const float4* __restrict__ x_biases_vec,
                               const f8* __restrict__ y_elements,
                               const float4* __restrict__ y_scales_vec,
                               const float4* __restrict__ y_biases_vec,
                               float* __restrict__ result)
    {
        extern __shared__ float cta_sum[];

        const std::size_t tid = threadIdx.x;
        const std::size_t lane = tid & (WARP_SIZE - 1);     // lane for threads local to eac warp
        const std::size_t local_warp_id = tid / WARP_SIZE;  // warp id inside current cta
        const std::size_t warps_per_cta = blockDim.x / WARP_SIZE;
        const std::size_t global_warp_id = blockIdx.x * warps_per_cta + local_warp_id;
        
        const std::size_t tb_base_id = global_warp_id * 4;       // each warp handles 4 tensor blocks
        const std::size_t lanes_per_tb = WARP_SIZE / 4;          // 8 lanes per tensor block
        const std::size_t lane_in_tb   = lane % lanes_per_tb;
        const std::size_t tb_group     = lane / lanes_per_tb;    // which of the 4 blocks in the warp
        const std::size_t tb_id        = tb_base_id + tb_group;
        const std::size_t elem_base    = tb_id * BlockSize;

        // vectorized loads of metadata
        float4 x_scale4 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 x_bias4  = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 y_scale4 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 y_bias4  = make_float4(0.f, 0.f, 0.f, 0.f);
        if (lane == 0) {
            x_scale4 = x_scales_vec[global_warp_id];
            x_bias4 = x_biases_vec[global_warp_id];
            y_scale4 = y_scales_vec[global_warp_id];
            y_bias4 = y_biases_vec[global_warp_id];
        }
        
        // distribute across warp with shuffles
        unsigned int mask = __activemask();
        x_scale4.x = __shfl_sync(mask, x_scale4.x, 0);
        x_scale4.y = __shfl_sync(mask, x_scale4.y, 0);
        x_scale4.z = __shfl_sync(mask, x_scale4.z, 0);
        x_scale4.w = __shfl_sync(mask, x_scale4.w, 0);
        
        x_bias4.x = __shfl_sync(mask, x_bias4.x, 0);
        x_bias4.y = __shfl_sync(mask, x_bias4.y, 0);
        x_bias4.z = __shfl_sync(mask, x_bias4.z, 0);
        x_bias4.w = __shfl_sync(mask, x_bias4.w, 0);
        
        y_scale4.x = __shfl_sync(mask, y_scale4.x, 0);
        y_scale4.y = __shfl_sync(mask, y_scale4.y, 0);
        y_scale4.z = __shfl_sync(mask, y_scale4.z, 0);
        y_scale4.w = __shfl_sync(mask, y_scale4.w, 0);
        
        y_bias4.x = __shfl_sync(mask, y_bias4.x, 0);
        y_bias4.y = __shfl_sync(mask, y_bias4.y, 0);
        y_bias4.z = __shfl_sync(mask, y_bias4.z, 0);
        y_bias4.w = __shfl_sync(mask, y_bias4.w, 0);

        float xs = reinterpret_cast<float*>(&x_scale4)[tb_group];
        float xb = reinterpret_cast<float*>(&x_bias4)[tb_group];
        float ys = reinterpret_cast<float*>(&y_scale4)[tb_group];
        float yb = reinterpret_cast<float*>(&y_bias4)[tb_group];

        // strided loop over tensorblocks with 4 groups
        float val = 0.0f;
        for (std::size_t elem = lane_in_tb; elem < BlockSize; elem += lanes_per_tb) {
            std::size_t idx = elem_base + elem;
            if (idx >= n) break;    // tail gurad
            float x = static_cast<float>(x_elements[idx]);
            float y = static_cast<float>(y_elements[idx]);
            val += (xs * x + xb) * (ys * y + yb);
        }
        __syncthreads();

        val = detail::warpReduceSum(val);
        if ((tid & 31) == 0) cta_sum[local_warp_id] = val;
        __syncthreads();

        // reduce across warps
        float warp_val = (tid < warps_per_cta) ? cta_sum[tid] : 0.0f;
        warp_val = detail::warpReduceSum(warp_val);
        // if (tid == 0) result[blockIdx.x] = warp_val;
        if (tid == 0) atomicAdd(result, warp_val);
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
        if (n == 0) return;
        
        // define gpu layout
        const std::size_t num_ctas = (n + THREADS_PER_BLOCK * 4 - 1) / (THREADS_PER_BLOCK * 4); // number of cuda thread blocks
        const std::size_t shared_bytes = (THREADS_PER_BLOCK/WARP_SIZE) * sizeof(float);

        // per cuda thread block recuction
        // float* result;
        // BFP_CUDA_CHECK(cudaMalloc(&result, num_ctas * sizeof(float)));

        dotKernel0<BlockSize><<<num_ctas, THREADS_PER_BLOCK, shared_bytes, stream>>>(
            n,
            detail::toDevicePtr(x_elements),
            detail::toPackedDevicePtr(x_scales),
            detail::toPackedDevicePtr(x_biases),
            detail::toDevicePtr(y_elements),
            detail::toPackedDevicePtr(y_scales),
            detail::toPackedDevicePtr(y_biases),
            result);
        // reduce<<<>>>();
        BFP_CUDA_CHECK(cudaGetLastError());
    }

    // Instatiate some sizes to be used from gcc
    // template DOT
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
