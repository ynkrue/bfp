#include "bfp/cu/kernel/FP8_CudaKernel.h"
#include "bfp/utils.h"
#include "bfp/cu/scalar/Float8_E4M3_Utils.cuh"
#include <cassert>

#define DEVICE_CACHELINE_SIZE 128
#define WARP_SIZE 32
#define BLOCK_DIM_X 256

namespace bfp::cu::kernel::detail
{
    /**
     * @brief Sums the values held by all lanes of the current warp.
     *
     * Uses shuffle intrinsics so the reduction stays entirely in registers
     * (no shared-memory traffic and no extra synchronisation beyond the warp).
     */
    __inline__ __device__ float warpReduceSum(float val)
    {
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        return val;
    }


    //AI reduction code, potentially optimize

    __inline__ __device__ float blockReduceSum(float val) {
        // Shared memory to hold the result of each warp's reduction
        // Size = BLOCK_SIZE / WARP_SIZE = 256 / 32 = 8 elements usually
        static __shared__ float shared[BLOCK_DIM_X / WARP_SIZE];    //TODO this should be blockDim.x / WARP_SIZE

        int lane = threadIdx.x % WARP_SIZE;
        int wid = threadIdx.x / WARP_SIZE;

        // 1. Perform reduction within the warp
        val = warpReduceSum(val);

        // 2. The first thread of each warp writes the result to shared memory
        if (lane == 0) {
            shared[wid] = val;
        }

        __syncthreads(); // Wait for all warps to write to shared memory

        // 3. The first warp reads the partial sums and reduces them
        // We only need the first warp (threads 0-31) to do this work
        val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;

        if (wid == 0) {
            val = warpReduceSum(val);
        }

        return val;
    }

    /**
     * Row Reduce Kernel
     * Strategy: One Thread Block per Row.
     * * This ensures perfectly coalesced memory access for Row-Major matrices.
     * - matrix: Input flattened array [rows * cols]
     * - result: Output array [rows]
     */
    __inline__ __device__ void rowReduceKernel(const float* __restrict__ matrix, float* __restrict__ result, int rows, int cols) {
        // blockIdx.x determines which row this block is processing
        for(int row = blockIdx.x; row < rows; row += gridDim.x) {

            if (row >= rows) return;

            float sum = 0.0f;

            // 1. Grid-Stride Loop
            // Iterate over the columns. If the row is wider than BLOCK_SIZE,
            // threads loop to accumulate the sum.
            // Access pattern: matrix[row * cols + i]
            // Since 'i' is based on threadIdx.x, reads are strictly coalesced.
            for (int i = threadIdx.x; i < cols; i += blockDim.x) {
                sum += matrix[row * cols + i];
            }

            // 2. Reduce the partial sums within the block
            sum = blockReduceSum(sum);

            // 3. Write the final result for this row
            if (threadIdx.x == 0) {
                result[row] = sum;
            }
        }
    }
    ///

    /**
     * @brief Fused FP8 decode + GEMV.
     * Requantizes the result into FP8_E4M3 format.
     * (Not yet implemented)
    */
    __global__ void gemvKernel(const int blockSize,
                              const int tensorBlockCount,
                              const int n, const int m,
                              const Float8_E4M3* __restrict__ x_elements,
                              const float* __restrict__ x_scales,
                              const float* __restrict__ x_biases,
                              const Float8_E4M3* __restrict__ A_elements,
                              const float* __restrict__ A_scales,
                              const float* __restrict__ A_biases,
                              const Float8_E4M3* __restrict__ y_elements,
                              const float* __restrict__ y_scales,
                              const float* __restrict__ y_biases,
                              float* __restrict__ result,
                              float* __restrict__ sumA,
                              float* __restrict__ dotAx,
                              float* __restrict__ reductionMatrix)
    {

        const int warpsPerCudaBlock = blockDim.x / 32;         // warps per CUDA thread block
        const int warpId = threadIdx.x / 32;                   // warp slot inside this block
        const int lane = threadIdx.x & 31;                     // lane within the warp
        const int numWarps = gridDim.x * warpsPerCudaBlock;    // next tensor block handled by this warp //potentially unnescessary

        assert(blockSize % 32 == 0 &&
                "Cuda gemv kernel requires BlockSize to be a multiple of 32.");

        const unsigned blocks_in_x = n / blockSize; // How many blocks are stored above each other in dimension n (for x)
        const unsigned blocks_per_col_A = m / blockSize; // How many blocks are stored above each other in each col of A;
        const int x_steps = m / numWarps;                      // How many "metablocks" is the x vector divided into
        const int x_blocks_per_step = blocks_in_x / x_steps;
        const int x_elements_per_step = x_blocks_per_step * blockSize;


        // TODO: also optimize for when BlockSize is small, especially false sharing between y_elements

        float scalex = 0.0f;
        float biasx = 0.0f;
    
        //Loop O.   (N)
        for (unsigned A_block = 0; A_block < blocks_per_col_A; ++A_block)   //don't just do one block, do at least one cacheline
        {
            // output block range (rows)
            const unsigned row_start = A_block * blockSize;

            //Loop (N)
            for (unsigned x_step = 0; x_step < x_steps; ++x_step)
            {
                const unsigned x_step_start = x_step * x_elements_per_step;

                const unsigned col = x_step_start + blockIdx.x * blockDim.x + threadIdx.x;      //Parallelization line
                const float elementx = static_cast<float>(x_elements[col]);

                const unsigned A_block_index = col * blocks_per_col_A + A_block;
                const unsigned A_block_base = A_block_index * blockSize;

                const float scaleA = A_scales[A_block_index];
                const float biasA = A_biases[A_block_index];

                scalex = static_cast<float>(x_scales[x_step * x_blocks_per_step]);
                biasx = static_cast<float>(x_biases[x_step * x_blocks_per_step]);

                for (unsigned r = 0; r < blockSize; ++r)
                {
                    const unsigned A_idx = A_block_base + r; // column-major within block
                    const float elementA = static_cast<float>(A_elements[A_idx]);
                    const float valueA = elementA * scaleA + biasA;
                    // sumA[r] += valueA;                  //REDUCE
                    // dotAx[r] += valueA * elementx;
                    //ROW MAJOR HERE
                    reductionMatrix[(row_start + r) * m + col] = valueA * biasx + valueA * elementx * scalex; //Store for later reduction
                }
            }
            // TODO: We're not requantizing at this point
        }

        //Reduce
        rowReduceKernel(reductionMatrix, result, n, m);

        cudaFree(reductionMatrix);        //TODO shouldn't we have this here?
        __syncthreads(); // nescessary?
    }

    /**
     * @brief Fused FP8 decode + dot product.
     *
     * Parallel layout (bullet style):
     *   • CUDA thread block contains several warps; each warp processes exactly one tensor block at a time.
     *   • Tensor block = BlockSize FP8 elements that share one scale/bias pair.
     *   • Within a warp, lanes stride by 32 so all elements of the tensor block are decoded in parallel.
     *   • Warp performs a register-only reduction (shuffle) and writes one float into shared memory.
     *   • CTA thread 0 sums warp contributions once per loop iteration and issues a single atomicAdd.
     *   • Grid-stride loop (tensorBlock += warpStride) keeps every warp busy even if tensorBlockCount is small.
     */
    __global__ void dotKernel(int blockSize,
                              int tensorBlockCount,
                              int n,
                              const Float8_E4M3* __restrict__ x_elements,
                              const float* __restrict__ x_scales,
                              const float* __restrict__ x_biases,
                              const Float8_E4M3* __restrict__ y_elements,
                              const float* __restrict__ y_scales,
                              const float* __restrict__ y_biases,
                              float* __restrict__ result)
    {
        const int warpsPerCudaBlock = blockDim.x / 32;         // warps per CUDA thread block
        const int warpId = threadIdx.x / 32;                   // warp slot inside this block
        const int lane = threadIdx.x & 31;                     // lane within the warp
        const int warpStride = gridDim.x * warpsPerCudaBlock;  // next tensor block handled by this warp

        extern __shared__ float warpSums[]; // block-local buffer: one slot per warp

        // Grid-stride loop so the warp can process multiple tensor blocks.
        for (int tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            float partial = 0.f;

            if (tensorBlock < tensorBlockCount)
            {
                const int blockStart = tensorBlock * blockSize;
                // Per-block metadata; shared by all lanes in this warp.
                const float scale_x = x_scales[tensorBlock];
                const float bias_x = x_biases[tensorBlock];
                const float scale_y = y_scales[tensorBlock];
                const float bias_y = y_biases[tensorBlock];

                for (int local = lane; local < blockSize; local += 32)
                {
                    const int idx = blockStart + local;
                    if (idx < n)
                    {
                        const uint8_t raw_x = x_elements[idx].value;
                        const uint8_t raw_y = y_elements[idx].value;
                        const float decoded_x = bfp::cu::detail::fp8_to_fp32_device(raw_x);
                        const float decoded_y = bfp::cu::detail::fp8_to_fp32_device(raw_y);
                        const float val_x = fmaf(decoded_x, scale_x, bias_x);
                        const float val_y = fmaf(decoded_y, scale_y, bias_y);
                        partial = __fmaf_rn(val_x, val_y, partial);
                    }
                }
            }

            // Warp-level reduction (all lanes participate)
            partial = warpReduceSum(partial);

            if (lane == 0)
            {
                warpSums[warpId] = (tensorBlock < tensorBlockCount) ? partial : 0.0f;
            }
            __syncthreads();

            if (threadIdx.x == 0)
            {
                // blockBase = first tensor block handled by this CUDA block in this iteration.
                const int blockBase = tensorBlock - warpId;
                int remaining = tensorBlockCount - blockBase;
                if (remaining < 0) remaining = 0;
                const int activeWarps =
                    remaining < warpsPerCudaBlock ? remaining : warpsPerCudaBlock;

                float ctaSum = 0.0f;
                for (int w = 0; w < activeWarps; ++w)
                {
                    ctaSum += warpSums[w];
                }
                if (ctaSum != 0.0f)
                {
                    // One atomic add per CUDA block iteration keeps contention low.
                    atomicAdd(result, ctaSum);
                }
            }
            __syncthreads(); // shared buffer reused next loop iteration
        }
    }

    //TODO is this even correct?
    void launchGemvKernel(int blockSize, int threadsPerBlock, int n, int m,
                           const Float8_E4M3* x_elements,
                           const float* x_scales,
                           const float* x_biases,
                           const Float8_E4M3* A_elements,
                           const float* A_scales,
                           const float* A_biases,
                           const Float8_E4M3* y_elements,
                           const float* y_scales,
                           const float* y_biases,
                           float* result,
                           cudaStream_t stream)
    {
        if (n == 0 || m == 0) return;
        std::cout << "launch:1" << std::endl;

        const int tensorBlocks = (n + blockSize - 1) / blockSize;
        const int warpsPerCudaBlock = threadsPerBlock / 32;
        const int cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const size_t sharedBytes = warpsPerCudaBlock * sizeof(float);
        std::cout << "launch:2" << std::endl;

        float* d_result = nullptr;
        BFP_CUDA_CHECK(cudaMalloc(&d_result,n * sizeof(float)));
        BFP_CUDA_CHECK(cudaMemsetAsync(d_result, 0, n * sizeof(float), stream));
        std::cout << "launch:3" << std::endl;

        float* sumA = nullptr;
        float* dotAx = nullptr;
        float* reductionMatrix = nullptr;
        BFP_CUDA_CHECK(cudaMalloc(&reductionMatrix, n * m * sizeof(float)));    //Is this checking funcitonality correct?
        BFP_CUDA_CHECK(cudaMalloc(&sumA, blockSize * sizeof(float)));
        BFP_CUDA_CHECK(cudaMalloc(&dotAx, blockSize * sizeof(float)));
        std::cout << "launch:4" << std::endl;

            BFP_CUDA_CHECK(cudaStreamSynchronize(stream));
        gemvKernel<<<cudaBlocks, threadsPerBlock, sharedBytes, stream>>>(
            blockSize,
            tensorBlocks,
            n, m,
            x_elements, x_scales, x_biases,
            A_elements, A_scales, A_biases,
            y_elements, y_scales, y_biases,
            d_result, sumA, dotAx);
        std::cout << "launch:4" << std::endl;
        BFP_CUDA_CHECK(cudaGetLastError());
            BFP_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::cout << "launch:5" << std::endl;
        BFP_CUDA_CHECK(cudaMemcpyAsync(result, d_result, n * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        std::cout << "launch:6" << std::endl;
        BFP_CUDA_CHECK(cudaFreeAsync(d_result, stream));
        BFP_CUDA_CHECK(cudaFreeAsync(sumA, stream));
        BFP_CUDA_CHECK(cudaFreeAsync(dotAx, stream));
        BFP_CUDA_CHECK(cudaFreeAsync(reductionMatrix, stream));
        std::cout << "launch:7" << std::endl;
    }

    void launchDotKernel(int blockSize, int threadsPerBlock, int n,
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

        const int tensorBlocks = (n + blockSize - 1) / blockSize;
        const int warpsPerCudaBlock = threadsPerBlock / 32;
        const int cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        dotKernel<<<cudaBlocks, threadsPerBlock, sharedBytes, stream>>>(
            blockSize,
            tensorBlocks,
            n,
            x_elements, x_scales, x_biases,
            y_elements, y_scales, y_biases,
            result);
        BFP_CUDA_CHECK(cudaGetLastError());
    }
}
