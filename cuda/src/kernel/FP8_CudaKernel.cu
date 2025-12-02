#include "bfp/cu/kernel/FP8_CudaKernel.h"
#include "bfp/utils.h"
#include "bfp/cu/scalar/Float8_E4M3_Utils.cuh"
#include <cassert>
#include <cuda_fp8.h>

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

        std::size_t lane = threadIdx.x % WARP_SIZE;
        std::size_t wid = threadIdx.x / WARP_SIZE;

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
    __inline__ __device__ void rowReduceKernel(const float* __restrict__ matrix, float* __restrict__ result, std::size_t rows, std::size_t cols) {
        // blockIdx.x determines which row this block is processing
        for(std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {

            if (row >= rows) return;

            float sum = 0.0f;

            // 1. Grid-Stride Loop
            // Iterate over the columns. If the row is wider than BLOCK_SIZE,
            // threads loop to accumulate the sum.
            // Access pattern: matrix[row * cols + i]
            // Since 'i' is based on threadIdx.x, reads are strictly coalesced.
            for (std::size_t i = threadIdx.x; i < cols; i += blockDim.x) {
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




    __global__ void scaleKernel(int blockSize,
                                std::size_t tensorBlockCount,
                                std::size_t n,
                                float* __restrict__ x_scales,
                                float* __restrict__ x_biases,
                                const float* __restrict__ alpha)
    {
    
        const std::size_t numBlocks = n / blockSize;

        const std::size_t threadId = threadIdx.x + blockIdx.x * blockDim.x;
        const std::size_t totalThreads = gridDim.x * blockDim.x;

        // Grid-stride loop so the warp can process multiple tensor blocks.
        for (std::size_t i = threadId;
             i < n;
             i += totalThreads)
        {
            if (i < numBlocks)
            {
                x_scales[i] *= (*alpha);
                x_biases[i] *= (*alpha);
            }
        }
        __syncthreads(); // needed?
    }


    __global__ void axpyKernel(int blockSize,
                               std::size_t tensorBlockCount,
                               std::size_t n,
                               const Float8_E4M3* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               Float8_E4M3* __restrict__ y_elements,
                               float* __restrict__ y_scales,
                               float* __restrict__ y_biases,
                               const float* __restrict__ alpha)
    {
        const std::size_t warpsPerCudaBlock = blockDim.x / 32;         // warps per CUDA thread block
        const std::size_t warpId = threadIdx.x / 32;                   // warp slot inside this block
        const std::size_t lane = threadIdx.x & 31;                     // lane within the warp == thread index in warp
        const std::size_t warpStride = gridDim.x * warpsPerCudaBlock;  // next tensor block handled by this warp        = total number of warps

        // Grid-stride loop so the warp can process multiple tensor blocks.
        for (std::size_t tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;         //tensorBlock = the "index" of my warp (nth warp processes nth tensor block)
            tensorBlock < tensorBlockCount;
            tensorBlock += warpStride) 
            {

                if(tensorBlock < tensorBlockCount) 
                {
                    const std::size_t blockStart = tensorBlock * blockSize;     //vector element index where my tensor block starts
                    // Per-block metadata; shared by all lanes in this warp.
                    const float scale_x = x_scales[tensorBlock];
                    const float bias_x = x_biases[tensorBlock];
                    const float scale_y = y_scales[tensorBlock];
                    const float bias_y = y_biases[tensorBlock];

                    y_biases[tensorBlock] = bias_y + (*alpha) * bias_x;

                    for (std::size_t local = lane; local < blockSize; local += 32)
                    {
                        //requantization needed
                        //y_elements[blockStart + local] = alpha * scale_x * x_elements[blockStart + local] + scale_y * y_elements[blockStart + local];
                    }
                }

        __syncthreads(); // needed?
        }
    }

    __global__ void copyKernel(int blockSize,
                               std::size_t tensorBlockCount,
                               std::size_t n,
                               const Float8_E4M3* __restrict__ x_elements,
                               const float* __restrict__ x_scales,
                               const float* __restrict__ x_biases,
                               Float8_E4M3* __restrict__ y_elements,
                               float* __restrict__ y_scales,
                               float* __restrict__ y_biases)
    {
        const std::size_t warpsPerCudaBlock = blockDim.x / 32;         // warps per CUDA thread block
        const std::size_t warpId = threadIdx.x / 32;                   // warp slot inside this block
        const std::size_t lane = threadIdx.x & 31;                     // lane within the warp
        const std::size_t warpStride = gridDim.x * warpsPerCudaBlock;  // next tensor block handled by this warp        = total number of warps

        // Grid-stride loop so the warp can process multiple tensor blocks.
        for (std::size_t tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;         //tensorBlock = the "index" of my warp
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            if (tensorBlock < tensorBlockCount)
            {
                const std::size_t blockStart = tensorBlock * blockSize;

                y_scales[tensorBlock] = x_scales[tensorBlock];
                y_biases[tensorBlock] = x_biases[tensorBlock];

                for (std::size_t local = lane; local < blockSize; local += 32)
                {
                    const std::size_t idx = blockStart + local;
                    if (idx < n)
                    {
                        y_elements[idx] = x_elements[idx];
                    }
                }
            }
        }
        __syncthreads(); // needed?
    }


    __global__ void swapKernel(int blockSize,
                               std::size_t tensorBlockCount,
                               std::size_t n,
                               Float8_E4M3* __restrict__ x_elements,
                               float* __restrict__ x_scales,
                               float* __restrict__ x_biases,
                               Float8_E4M3* __restrict__ y_elements,
                               float* __restrict__ y_scales,
                               float* __restrict__ y_biases)
    {
        const std::size_t warpsPerCudaBlock = blockDim.x / 32;         // warps per CUDA thread block
        const std::size_t warpId = threadIdx.x / 32;                   // warp slot inside this block
        const std::size_t lane = threadIdx.x & 31;                     // lane within the warp
        const std::size_t warpStride = gridDim.x * warpsPerCudaBlock;  // next tensor block handled by this warp        = total number of warps

        // Grid-stride loop so the warp can process multiple tensor blocks.
        for (std::size_t tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;         //tensorBlock = the "index" of my warp
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            if (tensorBlock < tensorBlockCount)
            {
                const std::size_t blockStart = tensorBlock * blockSize;

                const float y_scale = y_scales[tensorBlock];
                const float y_bias = y_biases[tensorBlock];

                y_scales[tensorBlock] = x_scales[tensorBlock];
                y_biases[tensorBlock] = x_biases[tensorBlock];

                x_scales[tensorBlock] = y_scale;
                x_biases[tensorBlock] = y_bias;

                for (std::size_t local = lane; local < blockSize; local += 32)
                {
                    const std::size_t idx = blockStart + local;
                    if (idx < n)
                    {
                        Float8_E4M3 y_el = y_elements[idx];
                        y_elements[idx] = x_elements[idx];
                        x_elements[idx] = y_el;
                    }
                }
            }
        }
        __syncthreads(); // needed?
    }

    /**
     * @brief Fused FP8 decode + GEMV.
     * Requantizes the result into FP8_E4M3 format.
     * (Not yet implemented)
    */
    __global__ void gemvKernel(const int blockSize,
                              const std::size_t tensorBlockCount,
                              const std::size_t n, const std::size_t m,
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

        const std::size_t warpsPerCudaBlock = blockDim.x / 32;         // warps per CUDA thread block
        const std::size_t warpId = threadIdx.x / 32;                   // warp slot inside this block
        const std::size_t lane = threadIdx.x & 31;                     // lane within the warp
        const std::size_t numWarps = gridDim.x * warpsPerCudaBlock;    // next tensor block handled by this warp //potentially unnescessary

        assert(blockSize % 32 == 0 &&
                "Cuda gemv kernel requires BlockSize to be a multiple of 32.");

        const unsigned blocks_in_x = n / blockSize; // How many blocks are stored above each other in dimension n (for x)
        const unsigned blocks_per_col_A = m / blockSize; // How many blocks are stored above each other in each col of A;
        const std::size_t x_steps = m / numWarps;                      // How many "metablocks" is the x vector divided into
        const std::size_t x_blocks_per_step = blocks_in_x / x_steps;
        const std::size_t x_elements_per_step = x_blocks_per_step * blockSize;


        // TODO: also optimize for when BlockSize is small, especially false sharing between y_elements

        float scalex = 0.0f;
        float biasx = 0.0f;
    
        //Loop O.   (N)
        for (std::size_t A_block = 0; A_block < blocks_per_col_A; ++A_block)   //don't just do one block, do at least one cacheline
        {
            // output block range (rows)
            const std::size_t row_start = A_block * blockSize;

            //Loop (N)
            for (std::size_t x_step = 0; x_step < x_steps; ++x_step)
            {
                const std::size_t x_step_start = x_step * x_elements_per_step;

                const std::size_t col = x_step_start + blockIdx.x * blockDim.x + threadIdx.x;      //Parallelization line
                if (col >= m) continue;
                const float elementx = static_cast<float>(x_elements[col]);

                const std::size_t A_block_index = col * blocks_per_col_A + A_block;
                const std::size_t A_block_base = A_block_index * blockSize;

                const float scaleA = A_scales[A_block_index];
                const float biasA = A_biases[A_block_index];

                scalex = static_cast<float>(x_scales[x_step * x_blocks_per_step]);
                biasx = static_cast<float>(x_biases[x_step * x_blocks_per_step]);

                for (std::size_t r = 0; r < blockSize; ++r)
                {
                    const std::size_t A_idx = A_block_base + r; // column-major within block
                    if (A_idx >= n*m) continue;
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
                              std::size_t tensorBlockCount,
                              std::size_t n,
                              const Float8_E4M3* __restrict__ x_elements,
                              const float* __restrict__ x_scales,
                              const float* __restrict__ x_biases,
                              const Float8_E4M3* __restrict__ y_elements,
                              const float* __restrict__ y_scales,
                              const float* __restrict__ y_biases,
                              float* __restrict__ result)
    {
        const std::size_t warpsPerCudaBlock = blockDim.x / 32;         // warps per CUDA thread block
        const std::size_t warpId = threadIdx.x / 32;                   // warp slot inside this block
        const std::size_t lane = threadIdx.x & 31;                     // lane within the warp
        const std::size_t warpStride = gridDim.x * warpsPerCudaBlock;  // next tensor block handled by this warp

        extern __shared__ float warpSums[]; // block-local buffer: one slot per warp

        // Grid-stride loop so the warp can process multiple tensor blocks.
        for (std::size_t tensorBlock = blockIdx.x * warpsPerCudaBlock + warpId;
             tensorBlock < tensorBlockCount;
             tensorBlock += warpStride)
        {
            float partial = 0.f;

            if (tensorBlock < tensorBlockCount)
            {
                const std::size_t blockStart = tensorBlock * blockSize;
                // Per-block metadata; shared by all lanes in this warp.
                const float scale_x = x_scales[tensorBlock];
                const float bias_x = x_biases[tensorBlock];
                const float scale_y = y_scales[tensorBlock];
                const float bias_y = y_biases[tensorBlock];

                for (std::size_t local = lane; local < blockSize; local += 32)
                {
                    const std::size_t idx = blockStart + local;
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
                const std::size_t blockBase = tensorBlock - warpId;
                std::size_t remaining = tensorBlockCount - blockBase;
                if (remaining < 0) remaining = 0;
                const std::size_t activeWarps =
                    remaining < warpsPerCudaBlock ? remaining : warpsPerCudaBlock;

                float ctaSum = 0.0f;
                for (std::size_t w = 0; w < activeWarps; ++w)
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

//-------------------------------------------------------------


void launchScaleKernel(int blockSize, int threadsPerBlock, std::size_t n,
                           float* x_scales,
                           float* x_biases,
                           const float* alpha,
                           cudaStream_t stream)
    {
        if (n == 0) return;

        const std::size_t tensorBlocks = (n + blockSize - 1) / blockSize;
        const std::size_t warpsPerCudaBlock = threadsPerBlock / 32;
        const std::size_t cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const std::size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        scaleKernel<<<cudaBlocks, threadsPerBlock, sharedBytes, stream>>>(
            blockSize,
            tensorBlocks,
            n,
            x_scales, x_biases, alpha);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

    void launchAxpyKernel(int blockSize, int threadsPerBlock, std::size_t n,
                              const Float8_E4M3* x_elements,
                              const float* x_scales,
                              const float* x_biases,
                              Float8_E4M3* y_elements,
                              float* y_scales,
                              float* y_biases,
                              const float* alpha,
                              cudaStream_t stream) 
    {
        if (n == 0) return;

        const std::size_t tensorBlocks = (n + blockSize - 1) / blockSize;
        const std::size_t warpsPerCudaBlock = threadsPerBlock / 32;
        const std::size_t cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const std::size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        axpyKernel<<<cudaBlocks, threadsPerBlock, sharedBytes, stream>>>(
            blockSize,
            tensorBlocks,
            n,
            x_elements, x_scales, x_biases,
            y_elements, y_scales, y_biases,
            alpha);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

    void launchCopyKernel(int blockSize, int threadsPerBlock, std::size_t n,
                           const Float8_E4M3* x_elements,
                           const float* x_scales,
                           const float* x_biases,
                           Float8_E4M3* y_elements,
                           float* y_scales,
                           float* y_biases,
                           cudaStream_t stream)
    {
        if (n == 0) return;

        const std::size_t tensorBlocks = (n + blockSize - 1) / blockSize;
        const std::size_t warpsPerCudaBlock = threadsPerBlock / 32;
        const std::size_t cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const std::size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        copyKernel<<<cudaBlocks, threadsPerBlock, sharedBytes, stream>>>(
            blockSize,
            tensorBlocks,
            n,
            x_elements, x_scales, x_biases,
            y_elements, y_scales, y_biases);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

    void launchSwapKernel(int blockSize, int threadsPerBlock, std::size_t n,
                        Float8_E4M3* x_elements,
                        float* x_scales,
                        float* x_biases,
                        Float8_E4M3* y_elements,
                        float* y_scales,
                        float* y_biases,
                        cudaStream_t stream) 
    {
        if(n == 0) return;

        const std::size_t tensorBlocks = (n + blockSize - 1) / blockSize;
        const std::size_t warpsPerCudaBlock = threadsPerBlock / 32;
        const std::size_t cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const std::size_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        swapKernel<<<cudaBlocks, threadsPerBlock, sharedBytes, stream>>>(
            blockSize,
            tensorBlocks,
            n,
            x_elements, x_scales, x_biases,
            y_elements, y_scales, y_biases);
        BFP_CUDA_CHECK(cudaGetLastError());
    }

    void launchGemvKernel(int blockSize, int threadsPerBlock, std::size_t n, std::size_t m,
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

        const std::size_t tensorBlocks = (n + blockSize - 1) / blockSize;
        const std::size_t warpsPerCudaBlock = threadsPerBlock / 32;
        const std::size_t cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
        const std::size_t_t sharedBytes = warpsPerCudaBlock * sizeof(float);

        float* d_result = nullptr;
        BFP_CUDA_CHECK(cudaMalloc(&d_result,n * sizeof(float)));
        BFP_CUDA_CHECK(cudaMemsetAsync(d_result, 0, n * sizeof(float), stream));

        float* sumA = nullptr;
        float* dotAx = nullptr;
        float* reductionMatrix = nullptr;
        BFP_CUDA_CHECK(cudaMalloc(&reductionMatrix, n * m * sizeof(float)));    //Is this checking funcitonality correct?
        BFP_CUDA_CHECK(cudaMalloc(&sumA, blockSize * sizeof(float)));
        BFP_CUDA_CHECK(cudaMalloc(&dotAx, blockSize * sizeof(float)));

            BFP_CUDA_CHECK(cudaStreamSynchronize(stream));
        gemvKernel<<<cudaBlocks, threadsPerBlock, sharedBytes, stream>>>(
            blockSize,
            tensorBlocks,
            n, m,
            x_elements, x_scales, x_biases,
            A_elements, A_scales, A_biases,
            y_elements, y_scales, y_biases,
            d_result, sumA, dotAx, reductionMatrix);
        BFP_CUDA_CHECK(cudaGetLastError());
            BFP_CUDA_CHECK(cudaStreamSynchronize(stream));
        BFP_CUDA_CHECK(cudaMemcpyAsync(result, d_result, n * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        BFP_CUDA_CHECK(cudaFreeAsync(d_result, stream));
        BFP_CUDA_CHECK(cudaFreeAsync(sumA, stream));
        BFP_CUDA_CHECK(cudaFreeAsync(dotAx, stream));
        BFP_CUDA_CHECK(cudaFreeAsync(reductionMatrix, stream));
    }

    void launchDotKernel(int blockSize, int threadsPerBlock, std::size_t n,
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

        const std::size_t tensorBlocks = (n + blockSize - 1) / blockSize;
        const std::size_t warpsPerCudaBlock = threadsPerBlock / 32;
        const std::size_t cudaBlocks = (tensorBlocks + warpsPerCudaBlock - 1) / warpsPerCudaBlock;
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
