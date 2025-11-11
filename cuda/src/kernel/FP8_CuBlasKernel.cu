#include "bfp/cu/kernel/FP8_CuBlasKernel.h"
#include "bfp/utils.h"
#include "bfp/cu/scalar/Float8_E4M3_Utils.cuh"

namespace bfp::cu::kernel
{
    namespace detail
    {
        namespace
        {
            // Device kernel that de-quantizes Float8 blocks into float output.
            __global__ void decodeKernel(int blockSize,
                                         int n,
                                         const Float8_E4M3* elements,
                                         const float* scales,
                                         const float* biases,
                                         float* out)
            {
                const int stride = blockDim.x * gridDim.x;

                for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride)
                {
                    const int block = idx / blockSize;
                    const float decoded = bfp::cu::detail::fp8_e4m3_decode_raw(elements[idx].value);
                    out[idx] = decoded * scales[block] + biases[block];
                }
            }

            // Device kernel that quantizes float input back to Float8_E4M3 blocks.
            __global__ void encodeKernel(int blockSize,
                                         int n,
                                         const float* in,
                                         const float* scales,
                                         const float* biases,
                                         Float8_E4M3* elements)
            {
                const int stride = blockDim.x * gridDim.x;

                for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride)
                {
                    const int block = idx / blockSize;
                    const float val = (in[idx] - biases[block]) / scales[block];
                    elements[idx].value = bfp::cu::detail::fp8_e4m3_encode_raw(val);
                }
            }
        }

        // Host helper that configures and launches decodeKernel with basic range checks.
        void launchDecodeKernel(int blockSize,
                                int gridSize,
                                int blockSizeThreads,
                                int n,
                                const Float8_E4M3* elements,
                                const float* scales,
                                const float* biases,
                                float* out,
                                cudaStream_t stream)
        {
            if (n == 0 || gridSize == 0 || blockSizeThreads == 0) return;
            decodeKernel<<<gridSize, blockSizeThreads, 0, stream>>>(blockSize, n, elements, scales, biases, out);
            BFP_CUDA_CHECK(cudaGetLastError());
        }

        // Host helper that configures and launches encodeKernel.
        void launchEncodeKernel(int blockSize,
                                int gridSize,
                                int blockSizeThreads,
                                int n,
                                const float* in,
                                const float* scales,
                                const float* biases,
                                Float8_E4M3* elements,
                                cudaStream_t stream)
        {
            if (n == 0 || gridSize == 0 || blockSizeThreads == 0) return;
            encodeKernel<<<gridSize, blockSizeThreads, 0, stream>>>(blockSize, n, in, scales, biases, elements);
            BFP_CUDA_CHECK(cudaGetLastError());
        }
    }
}
