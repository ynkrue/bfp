#pragma once

#if BFP_CUDA_ENABLED

#include "bfp/Memory.h"
#include "bfp/kernel/KernelBase.h"
#include "bfp/scalar/Float8_E4M3.h"
#include "bfp/utils.h"

#include <algorithm>
#include <cassert>
#include <cuda_runtime.h>
#include <cublas_v2.h>

namespace bfp::cu::kernel
{
    namespace detail
    {
        template<int BlockSize>
        __global__ void decodeKernel(int n,
                                     const Float8_E4M3* elements,
                                     const float* scales,
                                     const float* biases,
                                     float* out);

        template<int BlockSize>
        __global__ void encodeKernel(int n,
                                     const float* in,
                                     const float* scales,
                                     const float* biases,
                                     Float8_E4M3* elements);

#if defined(__CUDA_ARCH__)
        template<int BlockSize>
        __global__ void decodeKernel(int n,
                                     const Float8_E4M3* elements,
                                     const float* scales,
                                     const float* biases,
                                     float* out)
        {
            const int stride = blockDim.x * gridDim.x;
            for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride)
            {
                const int block = idx / BlockSize;
                const float decoded = static_cast<float>(elements[idx]);
                out[idx] = decoded * scales[block] + biases[block];
            }
        }

        template<int BlockSize>
        __global__ void encodeKernel(int n,
                                     const float* in,
                                     const float* scales,
                                     const float* biases,
                                     Float8_E4M3* elements)
        {
            const int stride = blockDim.x * gridDim.x;
            for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride)
            {
                const int block = idx / BlockSize;
                const float normalized = (in[idx] - biases[block]) / scales[block];
                elements[idx].encode(normalized);
            }
        }
#endif
    } // namespace detail

    template<int BlockSize>
    class CuBlasKernelFloat8 : public KernelBaseBlock<BlockSize, Float8_E4M3, float, float>
    {
    public:
        CuBlasKernelFloat8() = default;
        ~CuBlasKernelFloat8() override
        {
            tmpX_.free();
            tmpY_.free();
        }

        void setContext(cublasHandle_t handle, cudaStream_t stream)
        {
            handle_ = handle;
            stream_ = stream;
        }

        void dot(int n,
                 const Float8_E4M3* x_elements,
                 const float* x_scales,
                 const float* x_biases,
                 int incx,
                 const Float8_E4M3* y_elements,
                 const float* y_scales,
                 const float* y_biases,
                 int incy,
                 float* result) override
        {
            assert(handle_ && "cuBLAS handle must be set before calling dot()");

            float* tmpX = acquireTmp(tmpX_, n);
            float* tmpY = acquireTmp(tmpY_, n);

            decode(n, x_elements, x_scales, x_biases, tmpX);
            decode(n, y_elements, y_scales, y_biases, tmpY);

            BFP_CUBLAS_CHECK(cublasSdot(handle_, n, tmpX, incx, tmpY, incy, result));
        }

        // TODO: implement other BLAS operations analogous to FP8_CBlasKernel

    private:
        static constexpr int THREADS_PER_BLOCK = 256;
        static constexpr int MAX_BLOCKS = 65535;

        static float* acquireTmp(bfp::Memory<float>& buffer, std::size_t count)
        {
            if (buffer.capacity() < count)
            {
                buffer.free();
                buffer = bfp::Memory<float>::alloc(count, MemoryType::DEVICE);
            }
            return buffer.ptr();
        }

        void decode(int n,
                    const Float8_E4M3* elements,
                    const float* scales,
                    const float* biases,
                    float* out) const
        {
            if (n <= 0)
                return;
            const int blocks = std::min((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, MAX_BLOCKS);
            dim3 grid(blocks);
            dim3 block(THREADS_PER_BLOCK);
            const Float8_E4M3* elems = elements;
            const float* scl = scales;
            const float* bs = biases;
            float* outPtr = out;
            void* args[] = {
                const_cast<void*>(reinterpret_cast<const void*>(&n)),
                const_cast<void*>(reinterpret_cast<const void*>(&elems)),
                const_cast<void*>(reinterpret_cast<const void*>(&scl)),
                const_cast<void*>(reinterpret_cast<const void*>(&bs)),
                const_cast<void*>(reinterpret_cast<const void*>(&outPtr))};
            BFP_CUDA_CHECK(cudaLaunchKernel(
                reinterpret_cast<const void*>(&detail::decodeKernel<BlockSize>),
                grid,
                block,
                args,
                0,
                stream_));
        }

        void encode(int n,
                    const float* in,
                    const float* scales,
                    const float* biases,
                    Float8_E4M3* elements) const
        {
            if (n <= 0)
                return;
            const int blocks = std::min((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, MAX_BLOCKS);
            dim3 grid(blocks);
            dim3 block(THREADS_PER_BLOCK);
            const float* inPtr = in;
            const float* scl = scales;
            const float* bs = biases;
            Float8_E4M3* elemPtr = elements;
            void* args[] = {
                const_cast<void*>(reinterpret_cast<const void*>(&n)),
                const_cast<void*>(reinterpret_cast<const void*>(&inPtr)),
                const_cast<void*>(reinterpret_cast<const void*>(&scl)),
                const_cast<void*>(reinterpret_cast<const void*>(&bs)),
                const_cast<void*>(reinterpret_cast<const void*>(&elemPtr))};
            BFP_CUDA_CHECK(cudaLaunchKernel(
                reinterpret_cast<const void*>(&detail::encodeKernel<BlockSize>),
                grid,
                block,
                args,
                0,
                stream_));
        }

        cublasHandle_t handle_{nullptr};
        cudaStream_t stream_{};
        bfp::Memory<float> tmpX_;
        bfp::Memory<float> tmpY_;
    };
} // namespace bfp::cu::kernel

#endif // BFP_CUDA_ENABLED
