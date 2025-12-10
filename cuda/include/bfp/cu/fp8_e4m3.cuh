#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace bfp::cu
{
    /**
     * \brief Launches a kernel that decodes FP8 (E4M3) values that already live on the device
     *        into FP32 values.
     * \param d_src Pointer to device memory that holds the FP8 bytes.
     * \param d_dst Pointer to device memory that will receive the decoded floats.
     * \param count Number of FP8 values to decode.
     * \param stream CUDA stream to execute on (defaults to stream 0).
     */
    cudaError_t decodeFp8ToFp32Async(const std::uint8_t* d_src,
                                     float* d_dst,
                                     std::size_t count,
                                     cudaStream_t stream = nullptr);

    /**
     * \brief Launches a kernel that encodes FP32 values (already on device) into FP8 (E4M3).
     * \param d_src Pointer to device memory that holds the FP32 values.
     * \param d_dst Pointer to device memory that will receive the encoded FP8 bytes.
     * \param count Number of FP32 values to encode.
     * \param stream CUDA stream to execute on (defaults to stream 0).
     */
    cudaError_t encodeFp32ToFp8Async(const float* d_src,
                                     std::uint8_t* d_dst,
                                     std::size_t count,
                                     cudaStream_t stream = nullptr);

    /**
     * \brief Convenience wrapper that also synchronizes the provided stream.
     */
    cudaError_t decodeFp8ToFp32(const std::uint8_t* d_src,
                                float* d_dst,
                                std::size_t count,
                                cudaStream_t stream = nullptr);

    /**
     * \brief Convenience wrapper that also synchronizes the provided stream.
     */
    cudaError_t encodeFp32ToFp8(const float* d_src,
                                std::uint8_t* d_dst,
                                std::size_t count,
                                cudaStream_t stream = nullptr);
}
