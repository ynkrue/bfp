/*
 * Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include <cuda_runtime_api.h>
#include <cuda_fp8.h>
#include <cublasLt.h>

#include "Backend/ExampleCudaBackend.h"

int main() {

    // cublasLt handle
    cublasLtHandle_t ltHandle;
    cublasLtCreate(&ltHandle);



    // dims for dot product length 256
    const cublasOperation_t transa = CUBLAS_OP_N;
    const cublasOperation_t transb = CUBLAS_OP_N;
    const int m = 1, n = 1, k = 256;

    float alpha_h = 1.0f, beta_h = 0.0f;
    const float *alpha = &alpha_h;
    const float *beta  = &beta_h;

    int lda = m;
    int ldb = k;
    int ldc = m;
    int ldd = m;

        // FP8 input buffers (must be filled with properly-quantized FP8 data before call)
        __nv_fp8_e4m3 *dA_fp8 = nullptr; // A: 1 x 256
        __nv_fp8_e4m3 *dB_fp8 = nullptr; // B: 256 x 1
        size_t bytesA = (size_t)k * sizeof(__nv_fp8_e4m3);
        size_t bytesB = (size_t)k * sizeof(__nv_fp8_e4m3);
        cudaMalloc(&dA_fp8, bytesA);
        cudaMalloc(&dB_fp8, bytesB);

        // outputs (bfloat16)
        __nv_bfloat16 *dC = nullptr, *dD = nullptr;
        cudaMalloc(&dC, sizeof(__nv_bfloat16)); // 1 element
        cudaMalloc(&dD, sizeof(__nv_bfloat16)); // 1 element

    // --- Per-block scaling setup ---
    // Block size implied by LtBlk128x128 => 128
    const int blk = 128;
    int numBlocksK = (k + blk - 1) / blk; // ceil(256/128) == 2

    // host-per-block scales (example: identity-scale 1.0 for each block)
    float *hA_scales = (float*)malloc(numBlocksK * sizeof(float));
    float *hB_scales = (float*)malloc(numBlocksK * sizeof(float));
    for (int i = 0; i < numBlocksK; ++i) { hA_scales[i] = 1.0f; hB_scales[i] = 1.0f; }

    // device-per-block scale arrays
    float *dA_scales = nullptr, *dB_scales = nullptr;
    cudaMalloc(&dA_scales, numBlocksK * sizeof(float));
    cudaMalloc(&dB_scales, numBlocksK * sizeof(float));
    cudaMemcpy(dA_scales, hA_scales, numBlocksK * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB_scales, hB_scales, numBlocksK * sizeof(float), cudaMemcpyHostToDevice);

    // Choose per-block enum (assumption: name is CUBLASLT_MATMUL_MATRIX_SCALE_PER_BLK)
    cublasLtMatmulMatrixScale_t AScaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_PER_BLK;
    cublasLtMatmulMatrixScale_t BScaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_PER_BLK;

    void *workspace = nullptr;
    size_t workspaceSize = 256*256*10000;
    cudaMalloc(&workspace, workspaceSize);


    // Call the helper (passes device pointers for per-block scale)
    LtBlk128x128Fp8Matmul(ltHandle,
                     transa,
                     transb,
                     m,
                     n,
                     k,
                     alpha,
                     dA_scales, // device pointer to per-block A scales (length numBlocksK)
                     dA_fp8,
                     lda,
                     dB_scales, // device pointer to per-block B scales (length numBlocksK)
                     dB_fp8,
                     ldb,
                     beta,
                     dC,
                     ldc,
                     dD,
                     ldd,
                     workspace,
                     workspaceSize,
                     AScaleMode,
                     BScaleMode);

    // Read back result (1 element) and convert bfloat16 -> float
    __nv_bfloat16 hD_bf16;
    cudaMemcpy(&hD_bf16, dD, sizeof(hD_bf16), cudaMemcpyDeviceToHost);
    float result_f = __bfloat162float(hD_bf16);
    printf("dot result (approx) = %g\n", result_f);

    // cleanup
    free(hA_scales);
    free(hB_scales);
    cudaFree(dA_fp8);
    cudaFree(dB_fp8);
    cudaFree(dA_scales);
    cudaFree(dB_scales);
    cudaFree(dC);
    cudaFree(dD);
    cublasLtDestroy(ltHandle);

    return 0;
}