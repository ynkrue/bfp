#pragma once
#include "Types.h"
#include "Tensor/BlockVector.h"
#include "Tensor/BlockMatrix.h"
#include <cassert>
#include <type_traits>
// CUDA / cuBLAS headers
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cublas_v2.h>

namespace Backend
{
    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    class CudaBackendProto {

        cublasStatus_t status;
        cudaError_t cudaStatus;
        cublasLtHandle_t handle;
        cublasLtMatmulDesc_t computeDesc_dot;   //do we need different ones for dot, matvec, matmul?
        cublasLtMatmulAlgo_t algo_dot;
        void* workspace_dot = NULL;
        size_t workspaceSize_dot = 0;
        cublasLtMatrixLayout_t Adesc_dot;
        cublasLtMatrixLayout_t Bdesc_dot;
        cublasLtMatrixLayout_t Ddesc_dot;
        void* D_dot = NULL;

        void* d_one;   // Device pointer to 1.0f
        void* d_zero;  // Device pointer to 0.0f


        inline void setDescrDot() {
            status = cublasLtMatmulDescCreate(   
                &computeDesc_dot,           
                CUBLAS_COMPUTE_32F,            //CUBLAS_COMPUTE_32F is mandatory
                CUDA_R_32F                    //cuda_scale_t
            );

            cublasOperation_t transA = CUBLAS_OP_T;   // or CUBLAS_OP_N
            cublasOperation_t transB = CUBLAS_OP_N;   // or CUBLAS_OP_T
            cublasLtMatmulDescSetAttribute(computeDesc_dot,
                CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
            cublasLtMatmulDescSetAttribute(computeDesc_dot,
                CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

            cublasLtMatmulMatrixScale_t scaleMode =
                CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F;
            cublasLtMatmulDescSetAttribute(computeDesc_dot,
                CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
            cublasLtMatmulDescSetAttribute(computeDesc_dot,
                CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
            cublasLtMatmulDescSetAttribute(computeDesc_dot,
                CUBLASLT_MATMUL_DESC_D_SCALE_MODE, &scaleMode, sizeof(scaleMode));
                
            cublasLtPointerMode_t pointerMode = CUBLASLT_POINTER_MODE_DEVICE;
            cublasLtMatmulDescSetAttribute(computeDesc_dot,
                CUBLASLT_MATMUL_DESC_POINTER_MODE, &pointerMode, sizeof(pointerMode));

            check_cublas_status(status);        //or cuda status?
            //// dot product descriptor

        }

    inline void findAlgoAndWorkspace(void*& workspace, size_t& workspaceSize, size_t maxWorkspace,
                                        cublasLtMatmulDesc_t& computeDesc,
                                        cublasLtMatrixLayout_t& Adesc,
                                        cublasLtMatrixLayout_t& Bdesc,
                                        cublasLtMatrixLayout_t& Ddesc) {

            //determine algorithm
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulHeuristicResult_t heuristicResult;

            status = cublasLtMatmulPreferenceCreate(&pref);
            check_cublas_status(status);
            status = cublasLtMatmulPreferenceSetAttribute(
                pref,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, // The attribute to set
                &maxWorkspace,                            // Pointer to the value
                sizeof(maxWorkspace)                      // Size of the value
            );
            check_cublas_status(status);
            //maybe set architecture or anything

            int returnAlgoCount = 0;
            status = cublasLtMatmulAlgoGetHeuristic(
                handle,
                computeDesc,
                Adesc,
                Bdesc,
                NULL,
                Ddesc,
                pref,                 // Your preference object
                1,                    // We only want the 1 best algorithm
                &heuristicResult,     // The array to store results
                &returnAlgoCount      // How many algorithms were actually returned
            );
            if (returnAlgoCount == 0) { throw std::runtime_error("No suitable CUBLASLT algorithm found"); }
            check_cublas_status(status);

            status = cublasLtMatmulAlgoCapGetAttribute(
                &heuristicResult.algo,
                CUBLASLT_ALGO_CAP_WORKSPACE_SIZE,
                &workspaceSize,
                sizeof(workspaceSize),
                NULL
            );
            check_cublas_status(status);
            // Now we have the workspace size

            cudaStatus = cudaMalloc(&workspace, workspaceSize);
            algo_dot = heuristicResult.algo;
            check_cuda_status(cudaStatus);
        }

        void hostToDevice() {

            // Allocate and set d_one
            float h_one = 1.0f;
            cudaStatus = cudaMalloc(&d_one, sizeof(float));
            check_cuda_status(cudaStatus);
            cudaStatus = cudaMemcpy(d_one, &h_one, sizeof(float), cudaMemcpyHostToDevice);
            check_cuda_status(cudaStatus);

            // Allocate and set d_zero
            float h_zero = 0.0f;
            cudaStatus = cudaMalloc(&d_zero, sizeof(float));
            check_cuda_status(cudaStatus);
            cudaStatus = cudaMemcpy(d_zero, &h_zero, sizeof(float), cudaMemcpyHostToDevice);
            check_cuda_status(cudaStatus);
        }

        
        void ensure_device_buffers(QuantizedBlock& block) { /*...*/ }
        void launch_fp8_dot() { 

            assert(BlockSize == 128);
            assert(std::is_same<Scale_T, float>);
            assert(Rows % BlockSize == 0);
            assert(Cols == 1);

            //get handle
            status = cublasLtCreate(&handle);
            check_cublas_status(status);

            //dot product descriptor
            setDescrDot();

            //copy memory
            hostToDevice();

            //matrix layouts
            // create matrix layouts (pass addresses)
            status = cublasLtMatrixLayoutCreate(&Adesc_dot, CUDA_R_8F_E4M3, Rows, Cols, Rows);    //leading dimension !!!Assumes SoA layout => tightly packed data
            check_cublas_status(status);
            status = cublasLtMatrixLayoutCreate(&Bdesc_dot, CUDA_R_8F_E4M3, Rows, Cols, Rows);    //..
            check_cublas_status(status);
            status = cublasLtMatrixLayoutCreate(&Ddesc_dot, CUDA_R_32F, 1, 1, 1);
            check_cublas_status(status);

            size_t maxWorkspace_dot = Rows * Rows * sizeof(float); // a lot of workspace
                findAlgoAndWorkspace(workspace_dot, 
                                          workspaceSize_dot, 
                                          maxWorkspace_dot,   
                                          computeDesc_dot,
                                          Adesc_dot, Bdesc_dot, Ddesc_dot);

                cudaStatus = cudaMalloc(&D_dot, sizeof(float)); // allocate device output
                check_cuda_status(cudaStatus);

         }

    public:
        CudaBackendProto() {
            launch_fp8_dot();
        }
        ~CudaBackendProto() { 
            // Free memory
            cudaFree(workspace_dot);
            cudaFree(D_dot);
            cudaFree(d_one);
            cudaFree(d_zero);

            // Destroy descriptors
            cublasLtMatrixLayoutDestroy(Adesc_dot);
            cublasLtMatrixLayoutDestroy(Bdesc_dot);
            cublasLtMatrixLayoutDestroy(Ddesc_dot);
            cublasLtMatmulDescDestroy(computeDesc_dot);

            // Destroy handle
            cublasLtDestroy(handle);
        }

    // disallow copying / moving
    CudaBackendProto(const CudaBackendProto&) = delete;
    CudaBackendProto& operator=(const CudaBackendProto&) = delete;
    CudaBackendProto(CudaBackendProto&&) = delete;
    CudaBackendProto& operator=(CudaBackendProto&&) = delete;

        float dot(Tensor::BlockVector<Rows, BlockSize, Element_T, Scale_T, Bias_T>& a,
                  Tensor::BlockVector<Rows, BlockSize, Element_T, Scale_T, Bias_T>& b) {   

            //For efficiency, we do NOT check if the bias of these vectors is zero. We just assume it
            //We should not even send the biases to the GPU

            void* d_a_scale_ptr = a.scales(); // Get device pointer to A's scales
            void* d_b_scale_ptr = b.scales(); // Get device pointer to B's scales
            cublasLtMatmulDescSetAttribute(computeDesc_dot, 
                CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_a_scale_ptr, sizeof(d_a_scale_ptr));
            cublasLtMatmulDescSetAttribute(computeDesc_dot, 
                CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_b_scale_ptr, sizeof(d_b_scale_ptr));
            
            status = cublasLtMatmul(
                handle,
                computeDesc_dot,
                d_one,
                a.elements(),    //A        //WHERE DO THE SCALES GO???
                Adesc_dot,
                b.elements(),    //B
                Bdesc_dot,
                d_zero,
                NULL,    //C
                NULL,
                D_dot,    //D
                Ddesc_dot,
                algo_dot,
                workspace_dot,
                workspaceSize_dot,
                NULL);              //default stream (change for performance?   )
            check_cublas_status(status);
            cudaStreamSynchronize(NULL);

            float h_result; // Host variable to store result
            cudaStatus = cudaMemcpy(&h_result, D_dot, sizeof(float), cudaMemcpyDeviceToHost);
            check_cuda_status(cudaStatus);

            return h_result; // Return the value from the GPU

         };
        void matvec(Tensor::BlockMatrix& A, Tensor::BlockVector& b, Tensor::BlockVector& res) { /*...*/ };
        void matmul(Tensor::BlockMatrix& A, Tensor::BlockMatrix& B, Tensor::BlockMatrix& res) { /*...*/ };
    };
}