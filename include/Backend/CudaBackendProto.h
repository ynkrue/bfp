#pragma once
#include "bfp/Types.h"
#include "bfp/tensor/BlockVector.h"
#include "bfp/tensor/BlockMatrix.h"
#include <type_traits>
// CUDA / cuBLAS headers
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cassert>
#include <iostream>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace Backend
{

    void check_cublas_status(cublasStatus_t status) {
        if (status != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("CUBLAS error");
        }
    }

    void check_cuda_status(cudaError_t status) {
        if (status != cudaSuccess) {
            throw std::runtime_error("CUDA error");
        }
    }

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    class CudaBackendProto {

        //Error statuses
        cublasStatus_t status;
        cudaError_t cudaStatus;

        // CUDA handles and descriptors
        cublasLtHandle_t handle;
        cublasLtMatmulDesc_t computeDesc_dot;   //We presumably need different ones for dot, matvec, matmul
        cublasLtMatmulAlgo_t algo_dot;

        //Workspace for dot product
        void* workspace_dot = NULL;
        size_t workspaceSize_dot = 0;

        //Matrix layouts for dot product
        cublasLtMatrixLayout_t Adesc_dot;
        cublasLtMatrixLayout_t Bdesc_dot;
        cublasLtMatrixLayout_t Cdesc_dot;
        cublasLtMatrixLayout_t Ddesc_dot;
        void* D_dot = NULL; //???

        //Constants on device memory
        void* d_one;   // Device pointer to 1.0f
        void* d_zero;  // Device pointer to 0.0f

        //????
        float* amax_d_ptr;
        float* a_scale_dummy;
        float* b_scale_dummy; 


        inline void setDescrDot() {
            //Get compute descriptor for dot product
            check_cublas_status(cublasLtMatmulDescCreate(   
                &computeDesc_dot,           
                CUBLAS_COMPUTE_32F,
                CUDA_R_32F        
            ));

            //Set A and B transposition (A^T* B)
            cublasOperation_t transA = CUBLAS_OP_T;
            cublasOperation_t transB = CUBLAS_OP_N;
            check_cublas_status(cublasLtMatmulDescSetAttribute(computeDesc_dot,
                CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
            check_cublas_status(cublasLtMatmulDescSetAttribute(computeDesc_dot,
                CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));

            //Set a and B scaling modes
            cublasLtMatmulMatrixScale_t scaleModeBlk =
                CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F;
            check_cublas_status(cublasLtMatmulDescSetAttribute(computeDesc_dot,
                CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleModeBlk, sizeof(scaleModeBlk)));
            check_cublas_status(cublasLtMatmulDescSetAttribute(computeDesc_dot,
                CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleModeBlk, sizeof(scaleModeBlk)));


            // set scaling factors. This seems to be required for getAlgo. Issue may be here.
            int scale_size = Rows * Cols / (BlockSize * BlockSize) * sizeof(float);
            check_cuda_status(cudaMalloc(&a_scale_dummy, scale_size)); //dummy pointer
            check_cuda_status(cudaMalloc(&b_scale_dummy, scale_size)); //dummy pointer
            check_cublas_status(cublasLtMatmulDescSetAttribute(computeDesc_dot,
                 CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_dummy, sizeof(a_scale_dummy)));
            check_cublas_status(cublasLtMatmulDescSetAttribute(computeDesc_dot,
                 CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_dummy, sizeof(b_scale_dummy)));
                
            // //????
            // cudaDataType_t scaleType = CUDA_R_32F;
            // check_cublas_status(cublasLtMatmulDescSetAttribute(computeDesc_dot, 
            //     CUBLASLT_MATMUL_DESC_SCALE_TYPE, &scaleType, sizeof(scaleType)));

            // //?????    
            // cublasLtMatmulDescSetAttribute(computeDesc_dot,
            //     CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &amax_d_ptr, sizeof(amax_d_ptr));

            //Set pointer mode to device
            cublasLtPointerMode_t pointerMode = CUBLASLT_POINTER_MODE_DEVICE;
            check_cublas_status(cublasLtMatmulDescSetAttribute(computeDesc_dot,
                CUBLASLT_MATMUL_DESC_POINTER_MODE, &pointerMode, sizeof(pointerMode)));
        }

        //Fake memory copy to device for constants
        void hostToDevice() {

            // Allocate and set d_one
            float h_one = 1.0f;
            check_cuda_status(cudaMalloc(&d_one, sizeof(float)));
            check_cuda_status(cudaMemcpy(d_one, &h_one, sizeof(float), cudaMemcpyHostToDevice));

            // Allocate and set d_zero
            float h_zero = 0.0f;
            check_cuda_status(cudaMalloc(&d_zero, sizeof(float)));
            check_cuda_status(cudaMemcpy(d_zero, &h_zero, sizeof(float), cudaMemcpyHostToDevice));
        }

        inline void setMatrixDescs() {
            //Transposed A
            check_cublas_status(cublasLtMatrixLayoutCreate(&Adesc_dot, CUDA_R_8F_E4M3, 1, Rows, 1));    //leading dimension !!!Assumes SoA layout => tightly packed data
            check_cublas_status(cublasLtMatrixLayoutCreate(&Bdesc_dot, CUDA_R_8F_E4M3, Rows, 1, Rows));    //..
            check_cublas_status(cublasLtMatrixLayoutCreate(&Cdesc_dot, CUDA_R_16BF, 1, 1, 1));
            check_cublas_status(cublasLtMatrixLayoutCreate(&Ddesc_dot, CUDA_R_16BF, 1, 1, 1));
        }

        inline void findAlgoAndWorkspace(void*& workspace, size_t& workspaceSize, size_t maxWorkspace,
                                        cublasLtMatmulDesc_t& computeDesc,
                                        cublasLtMatrixLayout_t& Adesc,
                                        cublasLtMatrixLayout_t& Bdesc,
                                        cublasLtMatrixLayout_t& Cdesc,
                                        cublasLtMatrixLayout_t& Ddesc) {

            //Set preference of max workspace
            cublasLtMatmulPreference_t pref;
            check_cublas_status(cublasLtMatmulPreferenceCreate(&pref));
            check_cublas_status(cublasLtMatmulPreferenceSetAttribute(
                pref,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, // The attribute to set
                &maxWorkspace,                            // Pointer to the value
                sizeof(maxWorkspace)                      // Size of the value
            ));

            //maybe set architecture or anything
            //Actually get algorithm
            std::cout << "Getting heuristic algorithm... (3)" << std::endl;
            int returnAlgoCount = 0;
            cublasLtMatmulHeuristicResult_t heuristicResult;
            status = cublasLtMatmulAlgoGetHeuristic(
                handle,
                computeDesc,
                Adesc,
                Bdesc,
                Cdesc,
                Ddesc,
                pref,                 // Your preference object
                1,                    // We only want the 1 best algorithm
                &heuristicResult,     // The array to store results
                &returnAlgoCount      // How many algorithms were actually returned
            );
            if(status == CUBLAS_STATUS_NOT_SUPPORTED) {
                std::cout << "No heuristic function available for current configuration." << std::endl;
                throw std::runtime_error("No heuristic function available for current configuration.");     
            }
            if (status == CUBLAS_STATUS_SUCCESS || returnAlgoCount == 0) {  //Should be redundant
                std::cout << "No suitable CUBLASLT algorithm found" << std::endl;
                throw std::runtime_error("No suitable CUBLASLT algorithm found");     
            }


            std::cout << "Getting workspace size... (DOESN'T WORK YET)" << std::endl;

            // Now we have the workspace size
            std::cout << "Allocating workspace..." << std::endl;
            check_cuda_status(cudaMalloc(&workspace, workspaceSize));
            algo_dot = heuristicResult.algo;
        }


        
        void launch_fp8_dot() { 

            assert(BlockSize == 128);
            static_assert(std::is_same_v<Scale_T, float>, "Scale_T must be float for fp8 dot product");
            assert(Rows % BlockSize == 0);
            assert(Cols == 1);

            std::cout << "Getting CuBlas handle..." << std::endl;
            check_cublas_status(cublasLtCreate(&handle));

            std::cout << "Setting dot product descriptor..." << std::endl;
            setDescrDot();
            
            std::cout << "Copying Memory to Device..." << std::endl;
            hostToDevice();

            std::cout << "Creating matrix layouts..." << std::endl;
            setMatrixDescs();

            std::cout << "Finding Workspace and Algo information... " << std::endl;
            size_t maxWorkspace_dot = 10000 * Rows * Cols * Cols * Rows * sizeof(float); // a lot of workspace
            findAlgoAndWorkspace(workspace_dot, 
                                workspaceSize_dot, 
                                maxWorkspace_dot,   
                                computeDesc_dot,
                                Adesc_dot, Bdesc_dot, Cdesc_dot, Ddesc_dot);

            std::cout << "Allocating device memory for dot product result..." << std::endl;
            check_cuda_status(cudaMalloc(&D_dot, sizeof(__nv_bfloat16)));
         }

    public:
        CudaBackendProto() {
            std::cout << "Initializing CudaBackendProto..." << std::endl;
            launch_fp8_dot();
            std::cout << "CudaBackendProto initialized." << std::endl;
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
            cublasLtMatrixLayoutDestroy(Cdesc_dot);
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

        float dot(bfp::BlockVector<Rows, BlockSize, Element_T, Scale_T, Bias_T>& a,
                  bfp::BlockVector<Rows, BlockSize, Element_T, Scale_T, Bias_T>& b) {   

            //For efficiency, we do NOT check if the bias of these vectors is zero. We just assume it
            //We should not even send the biases to the GPU

            // void* d_a_scale_ptr = a.scales(); // Get device pointer to A's scales
            // void* d_b_scale_ptr = b.scales(); // Get device pointer to B's scales
            // cublasLtMatmulDescSetAttribute(computeDesc_dot, 
            //     CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_a_scale_ptr, sizeof(d_a_scale_ptr));
            // cublasLtMatmulDescSetAttribute(computeDesc_dot, 
            //     CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_b_scale_ptr, sizeof(d_b_scale_ptr));
            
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

            __nv_bfloat16 h_result; // Host variable to store result
            cudaStatus = cudaMemcpy(&h_result, D_dot, sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            check_cuda_status(cudaStatus);

            float h_result_float = __bfloat162float(h_result);
            return h_result_float; // Return the value from the GPU

         };
        // void matvec(bfp::BlockMatrix& A, bfp::BlockVector& b, bfp::BlockVector& res) { /*...*/ };
        // void matmul(bfp::BlockMatrix& A, bfp::BlockMatrix& B, bfp::BlockMatrix& res) { /*...*/ };
    };
}