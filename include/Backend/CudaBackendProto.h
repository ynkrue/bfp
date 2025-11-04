#pragma once
#include "Types.h"
#include "Tensor/BlockVector.h"
#include "Tensor/BlockMatrix.h"
#include <cassert>
#include <type_traits>
// Cuda headers

namespace Backend
{
    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    class CudaBackendProto {

        cublasStatus_t status;
        cublasLtHandle_t handle;
        cublasLtMatmulDesc_t computeDesc_dot;   //do we need different ones for dot, matvec, matmul?
        cublasLtMatmulAlgo_t algo_dot;
        void* workspace_dot = NULL;
        size_t workspaceSize_dot = 0;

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

            check_cublas_status(status);
            //// dot product descriptor

        }

        inline void findAlgoAndWorkspace(void*& workspace, size_t& workspaceSize, size_t maxWokspace,
                                        cublasLtMatmulDesc_t& computeDesc,
                                        cublasLtMatrixLayout_t& Adesc,
                                        cublasLtMatrixLayout_t& Bdesc,
                                        cublasLtMatrixLayout_t& Cdesc,
                                        cublasLtMatrixLayout_t& Ddesc) {

            //determine algorithm
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulHeuristicResult_t heuristicResult;

            cublasLtMatmulPreferenceCreate(&pref);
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
                Cdesc,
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

            status = cudaMalloc(&workspace, workspaceSize);
            algo = heuristicResult.algo;
            check_cublas_status(status);
        }

        //do we need templates?
        void ensure_device_buffers(QuantizedBlock& block) { /*...*/ }
        void launch_fp8_matmul(const Tensor::BlockMatrix& A, const Tensor::BlockMatrix& B, Tensor::BlockMatrix& res) { 

            assert(BlockSize == 128);
            assert(std::is_same<Scale_T, float>);

            //get handle
            status = cublasLtCreate(&handle)
            check_cublas_status(status);

            //dot product descriptor
            setDescrDot();

            size_t maxWorkspace_dot = Rows * Rows * sizeof(float); // a lot of workspace
            findAlgoAndWorkspace(workspace_dot, workspaceSize_dot, maxWorkspace_dot,
                                    Adesc, Bdesc, Cdesc, Ddesc);


         }

    public:
        CudaBackend() { /*...*/ }
        virtual ~CudaBackend() override { 
            cudaFree(workspace);
         }

        // dissalow copying etc.
        CudaBackend(const CudaBackend&) = delete;
        CudaBackend& operator=(const CudaBackend&) = delete;
        CudaBackend(CudaBackend&&) = delete;
        CudaBackend& operator=(CudaBackend&&) = delete;

        float dot(Tensor::BlockVector& a, Tensor::BlockVector& b) override { 
            
            status = cublasLtMatmul(
                handle,
                computeDesc_dot,
                !alpha,
                !A,
                Adesc,
                B,
                Bdesc,
                beta,
                C,
                Cdesc,
                D,
                Ddesc,
                algo,
                workspace,
                sizeof(workspace),
                NULL);           //default stream

         };
        void matvec(Tensor::BlockMatrix& A, Tensor::BlockVector& b, Tensor::BlockVector& res) override { /*...*/ };
        void matmul(Tensor::BlockMatrix& A, Tensor::BlockMatrix& B, Tensor::BlockMatrix& res) override { /*...*/ };
    };
}