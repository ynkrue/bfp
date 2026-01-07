#pragma once

#include <cwchar>
#include <exception>
#include <string>
#include <type_traits>
#include <utility>

#if BFP_CUDA_ENABLED
#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#endif

namespace bfp
{
    /**
     * Base class for all errors.
     * \details Use the makeError<T> function to create errors.
     */
    class Error : public std::exception
    {
    public:
        std::string errorMessage = "Unknown error";

        virtual ~Error() = default;
        const char* what() const noexcept override
        {
            return errorMessage.c_str();
        }
    };

    /**
     * Create an error of type T with a given message
     * \tparam T Type of error to create, must be derived from Error.
     * \tparam Args Types of arguments to pass to the constructor of T.
     * \param message Error message.
     * \param args Arguments to pass to the constructor of T.
     * \return Instance of T with the given message.
     */
    template<typename T, typename... Args>
    T makeError(const std::string& message, Args... args)
        requires(std::is_base_of_v<Error, T>)
    {
        T err(std::forward<Args>(args)...);
        err.errorMessage = message;
        return err;
    }

#if BFP_CUDA_ENABLED
    /**
     * Wrapper for CUDA errors.
     */
    struct CudaError : public Error
    {
        cudaError_t cuError;
        virtual ~CudaError() = default;
        CudaError(cudaError_t err): cuError(err) {}
    };

    /**
     * Wrapper for CUBLAS errors.
     */
    struct CublasError : public Error
    {
        cublasStatus_t cublasStatus;
        virtual ~CublasError() = default;
        CublasError(cublasStatus_t status): cublasStatus(status) {}
    };
#endif
}

/** Handle -Wunused-parameter warning when CUDA is disabled. */
#if BFP_CUDA_ENABLED
#define BFP_USED_BY_CUDA
#else
#define BFP_USED_BY_CUDA [[maybe_unused]]
#endif

/** Indicate unreachable code to the compiler for optimization. */
#if defined(__GNUC__) || defined(__clang__)
#define BFP_UNREACHABLE() __builtin_unreachable()
#elif defined(_MSC_VER)
#define BFP_UNREACHABLE() __assume(false)
#else
#define BFP_UNREACHABLE() std::unreachable()
#endif

#if BFP_CUDA_ENABLED
/**
 * Evaluates `call` and throws a `bfp::CudaError` if the result
 * is not `cudaSuccess`.
 */
#define BFP_CUDA_CHECK(call)                                                                            \
    do                                                                                                  \
    {                                                                                                   \
        cudaError_t err = (call);                                                                       \
        if (err != cudaSuccess)                                                                         \
        {                                                                                               \
            throw bfp::makeError<bfp::CudaError>(                                                       \
                "BFP CUDA Error at " + std::string(__FILE__) + ":" + std::to_string(__LINE__) + " - " + \
                    std::string(cudaGetErrorString(err)),                                               \
                err);                                                                                   \
        }                                                                                               \
    } while (0)

/**
 * Evaluates `call` and throws a `bfp::CublasError` if the result
 * is not `CUBLAS_STATUS_SUCCESS`.
 */
#define BFP_CUBLAS_CHECK(call)                                                                   \
    do                                                                                           \
    {                                                                                            \
        cublasStatus_t status = (call);                                                          \
        if (status != CUBLAS_STATUS_SUCCESS)                                                     \
        {                                                                                        \
            throw bfp::makeError<bfp::CublasError>(                                              \
                "BFP cuBLAS Error at " + std::string(__FILE__) + ":" + std::to_string(__LINE__), \
                status);                                                                         \
        }                                                                                        \
    } while (0)
#endif
