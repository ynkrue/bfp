#include <bfp/cu/Hello.h>

#include <cassert>
#include <cublas_v2.h>

void bfp::cu::vectorAdd(const std::vector<double>& a,
                        const std::vector<double>& b,
                        std::vector<double>& c)
{
    assert(a.size() == b.size());
    size_t N = a.size();
    c.resize(N); // Ensure result has the right size

    // Device pointers
    double *d_a = nullptr, *d_b = nullptr;

    // Allocate device memory
    cudaMalloc((void**)&d_a, N * sizeof(double));
    cudaMalloc((void**)&d_b, N * sizeof(double));

    // Copy input vectors to device
    cudaMemcpy(d_a, a.data(), N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b.data(), N * sizeof(double), cudaMemcpyHostToDevice);

    // cuBLAS handle
    cublasHandle_t handle;
    cublasCreate(&handle);

    // Perform b = 1.0 * a + b  =>  we add a into b
    double alpha = 1.0;
    cublasDaxpy(handle, N, &alpha, d_a, 1, d_b, 1);

    // Copy result into c
    cudaMemcpy(c.data(), d_b, N * sizeof(double), cudaMemcpyDeviceToHost);

    // Cleanup
    cublasDestroy(handle);
    cudaFree(d_a);
    cudaFree(d_b);
}
