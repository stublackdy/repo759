#include <cstddef>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>
#include "matmul.cuh"

static void checkCuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
__global__ void matmul_kernel(const T *A, const T *B, T *C, unsigned int n) {
    extern __shared__ __align__(16) unsigned char storage[];
    const unsigned int tile = blockDim.x;
    const unsigned int x = threadIdx.x;
    const unsigned int y = threadIdx.y;
    const size_t row = static_cast<size_t>(blockIdx.y) * tile + y;
    const size_t column = static_cast<size_t>(blockIdx.x) * tile + x;
    T *sharedA = reinterpret_cast<T *>(storage);
    T *sharedB = sharedA + tile * tile;
    T sum = T(0);
    for (size_t base = 0; base < n; base += tile) {
        sharedA[y * tile + x] = row < n && base + x < n ? A[row * n + base + x] : T(0);
        sharedB[y * tile + x] = base + y < n && column < n ? B[(base + y) * n + column] : T(0);
        __syncthreads();
        for (unsigned int k = 0; k < tile; ++k) {
            sum += sharedA[y * tile + k] * sharedB[k * tile + x];
        }
        // Finish consuming both tiles before any thread overwrites them.
        __syncthreads();
    }
    if (row < n && column < n) C[row * n + column] = sum;
}

template <typename T>
static void launchMatmul(const T *A, const T *B, T *C, unsigned int n,
                         unsigned int block_dim) {
    if (n == 0 || n > 16384 || block_dim == 0 || block_dim > 32) {
        throw std::invalid_argument("Require 1 <= n <= 16384 and 1 <= block_dim <= 32");
    }
    const unsigned int blocks = n / block_dim + (n % block_dim != 0);
    const dim3 block(block_dim, block_dim);
    const dim3 grid(blocks, blocks);
    const size_t shared_bytes = 2 * static_cast<size_t>(block_dim) * block_dim * sizeof(T);
    matmul_kernel<T><<<grid, block, shared_bytes>>>(A, B, C, n);
    checkCuda(cudaGetLastError(), "matmul kernel launch");
    // Required by the instructor-provided interface.
    checkCuda(cudaDeviceSynchronize(), "matmul kernel execution");
}

void matmul_1(const int *A, const int *B, int *C, unsigned int n, unsigned int block_dim) {
    launchMatmul(A, B, C, n, block_dim);
}
void matmul_2(const float *A, const float *B, float *C, unsigned int n, unsigned int block_dim) {
    launchMatmul(A, B, C, n, block_dim);
}
void matmul_3(const double *A, const double *B, double *C, unsigned int n, unsigned int block_dim) {
    launchMatmul(A, B, C, n, block_dim);
}
