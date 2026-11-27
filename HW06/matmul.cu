#include <cstddef>
#include <limits>
#include <stdexcept>
#include <cuda_runtime.h>
#include "matmul.cuh"

__global__ void matmul_kernel(const float *A, const float *B, float *C,
                              size_t n) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= n * n) {
        return;
    }
    const size_t row = index / n;
    const size_t column = index % n;
    float sum = 0.0f;
    for (size_t k = 0; k < n; ++k) {
        sum += A[row * n + k] * B[k * n + column];
    }
    C[index] = sum;
}

void matmul(const float *A, const float *B, float *C, size_t n,
            unsigned int threads_per_block) {
    if (threads_per_block == 0 || threads_per_block > 1024) {
        throw std::invalid_argument("threads_per_block must be in [1,1024]");
    }
    if (n == 0) {
        return;
    }
    if (n > std::numeric_limits<size_t>::max() / n) {
        throw std::overflow_error("n*n exceeds size_t");
    }
    const size_t count = n * n;
    const size_t blocks = count / threads_per_block + (count % threads_per_block != 0);
    if (blocks > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("1D grid is too large");
    }
    matmul_kernel<<<static_cast<unsigned int>(blocks), threads_per_block>>>(A, B, C, n);
}
