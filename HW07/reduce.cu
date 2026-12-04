#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <utility>
#include "reduce.cuh"

static void checkCuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

// Reduction #4: first add during global load, then sequential shared-memory
// addressing. Based on NVIDIA's Optimizing Parallel Reduction in CUDA slides.
__global__ void reduce_kernel(float *g_idata, float *g_odata, unsigned int n) {
    extern __shared__ float partial[];
    const unsigned int tid = threadIdx.x;
    const size_t i = static_cast<size_t>(blockIdx.x) * (2 * blockDim.x) + tid;
    float sum = i < n ? g_idata[i] : 0.0f;
    if (i + blockDim.x < n) sum += g_idata[i + blockDim.x];
    partial[tid] = sum;
    __syncthreads();

    // For power-of-two blocks this is the usual stride = blockDim.x/2,...,1.
    // Ceil division also preserves the unpaired value for odd active counts.
    for (unsigned int active = blockDim.x; active > 1; active = (active + 1) / 2) {
        const unsigned int half = (active + 1) / 2;
        if (tid < active / 2) partial[tid] += partial[tid + half];
        __syncthreads();
    }
    if (tid == 0) g_odata[blockIdx.x] = partial[0];
}

void reduce(float **input, float **output, unsigned int N, unsigned int threads_per_block) {
    if (!input || !output || !*input || !*output || *input == *output ||
        N == 0 || N > (1u << 30) || threads_per_block == 0 || threads_per_block > 1024) {
        throw std::invalid_argument("Require distinct buffers, 1 <= N <= 2^30, 1 <= threads <= 1024");
    }
    unsigned int remaining = N;
    // The buffers alternate roles. Each later output fits in either allocation,
    // since partial-sum counts decrease monotonically. N=1 is handled too.
    do {
        const unsigned int span = 2 * threads_per_block;
        const unsigned int blocks = remaining / span + (remaining % span != 0);
        reduce_kernel<<<blocks, threads_per_block, threads_per_block * sizeof(float)>>>(
            *input, *output, remaining);
        checkCuda(cudaGetLastError(), "reduce kernel launch");
        std::swap(*input, *output);
        remaining = blocks;
    } while (remaining > 1);
    // After pointer swaps, (*input)[0] contains the GPU-computed final sum.
    checkCuda(cudaDeviceSynchronize(), "reduce execution");
}
