#include <cstddef>
#include <stdexcept>
#include <cuda_runtime.h>
#include "stencil.cuh"

__global__ void stencil_kernel(const float *image, const float *mask, float *output,
                               unsigned int n, unsigned int R) {
    extern __shared__ float shared[];
    const unsigned int tid = threadIdx.x;
    const unsigned int width = blockDim.x;
    const unsigned int mask_size = 2 * R + 1;
    const size_t start = static_cast<size_t>(blockIdx.x) * width;
    const size_t index = start + tid;
    float *shared_mask = shared;
    float *tile = shared_mask + mask_size;
    float *results = tile + width + 2 * R;

    // Cooperatively load the mask and image tile, including both halos.
    if (tid < mask_size) shared_mask[tid] = mask[tid];
    for (unsigned int k = tid; k < width + 2 * R; k += width) {
        const long long source = static_cast<long long>(start) + k - R;
        tile[k] = (source >= 0 && source < static_cast<long long>(n))
                      ? image[source] : 1.0f;
    }
    __syncthreads();

    if (index < n) {
        float sum = 0.0f;
        for (unsigned int k = 0; k < mask_size; ++k) {
            sum += tile[tid + k] * shared_mask[k];
        }
        results[tid] = sum;
    }
    // Even inactive threads in the final block must reach both barriers.
    __syncthreads();
    if (index < n) output[index] = results[tid];
}

__host__ void stencil(const float *image, const float *mask, float *output,
                      unsigned int n, unsigned int R, unsigned int threads_per_block) {
    if (threads_per_block == 0 || threads_per_block > 1024 ||
        R > (threads_per_block - 1) / 2) {
        throw std::invalid_argument("Require 1 <= threads_per_block <= 1024 and 2*R+1 <= threads_per_block");
    }
    if (n == 0) return;
    const unsigned int blocks = n / threads_per_block + (n % threads_per_block != 0);
    // Mask (2R+1), input tile (threads+2R), and output tile (threads).
    const size_t shared_bytes = (2 * static_cast<size_t>(threads_per_block) + 4 * R + 1) * sizeof(float);
    stencil_kernel<<<blocks, threads_per_block, shared_bytes>>>(image, mask, output, n, R);
}
