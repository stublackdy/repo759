#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "stencil.cuh"

static void requireCuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

struct CudaResources {
    float *image = nullptr;
    float *mask = nullptr;
    float *output = nullptr;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    ~CudaResources() {
        if (stop) cudaEventDestroy(stop);
        if (start) cudaEventDestroy(start);
        if (output) cudaFree(output);
        if (mask) cudaFree(mask);
        if (image) cudaFree(image);
    }
};

static size_t parsePositive(const char *argument, size_t maximum, const char *name) {
    const std::string text(argument);
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    }
    const unsigned long long value = std::stoull(text);
    if (value == 0 || value > maximum) {
        throw std::invalid_argument(std::string(name) + " is outside the supported range");
    }
    return static_cast<size_t>(value);
}

static void verifyElement(const std::vector<float> &image, const std::vector<float> &mask,
                          const std::vector<float> &output, unsigned int R, size_t index) {
    double reference = 0.0, absolute_sum = 0.0;
    for (size_t k = 0; k < mask.size(); ++k) {
        const long long source = static_cast<long long>(index) + static_cast<long long>(k) - R;
        const double value = source >= 0 && source < static_cast<long long>(image.size())
                                 ? image[static_cast<size_t>(source)] : 1.0;
        const double product = value * mask[k];
        reference += product;
        absolute_sum += std::fabs(product);
    }
    const double neps = 2.0 * mask.size() * std::numeric_limits<float>::epsilon();
    const double tolerance = 1.0e-6 + neps / (1.0 - neps) * absolute_sum;
    if (!std::isfinite(output[index]) || std::fabs(output[index] - reference) > tolerance) {
        throw std::runtime_error("CPU reference mismatch at index " + std::to_string(index));
    }
}

int main(int argc, char **argv) {
    try {
        if (argc != 4) {
            throw std::invalid_argument("Usage: ./task2 n R threads_per_block");
        }
        const unsigned int n = static_cast<unsigned int>(
            parsePositive(argv[1], std::numeric_limits<unsigned int>::max(), "n"));
        const unsigned int R = static_cast<unsigned int>(parsePositive(argv[2], 511, "R"));
        const unsigned int threads = static_cast<unsigned int>(
            parsePositive(argv[3], 1024, "threads_per_block"));
        if (2 * R + 1 > threads) {
            throw std::invalid_argument("threads_per_block must be at least 2*R+1");
        }
        int device_id = 0;
        cudaDeviceProp properties{};
        requireCuda(cudaGetDevice(&device_id), "get device");
        requireCuda(cudaGetDeviceProperties(&properties, device_id), "get device properties");
        if (threads > static_cast<unsigned int>(properties.maxThreadsPerBlock) ||
            threads > static_cast<unsigned int>(properties.maxThreadsDim[0])) {
            throw std::invalid_argument("thread count exceeds this device's limit");
        }
        const size_t shared_bytes = (2 * static_cast<size_t>(threads) + 4 * R + 1) * sizeof(float);
        if (shared_bytes > properties.sharedMemPerBlock ||
            n / threads + (n % threads != 0) > static_cast<unsigned int>(properties.maxGridSize[0])) {
            throw std::invalid_argument("launch exceeds this device's limits");
        }
        const size_t count = n;
        const size_t mask_size = 2 * R + 1;
        const size_t mask_bytes = mask_size * sizeof(float);
        const size_t bytes = count * sizeof(float);
        std::vector<float> image(count), mask(mask_size), output(count);
        std::mt19937 generator(17);
        std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
        for (size_t i = 0; i < count; ++i) {
            image[i] = distribution(generator);
        }
        for (float &value : mask) value = distribution(generator);
        CudaResources device;
        requireCuda(cudaMalloc(reinterpret_cast<void **>(&device.image), bytes), "allocate image");
        requireCuda(cudaMalloc(reinterpret_cast<void **>(&device.mask), mask_bytes), "allocate mask");
        requireCuda(cudaMalloc(reinterpret_cast<void **>(&device.output), bytes), "allocate output");
        requireCuda(cudaMemcpy(device.image, image.data(), bytes, cudaMemcpyHostToDevice), "copy image");
        requireCuda(cudaMemcpy(device.mask, mask.data(), mask_bytes, cudaMemcpyHostToDevice), "copy mask");

        // One untimed warm-up. stencil overwrites output rather than accumulating into it.
        stencil(device.image, device.mask, device.output, n, R, threads);
        requireCuda(cudaGetLastError(), "warm-up launch");
        requireCuda(cudaDeviceSynchronize(), "warm-up execution");
        // NaNs expose missing writes by the timed invocation.
        requireCuda(cudaMemset(device.output, 0xff, bytes), "initialize output sentinel");
        requireCuda(cudaDeviceSynchronize(), "finish setup");
        requireCuda(cudaEventCreate(&device.start), "create start event");
        requireCuda(cudaEventCreate(&device.stop), "create stop event");
        requireCuda(cudaEventRecord(device.start), "record start");
        stencil(device.image, device.mask, device.output, n, R, threads);
        requireCuda(cudaGetLastError(), "timed launch");
        requireCuda(cudaEventRecord(device.stop), "record stop");
        requireCuda(cudaEventSynchronize(device.stop), "wait for result");
        float milliseconds = 0.0f;
        requireCuda(cudaEventElapsedTime(&milliseconds, device.start, device.stop), "elapsed time");
        requireCuda(cudaMemcpy(output.data(), device.output, bytes, cudaMemcpyDeviceToHost), "read output");

        for (float value : output) {
            if (!std::isfinite(value)) throw std::runtime_error("nonfinite or unwritten output");
        }
        // Full reference for small inputs; boundary/block-edge and random samples otherwise.
        // Avoid an O(n*R) CPU check at the largest benchmark sizes.
        if (n <= 4096) {
            for (size_t i = 0; i < count; ++i) verifyElement(image, mask, output, R, i);
        } else {
            std::set<size_t> samples{0, n - 1, count / 2};
            for (size_t edge : {static_cast<size_t>(R), static_cast<size_t>(threads), count - R}) {
                for (int offset : {-1, 0, 1}) {
                    const long long i = static_cast<long long>(edge) + offset;
                    if (i >= 0 && i < n) samples.insert(static_cast<size_t>(i));
                }
            }
            std::mt19937 sample_generator(759);
            std::uniform_int_distribution<size_t> pick(0, count - 1);
            while (samples.size() < 64) samples.insert(pick(sample_generator));
            for (size_t i : samples) verifyElement(image, mask, output, R, i);
        }
        std::printf("%.9g\n%.9g\n", output.back(), milliseconds);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
