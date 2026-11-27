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
#include "matmul.cuh"

static void requireCuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

struct CudaResources {
    float *A = nullptr;
    float *B = nullptr;
    float *C = nullptr;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    ~CudaResources() {
        if (stop) cudaEventDestroy(stop);
        if (start) cudaEventDestroy(start);
        if (C) cudaFree(C);
        if (B) cudaFree(B);
        if (A) cudaFree(A);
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

static void verifyElement(const std::vector<float> &A, const std::vector<float> &B,
                          const std::vector<float> &C, size_t n, size_t index) {
    const size_t row = index / n;
    const size_t column = index % n;
    double reference = 0.0;
    double absolute_sum = 0.0;
    for (size_t k = 0; k < n; ++k) {
        const double product = static_cast<double>(A[row * n + k]) * B[k * n + column];
        reference += product;
        absolute_sum += std::fabs(product);
    }
    // Conservative roundoff bound for float products and sequential accumulation.
    const double neps = 2.0 * n * std::numeric_limits<float>::epsilon();
    const double tolerance = 1.0e-6 + (neps / (1.0 - neps)) * absolute_sum;
    if (!std::isfinite(C[index]) || std::fabs(C[index] - reference) > tolerance) {
        throw std::runtime_error("CPU reference mismatch at index " + std::to_string(index));
    }
}

int main(int argc, char **argv) {
    try {
        if (argc != 3) {
            throw std::invalid_argument("Usage: ./task1 n threads_per_block");
        }
        const size_t n = parsePositive(argv[1], 16384, "n");
        const unsigned int threads = static_cast<unsigned int>(
            parsePositive(argv[2], 1024, "threads_per_block"));
        int device_id = 0;
        cudaDeviceProp properties{};
        requireCuda(cudaGetDevice(&device_id), "get device");
        requireCuda(cudaGetDeviceProperties(&properties, device_id), "get device properties");
        if (threads > static_cast<unsigned int>(properties.maxThreadsPerBlock) ||
            threads > static_cast<unsigned int>(properties.maxThreadsDim[0])) {
            throw std::invalid_argument("thread count exceeds this device's limit");
        }
        const size_t count = n * n;
        const size_t bytes = count * sizeof(float);
        std::vector<float> A(count), B(count), C(count);
        std::mt19937 generator(17);
        std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
        for (size_t i = 0; i < count; ++i) {
            A[i] = distribution(generator);
            B[i] = distribution(generator);
        }
        CudaResources device;
        requireCuda(cudaMalloc(reinterpret_cast<void **>(&device.A), bytes), "allocate A");
        requireCuda(cudaMalloc(reinterpret_cast<void **>(&device.B), bytes), "allocate B");
        requireCuda(cudaMalloc(reinterpret_cast<void **>(&device.C), bytes), "allocate C");
        requireCuda(cudaMemcpy(device.A, A.data(), bytes, cudaMemcpyHostToDevice), "copy A");
        requireCuda(cudaMemcpy(device.B, B.data(), bytes, cudaMemcpyHostToDevice), "copy B");

        // One untimed warm-up. matmul overwrites C rather than accumulating into it.
        matmul(device.A, device.B, device.C, n, threads);
        requireCuda(cudaGetLastError(), "warm-up launch");
        requireCuda(cudaDeviceSynchronize(), "warm-up execution");
        // NaNs expose missing writes by the timed invocation.
        requireCuda(cudaMemset(device.C, 0xff, bytes), "initialize C sentinel");
        requireCuda(cudaDeviceSynchronize(), "finish setup");
        requireCuda(cudaEventCreate(&device.start), "create start event");
        requireCuda(cudaEventCreate(&device.stop), "create stop event");
        requireCuda(cudaEventRecord(device.start), "record start");
        matmul(device.A, device.B, device.C, n, threads);
        requireCuda(cudaGetLastError(), "timed launch");
        requireCuda(cudaEventRecord(device.stop), "record stop");
        requireCuda(cudaEventSynchronize(device.stop), "wait for result");
        float milliseconds = 0.0f;
        requireCuda(cudaEventElapsedTime(&milliseconds, device.start, device.stop), "elapsed time");
        requireCuda(cudaMemcpy(C.data(), device.C, bytes, cudaMemcpyDeviceToHost), "read C");

        for (float value : C) {
            if (!std::isfinite(value)) throw std::runtime_error("nonfinite or unwritten output");
        }
        // Full reference for small matrices; 64 deterministic samples for large ones.
        // This avoids an O(n^3) CPU reference during the large GPU scaling sweep.
        if (n <= 64) {
            for (size_t i = 0; i < count; ++i) verifyElement(A, B, C, n, i);
        } else {
            std::set<size_t> samples{0, n - 1, n, count / 2, count - n, count - 1};
            std::mt19937 sample_generator(759);
            std::uniform_int_distribution<size_t> pick(0, count - 1);
            while (samples.size() < 64) samples.insert(pick(sample_generator));
            for (size_t i : samples) verifyElement(A, B, C, n, i);
        }
        std::printf("%.9g\n%.9g\n", C.back(), milliseconds);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
