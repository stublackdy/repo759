#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "reduce.cuh"

static void requireCuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

struct DeviceArray {
    float *data = nullptr;
    explicit DeviceArray(size_t count) {
        requireCuda(cudaMalloc(reinterpret_cast<void **>(&data), count * sizeof(float)), "allocate buffer");
    }
    ~DeviceArray() { cudaFree(data); }
    DeviceArray(const DeviceArray &) = delete;
    DeviceArray &operator=(const DeviceArray &) = delete;
};

struct Events {
    cudaEvent_t start = nullptr, stop = nullptr;
    Events() {
        requireCuda(cudaEventCreate(&start), "create start event");
        try { requireCuda(cudaEventCreate(&stop), "create stop event"); }
        catch (...) { cudaEventDestroy(start); throw; }
    }
    ~Events() { cudaEventDestroy(stop); cudaEventDestroy(start); }
};

static unsigned int parsePositive(const char *argument, unsigned int maximum, const char *name) {
    const std::string text(argument);
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    }
    const auto value = std::stoull(text);
    if (value == 0 || value > maximum) throw std::invalid_argument(std::string(name) + " out of range");
    return static_cast<unsigned int>(value);
}

// Conservative forward-error bound for the actual multi-stage addition tree.
// Absolute rather than relative error is needed when positive/negative inputs cancel.
static double sumTolerance(unsigned int n, unsigned int threads, double sum_abs) {
    unsigned int depth = 0;
    do {
        ++depth; // first add during load
        for (unsigned int active = threads; active > 1; active = (active + 1) / 2) ++depth;
        const unsigned int span = 2 * threads;
        n = n / span + (n % span != 0);
    } while (n > 1);
    const double u = std::numeric_limits<float>::epsilon() / 2.0;
    return std::max(1e-5, 2.0 * depth * u / (1.0 - depth * u) * sum_abs);
}

int main(int argc, char **argv) {
    try {
        if (argc != 3) throw std::invalid_argument("Usage: ./task2 N threads_per_block");
        const unsigned int n = parsePositive(argv[1], 1u << 30, "N");
        const unsigned int threads = parsePositive(argv[2], 1024, "threads_per_block");
        int device = 0;
        cudaDeviceProp properties{};
        requireCuda(cudaGetDevice(&device), "get device");
        requireCuda(cudaGetDeviceProperties(&properties, device), "get device properties");
        if (threads > static_cast<unsigned int>(properties.maxThreadsPerBlock) ||
            threads > static_cast<unsigned int>(properties.maxThreadsDim[0]) ||
            threads * sizeof(float) > properties.sharedMemPerBlock) {
            throw std::invalid_argument("device does not support this block size");
        }
        const unsigned int span = 2 * threads;
        const unsigned int blocks = n / span + (n % span != 0);
        std::vector<float> host(n);
        std::mt19937 generator(17);
        std::uniform_real_distribution<float> values(-1.0f, 1.0f);
        double reference = 0, sum_abs = 0;
        for (float &value : host) {
            value = values(generator);
            reference += static_cast<double>(value);
            sum_abs += std::fabs(static_cast<double>(value));
        }
        DeviceArray original(n), scratch(blocks);
        Events events;
        const size_t bytes = static_cast<size_t>(n) * sizeof(float);
        requireCuda(cudaMemcpy(original.data, host.data(), bytes, cudaMemcpyHostToDevice), "copy input");
        float *input = original.data, *output = scratch.data;
        reduce(&input, &output, n, threads); // untimed warm-up

        // The warm-up can overwrite both buffers: restore the full original array
        // and reset the pointer roles before timing the complete reduction.
        requireCuda(cudaMemcpy(original.data, host.data(), bytes, cudaMemcpyHostToDevice), "restore input");
        input = original.data;
        output = scratch.data;
        requireCuda(cudaDeviceSynchronize(), "finish setup");
        requireCuda(cudaEventRecord(events.start), "record start");
        reduce(&input, &output, n, threads);
        requireCuda(cudaEventRecord(events.stop), "record stop");
        requireCuda(cudaEventSynchronize(events.stop), "wait for stop");
        float milliseconds = 0, result = 0;
        requireCuda(cudaEventElapsedTime(&milliseconds, events.start, events.stop), "elapsed time");
        requireCuda(cudaMemcpy(&result, input, sizeof(float), cudaMemcpyDeviceToHost), "read sum");
        const double error = std::fabs(static_cast<double>(result) - reference);
        if (!std::isfinite(result) || error > sumTolerance(n, threads, sum_abs)) {
            throw std::runtime_error("GPU sum failed double-precision CPU reference tolerance check");
        }
        // CPU reference calculation is validation only, outside the timed reduce call.
        std::printf("%.9g\n%.9g\n", result, milliseconds);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
