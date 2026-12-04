#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <cuda_runtime.h>
#include "matmul.cuh"

static void requireCuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
struct ManagedMatrices {
    T *A = nullptr, *B = nullptr, *C = nullptr;
    explicit ManagedMatrices(size_t count, size_t guard = 0) {
        try {
            requireCuda(cudaMallocManaged(reinterpret_cast<void **>(&A), count * sizeof(T)), "allocate A");
            requireCuda(cudaMallocManaged(reinterpret_cast<void **>(&B), count * sizeof(T)), "allocate B");
            requireCuda(cudaMallocManaged(reinterpret_cast<void **>(&C), (count + guard) * sizeof(T)), "allocate C");
        } catch (...) {
            if (C) cudaFree(C);
            if (B) cudaFree(B);
            if (A) cudaFree(A);
            throw;
        }
    }
    ~ManagedMatrices() {
        if (C) cudaFree(C);
        if (B) cudaFree(B);
        if (A) cudaFree(A);
    }
    ManagedMatrices(const ManagedMatrices &) = delete;
    ManagedMatrices &operator=(const ManagedMatrices &) = delete;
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

template <typename T>
static void multiply(const T *A, const T *B, T *C, unsigned int n, unsigned int block_dim) {
    if constexpr (std::is_same_v<T, int>) matmul_1(A, B, C, n, block_dim);
    else if constexpr (std::is_same_v<T, float>) matmul_2(A, B, C, n, block_dim);
    else matmul_3(A, B, C, n, block_dim);
}

static unsigned int parsePositive(const char *argument, unsigned int maximum, const char *name) {
    const std::string text(argument);
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    }
    const auto value = std::stoull(text);
    if (value == 0 || value > maximum) throw std::invalid_argument(std::string(name) + " out of range");
    return static_cast<unsigned int>(value);
}

template <typename T>
static void verifyElement(const ManagedMatrices<T> &m, unsigned int n, size_t index) {
    const size_t row = index / n, column = index % n;
    double expected = 0;
    for (size_t k = 0; k < n; ++k) {
        expected += static_cast<double>(m.A[row * n + k]) * m.B[k * n + column];
    }
    // Integer inputs in [-2,2] yield exact sums in all three types: |partial sum| <= 4*n.
    if (static_cast<double>(m.C[index]) != expected) {
        throw std::runtime_error("CPU reference mismatch at index " + std::to_string(index));
    }
}

template <typename T>
static void runType(unsigned int n, unsigned int block_dim) {
    const size_t count = static_cast<size_t>(n) * n;
    ManagedMatrices<T> m(count);
    std::mt19937 generator(17);
    std::uniform_int_distribution<int> values(-2, 2);
    for (size_t i = 0; i < count; ++i) {
        m.A[i] = static_cast<T>(values(generator));
        m.B[i] = static_cast<T>(values(generator));
        m.C[i] = T(0);
    }
    Events events;
    // The warm-up migrates managed inputs/output to the GPU before measurement.
    multiply(m.A, m.B, m.C, n, block_dim);
    // No CPU access to the managed arrays between warm-up and measured invocation.
    requireCuda(cudaMemset(m.C, std::is_same_v<T, int> ? 0x80 : 0xff, count * sizeof(T)), "set output sentinel");
    requireCuda(cudaDeviceSynchronize(), "finish setup");
    requireCuda(cudaEventRecord(events.start), "record start");
    multiply(m.A, m.B, m.C, n, block_dim);
    requireCuda(cudaEventRecord(events.stop), "record stop");
    requireCuda(cudaEventSynchronize(events.stop), "wait for stop");
    float milliseconds = 0;
    requireCuda(cudaEventElapsedTime(&milliseconds, events.start, events.stop), "elapsed time");

    // Host access and all reference checks are outside timing.
    for (size_t i = 0; i < count; ++i) {
        const double value = static_cast<double>(m.C[i]);
        if (!std::isfinite(value) || std::fabs(value) > 4.0 * n) {
            throw std::runtime_error("nonfinite, unwritten, or out-of-range output");
        }
    }
    if (n <= 64) {
        for (size_t i = 0; i < count; ++i) verifyElement(m, n, i);
    } else {
        std::set<size_t> samples{0, n - 1, n, count / 2, count - n, count - 1};
        std::mt19937 sample_generator(759);
        std::uniform_int_distribution<size_t> pick(0, count - 1);
        while (samples.size() < 64) samples.insert(pick(sample_generator));
        for (size_t i : samples) verifyElement(m, n, i);
    }
    std::printf("%.17g\n%.17g\n%.9g\n", static_cast<double>(m.C[0]),
                static_cast<double>(m.C[count - 1]), milliseconds);
    std::fflush(stdout);
    // All matrices are freed on return, before allocating the next data type.
}

int main(int argc, char **argv) {
    try {
        if (argc != 3) throw std::invalid_argument("Usage: ./task1 n block_dim");
        const unsigned int n = parsePositive(argv[1], 16384, "n");
        const unsigned int tile = parsePositive(argv[2], 32, "block_dim");
        int device = 0;
        cudaDeviceProp properties{};
        requireCuda(cudaGetDevice(&device), "get device");
        requireCuda(cudaGetDeviceProperties(&properties, device), "get device properties");
        if (!properties.managedMemory || tile * tile > static_cast<unsigned int>(properties.maxThreadsPerBlock) ||
            tile > static_cast<unsigned int>(properties.maxThreadsDim[0]) ||
            tile > static_cast<unsigned int>(properties.maxThreadsDim[1]) ||
            2 * static_cast<size_t>(tile) * tile * sizeof(double) > properties.sharedMemPerBlock) {
            throw std::invalid_argument("device does not support requested managed-memory launch");
        }
        runType<int>(n, tile);
        runType<float>(n, tile);
        runType<double>(n, tile);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
