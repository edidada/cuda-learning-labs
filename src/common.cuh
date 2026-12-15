#ifndef CUDA_LEARNING_LABS_COMMON_CUH
#define CUDA_LEARNING_LABS_COMMON_CUH

// Shared helpers for the learning labs: error checking, timing, device info.
// Kept dependency-free so every lab compiles with a plain `nvcc file.cu`.

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(expr)                                                     \
    do {                                                                     \
        cudaError_t err__ = (expr);                                          \
        if (err__ != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error at %s:%d: %s -> %s\n", __FILE__, \
                         __LINE__, #expr, cudaGetErrorString(err__));        \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

#define CUDA_CHECK_LAST()                                                    \
    do {                                                                     \
        cudaError_t err__ = cudaGetLastError();                              \
        if (err__ != cudaSuccess) {                                          \
            std::fprintf(stderr, "Kernel launch failed at %s:%d: %s\n",      \
                         __FILE__, __LINE__, cudaGetErrorString(err__));     \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

// Wall-clock style timing on the GPU timeline: warm up, then time `iters`
// launches with CUDA events. The functor must issue asynchronous work.
template <typename Fn>
float bench_ms(Fn&& fn, int warmups = 5, int iters = 20)
{
    for (int i = 0; i < warmups; ++i) {
        fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return elapsed_ms / static_cast<float>(iters);
}

// Report the numbers that matter for the labs. Uses cudaDeviceGetAttribute for
// the fields removed from cudaDeviceProp in CUDA 13.0 (memory clock/bus width).
inline void print_device_info()
{
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    int memory_clock_khz = 0;
    int memory_bus_bits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&memory_clock_khz,
                                      cudaDevAttrMemoryClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&memory_bus_bits,
                                      cudaDevAttrGlobalMemoryBusWidth,
                                      device));
    const double peak_bandwidth_gbs =
        2.0 * memory_clock_khz * (memory_bus_bits / 8) / 1.0e6;

    std::printf("Device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    std::printf("SMs: %d, warp size: %d, threads/SM: %d\n",
                prop.multiProcessorCount, prop.warpSize,
                prop.maxThreadsPerMultiProcessor);
    std::printf("Global memory: %.2f GiB, peak bandwidth: %.1f GB/s\n",
                prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
                peak_bandwidth_gbs);
    std::printf("Shared memory/block: %.1f KiB, L2: %d KiB\n",
                prop.sharedMemPerBlock / 1024.0, prop.l2CacheSize / 1024);
    std::printf("\n");
}

#endif  // CUDA_LEARNING_LABS_COMMON_CUH
