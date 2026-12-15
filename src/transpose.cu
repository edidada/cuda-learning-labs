// Lab 3: matrix transpose, the canonical coalescing / shared-memory exercise.
//
// Naive transpose writes with a stride of n floats (uncoalesced stores).
// The tiled version stages 32x32 blocks in padded shared memory so both the
// global reads and the global writes are coalesced.
// Build: nvcc -O3 -arch=sm_75 src/transpose.cu -o build/transpose
// Run:   ./build/transpose [n]        (default n = 4096)

#include "common.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int TILE = 32;

// Thread (x, y) reads in[y][x] coalesced and writes out[x][y] strided.
__global__ void transpose_naive(const float* in, float* out, int n)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < n && y < n) {
        out[static_cast<size_t>(x) * n + y] =
            in[static_cast<size_t>(y) * n + x];
    }
}

// Load a 32x32 tile from in (coalesced), transpose it through shared memory
// (padded by one column to avoid bank conflicts), store to out (coalesced).
__global__ void transpose_tiled(const float* in, float* out, int n)
{
    __shared__ float tile[TILE][TILE + 1];

    const int x_in = blockIdx.x * TILE + threadIdx.x;
    const int y_in = blockIdx.y * TILE + threadIdx.y;
    if (x_in < n && y_in < n) {
        tile[threadIdx.y][threadIdx.x] =
            in[static_cast<size_t>(y_in) * n + x_in];
    }
    __syncthreads();

    const int x_out = blockIdx.y * TILE + threadIdx.x;
    const int y_out = blockIdx.x * TILE + threadIdx.y;
    if (x_out < n && y_out < n) {
        out[static_cast<size_t>(y_out) * n + x_out] =
            tile[threadIdx.x][threadIdx.y];
    }
}

float pseudo_random(int i)
{
    unsigned int x = static_cast<unsigned int>(i) * 1664525u + 1013904223u;
    return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
}

}  // namespace

int main(int argc, char** argv)
{
    const int n = argc > 1 ? std::atoi(argv[1]) : 4096;
    if (n <= 0) {
        std::fprintf(stderr, "n must be positive\n");
        return EXIT_FAILURE;
    }

    print_device_info();
    const size_t count = static_cast<size_t>(n) * n;
    std::printf("Transposing %d x %d floats (%.1f MiB per matrix)\n\n", n, n,
                static_cast<double>(count) * sizeof(float) /
                    (1024.0 * 1024.0));

    std::vector<float> h_in(count);
    for (size_t i = 0; i < count; ++i) {
        h_in[i] = pseudo_random(static_cast<int>(i));
    }

    float* d_in = nullptr;
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, count * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), count * sizeof(float),
                          cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    const double bytes = 2.0 * count * sizeof(float);  // read + write

    std::vector<float> h_out(count);
    std::printf("%-20s %10s %12s %10s\n", "kernel", "time", "GB/s", "correct");

    auto run = [&](const char* name,
                   void (*kernel)(const float*, float*, int)) {
        auto launch = [&]() { kernel<<<grid, block>>>(d_in, d_out, n); };
        launch();
        CUDA_CHECK_LAST();
        const float ms = bench_ms(launch, 5, 20);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, count * sizeof(float),
                              cudaMemcpyDeviceToHost));

        bool ok = true;
        for (int i = 0; i < n && ok; ++i) {
            for (int j = 0; j < n; ++j) {
                if (h_out[static_cast<size_t>(i) * n + j] !=
                    h_in[static_cast<size_t>(j) * n + i]) {
                    ok = false;
                    break;
                }
            }
        }
        std::printf("%-20s %8.3f ms %9.1f %10s\n", name, ms,
                    bytes / (ms * 1e-3) / 1e9, ok ? "PASS" : "FAIL");
    };

    run("naive", transpose_naive);
    run("tiled_padded", transpose_tiled);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return EXIT_SUCCESS;
}
