// Lab 1: matrix multiplication from naive to shared-memory tiling, plus cuBLAS.
//
// Stage 1-2 of the roadmap (correctness -> memory hierarchy -> performance).
// Build: nvcc -O3 -arch=sm_75 src/matmul.cu -lcublas -o build/matmul
// Run:   ./build/matmul [n]        (default n = 1024)

#include "common.cuh"

#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int TILE = 32;

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

__global__ void matmul_naive(const float* A, const float* B, float* C, int n)
{
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) {
        return;
    }

    float acc = 0.0f;
    for (int k = 0; k < n; ++k) {
        acc += A[row * n + k] * B[k * n + col];
    }
    C[row * n + col] = acc;
}

// TILE x TILE tile kept in shared memory. Every block loads one tile of A and
// one tile of B, so each element of A/B is read from global memory n/TILE
// times instead of n times.
__global__ void matmul_tiled(const float* A, const float* B, float* C, int n)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    const int num_tiles = (n + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * TILE + tx;
        const int b_row = t * TILE + ty;

        As[ty][tx] = (row < n && a_col < n) ? A[row * n + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < n && col < n) ? B[b_row * n + col] : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < n && col < n) {
        C[row * n + col] = acc;
    }
}

// Same as matmul_tiled but with one extra column of padding. Bs[k][tx] is then
// read with a non-power-of-two stride, which removes the 32-way bank conflicts
// of the unpadded version.
__global__ void matmul_tiled_padded(const float* A, const float* B, float* C,
                                    int n)
{
    __shared__ float As[TILE][TILE + 1];
    __shared__ float Bs[TILE][TILE + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    const int num_tiles = (n + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * TILE + tx;
        const int b_row = t * TILE + ty;

        As[ty][tx] = (row < n && a_col < n) ? A[row * n + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < n && col < n) ? B[b_row * n + col] : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < n && col < n) {
        C[row * n + col] = acc;
    }
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

float pseudo_random(int i)
{
    unsigned int x = static_cast<unsigned int>(i) * 1664525u + 1013904223u;
    return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);  // [0, 1)
}

std::vector<float> make_matrix(int n, int seed_offset)
{
    std::vector<float> m(static_cast<size_t>(n) * n);
    for (int i = 0; i < n * n; ++i) {
        m[i] = pseudo_random(i + seed_offset);
    }
    return m;
}

void cpu_matmul(const std::vector<float>& A, const std::vector<float>& B,
                std::vector<float>& C, int n)
{
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            const float a = A[static_cast<size_t>(i) * n + k];
            for (int j = 0; j < n; ++j) {
                C[static_cast<size_t>(i) * n + j] +=
                    a * B[static_cast<size_t>(k) * n + j];
            }
        }
    }
}

void compare(const char* name, const float* got, const float* ref, int n,
             float rel_tol)
{
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    for (int i = 0; i < n * n; ++i) {
        const double diff = std::fabs(static_cast<double>(got[i]) - ref[i]);
        const double denom = std::fmax(1.0, std::fabs(static_cast<double>(ref[i])));
        max_abs_err = std::fmax(max_abs_err, diff);
        max_rel_err = std::fmax(max_rel_err, diff / denom);
    }
    std::printf("  %-22s max_abs_err=%.3e max_rel_err=%.3e -> %s\n", name,
                max_abs_err, max_rel_err,
                max_rel_err <= rel_tol ? "PASS" : "FAIL");
}

struct Row {
    const char* name;
    float ms;
};

}  // namespace

int main(int argc, char** argv)
{
    const int n = argc > 1 ? std::atoi(argv[1]) : 1024;
    if (n <= 0) {
        std::fprintf(stderr, "n must be positive\n");
        return EXIT_FAILURE;
    }

    print_device_info();
    std::printf("Matrix size: %d x %d (%.1f MiB per matrix)\n", n, n,
                static_cast<double>(n) * n * sizeof(float) /
                    (1024.0 * 1024.0));

    const size_t count = static_cast<size_t>(n) * n;
    const std::vector<float> h_a = make_matrix(n, 0);
    const std::vector<float> h_b = make_matrix(n, n * n);
    std::vector<float> h_c(count, 0.0f);

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    float* d_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, count * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), count * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), count * sizeof(float),
                          cudaMemcpyHostToDevice));

    // cuBLAS is the reference and the baseline: row-major A*B is column-major
    // B*A, so swap the operands and keep the row-major leading dimension n.
    cublasHandle_t handle;
    cublasCreate(&handle);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    auto cublas_call = [&]() {
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, d_b, n,
                    d_a, n, &beta, d_ref, n);
    };
    cublas_call();
    CUDA_CHECK(cudaGetLastError());
    const float cublas_ms = bench_ms(cublas_call, 5, n <= 1024 ? 20 : 5);

    // Cross-check cuBLAS against a CPU reference once, so the GPU-based
    // comparison below is trustworthy.
    if (n <= 512) {
        std::vector<float> h_ref(count, 0.0f);
        cpu_matmul(h_a, h_b, h_ref, n);
        CUDA_CHECK(cudaMemcpy(h_c.data(), d_ref, count * sizeof(float),
                              cudaMemcpyDeviceToHost));
        std::printf("\nCorrectness (vs CPU):\n");
        compare("cublas", h_c.data(), h_ref.data(), n, 1e-3f);
    }

    std::printf("\nPerformance (n = %d):\n", n);
    std::printf("  %-22s %9s %12s\n", "kernel", "ms", "GFLOP/s");

    dim3 block(TILE, TILE);
    dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    const double flops = 2.0 * n * n * n;

    std::vector<Row> rows;

    auto run_kernel = [&](const char* name,
                          void (*kernel)(const float*, const float*, float*,
                                         int),
                          int iters) {
        auto launch = [&]() { kernel<<<grid, block>>>(d_a, d_b, d_c, n); };
        launch();
        CUDA_CHECK_LAST();
        const float ms = bench_ms(launch, 5, iters);
        std::printf("  %-22s %9.3f %12.1f\n", name, ms,
                    flops / (ms * 1e-3) / 1e9);
        rows.push_back({name, ms});
    };

    const int iters = n <= 1024 ? 10 : 3;
    run_kernel("naive", matmul_naive, iters);
    run_kernel("tiled", matmul_tiled, iters);
    run_kernel("tiled_padded", matmul_tiled_padded, iters);

    std::printf("  %-22s %9.3f %12.1f\n", "cublas", cublas_ms,
                flops / (cublas_ms * 1e-3) / 1e9);

    // Compare every kernel against cuBLAS.
    std::printf("\nCorrectness (vs cuBLAS):\n");
    std::vector<float> h_ref(count, 0.0f);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, count * sizeof(float),
                          cudaMemcpyDeviceToHost));

    auto check_kernel = [&](const char* name,
                            void (*kernel)(const float*, const float*, float*,
                                           int)) {
        kernel<<<grid, block>>>(d_a, d_b, d_c, n);
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, count * sizeof(float),
                              cudaMemcpyDeviceToHost));
        compare(name, h_c.data(), h_ref.data(), n, 1e-3f);
    };
    check_kernel("naive", matmul_naive);
    check_kernel("tiled", matmul_tiled);
    check_kernel("tiled_padded", matmul_tiled_padded);

    float best_custom_ms = rows[0].ms;
    const char* best_custom_name = rows[0].name;
    for (const Row& row : rows) {
        if (row.ms < best_custom_ms) {
            best_custom_ms = row.ms;
            best_custom_name = row.name;
        }
    }
    std::printf("\nBest custom kernel (%s): %.3f ms vs cuBLAS %.3f ms "
                "(cuBLAS %.2fx faster)\n",
                best_custom_name, best_custom_ms, cublas_ms,
                best_custom_ms / cublas_ms);

    cublasDestroy(handle);
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFree(d_ref));
    return EXIT_SUCCESS;
}
