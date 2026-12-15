// Lab 5: a first Tensor Core GEMM with the WMMA API (FP16 inputs, FP32
// accumulate). Each warp computes one 16x16 output tile with 16x16x16 MMA.
//
// T4 (sm_75) supports WMMA FP16; it does NOT support BF16/TF32. The kernel is
// intentionally minimal (no shared-memory staging, no double buffering) so it
// can be compared against the hand-written tiled kernels in matmul.cu.
// Build: nvcc -O3 -arch=sm_75 src/gemm_wmma.cu -o build/gemm_wmma
// Run:   ./build/gemm_wmma [n]      (default n = 1024, multiple of 32)

#include "common.cuh"

#include <cuda_fp16.h>
#include <mma.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

// blockDim = (32, 4): 4 warps, arranged as a 2x2 grid of 16x16 tiles, so each
// block covers a 32x32 output tile. gridDim = (n/32, n/32).
__global__ void wmma_gemm(const __half* A, const __half* B, float* C, int n)
{
    using namespace nvcuda;

    const int warp_id = threadIdx.y;
    const int warp_row = warp_id / 2;
    const int warp_col = warp_id % 2;
    const int row_tile = blockIdx.y * 2 + warp_row;
    const int col_tile = blockIdx.x * 2 + warp_col;

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half,
                   wmma::row_major>
        a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half,
                   wmma::row_major>
        b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < n; k += WMMA_K) {
        wmma::load_matrix_sync(
            a_frag,
            A + static_cast<size_t>(row_tile * WMMA_M) * n + k,
            n);
        wmma::load_matrix_sync(
            b_frag,
            B + static_cast<size_t>(k) * n + col_tile * WMMA_N,
            n);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    wmma::store_matrix_sync(
        C + static_cast<size_t>(row_tile * WMMA_M) * n + col_tile * WMMA_N,
        c_frag, n, wmma::mem_row_major);
}

float pseudo_random(int i)
{
    unsigned int x = static_cast<unsigned int>(i) * 1664525u + 1013904223u;
    return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
}

}  // namespace

int main(int argc, char** argv)
{
    const int n = argc > 1 ? std::atoi(argv[1]) : 1024;
    if (n <= 0 || n % 32 != 0) {
        std::fprintf(stderr, "n must be a positive multiple of 32\n");
        return EXIT_FAILURE;
    }

    print_device_info();
    const size_t count = static_cast<size_t>(n) * n;
    std::printf("WMMA FP16 GEMM: %d x %d (16x16x16 tiles, FP32 accumulate)\n\n",
                n, n);

    std::vector<float> h_a_f32(count);
    std::vector<float> h_b_f32(count);
    std::vector<__half> h_a(count);
    std::vector<__half> h_b(count);
    for (size_t i = 0; i < count; ++i) {
        h_a_f32[i] = pseudo_random(static_cast<int>(i));
        h_b_f32[i] = pseudo_random(static_cast<int>(i + count));
        h_a[i] = __float2half(h_a_f32[i]);
        h_b[i] = __float2half(h_b_f32[i]);
    }

    // CPU reference from the FP16-rounded inputs (so only accumulation order
    // and rounding differ).
    std::vector<float> h_ref(count, 0.0f);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            const float a = __half2float(h_a[static_cast<size_t>(i) * n + k]);
            for (int j = 0; j < n; ++j) {
                const float b =
                    __half2float(h_b[static_cast<size_t>(k) * n + j]);
                h_ref[static_cast<size_t>(i) * n + j] += a * b;
            }
        }
    }

    __half* d_a = nullptr;
    __half* d_b = nullptr;
    float* d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, count * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_b, count * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_c, count * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), count * sizeof(__half),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), count * sizeof(__half),
                          cudaMemcpyHostToDevice));

    const dim3 block(32, 4);
    const dim3 grid(n / 32, n / 32);
    auto launch = [&]() { wmma_gemm<<<grid, block>>>(d_a, d_b, d_c, n); };
    launch();
    CUDA_CHECK_LAST();
    const float ms = bench_ms(launch, 5, 20);

    std::vector<float> h_c(count);
    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, count * sizeof(float),
                          cudaMemcpyDeviceToHost));

    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double diff =
            std::fabs(static_cast<double>(h_c[i]) - h_ref[i]);
        const double denom =
            std::fmax(1.0, std::fabs(static_cast<double>(h_ref[i])));
        max_abs_err = std::fmax(max_abs_err, diff);
        max_rel_err = std::fmax(max_rel_err, diff / denom);
    }

    const double tflops = 2.0 * n * n * n / (ms * 1e-3) / 1e12;
    std::printf("  latency:      %.3f ms\n", ms);
    std::printf("  throughput:   %.2f TFLOPS (FP16 inputs, FP32 accumulate)\n",
                tflops);
    std::printf("  max_abs_err:  %.3e\n", max_abs_err);
    std::printf("  max_rel_err:  %.3e -> %s\n", max_rel_err,
                max_rel_err <= 1e-2 ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return max_rel_err <= 1e-2 ? EXIT_SUCCESS : EXIT_FAILURE;
}
