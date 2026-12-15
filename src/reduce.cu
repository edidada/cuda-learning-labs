// Lab 2: parallel reduction, the classic "sum 16M floats" exercise.
//
// Stage 1-2 of the roadmap: block-level cooperation, shared memory, warp
// primitives, atomics, and the memory-bound bandwidth ceiling.
// Build: nvcc -O3 -arch=sm_75 src/reduce.cu -o build/reduce
// Run:   ./build/reduce [n]        (default n = 16777216)

#include "common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int BLOCK = 256;

// Sequential-addressing reduction inside a single block: correct, slow, and
// only usable for small n (a single block cannot fill the GPU).
__global__ void reduce_single_block(const float* x, float* out, int n)
{
    __shared__ float s[BLOCK];
    const int tid = threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < n; i += BLOCK) {
        sum += x[i];
    }
    s[tid] = sum;
    __syncthreads();

    for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s[tid] += s[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[0] = s[0];
    }
}

// Grid-stride partial sums, then one atomicAdd per block.
__global__ void reduce_multi_block_atomic(const float* x, float* out, int n)
{
    __shared__ float s[BLOCK];
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        sum += x[i];
    }
    s[tid] = sum;
    __syncthreads();

    for (int step = BLOCK / 2; step > 0; step >>= 1) {
        if (tid < step) {
            s[tid] += s[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(out, s[0]);
    }
}

// Warp shuffle instead of shared memory for the first five reduction steps,
// then one atomicAdd per block. This is the "modern" textbook version.
__global__ void reduce_warp_shuffle(const float* x, float* out, int n)
{
    __shared__ float warp_sums[BLOCK / 32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int stride = gridDim.x * blockDim.x;

    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        sum += x[i];
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        warp_sums[warp] = sum;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < BLOCK / 32) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (lane == 0) {
            atomicAdd(out, v);
        }
    }
}

float pseudo_random(int i)
{
    unsigned int x = static_cast<unsigned int>(i) * 1664525u + 1013904223u;
    return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);  // [0, 1)
}

void report(const char* name, float ms, double got, double ref, int n)
{
    const double bytes = static_cast<double>(n) * sizeof(float);
    const double bandwidth = bytes / (ms * 1e-3) / 1e9;
    const double rel_err = std::fabs(got - ref) / std::fmax(1.0, std::fabs(ref));
    std::printf("  %-22s %8.3f ms %9.2f GB/s sum=%.3f rel_err=%.2e %s\n", name,
                ms, bandwidth, got, rel_err, rel_err <= 1e-4 ? "PASS" : "FAIL");
}

}  // namespace

int main(int argc, char** argv)
{
    const int n = argc > 1 ? std::atoi(argv[1]) : (1 << 24);
    if (n <= 0) {
        std::fprintf(stderr, "n must be positive\n");
        return EXIT_FAILURE;
    }

    print_device_info();
    std::printf("Reducing %d floats (%.1f MiB)\n\n", n,
                static_cast<double>(n) * sizeof(float) / (1024.0 * 1024.0));

    std::vector<float> h_x(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        h_x[i] = pseudo_random(i) * 0.5f;
    }

    double ref_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        ref_sum += h_x[i];
    }

    float* d_x = nullptr;
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(n) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), static_cast<size_t>(n) * sizeof(float),
                          cudaMemcpyHostToDevice));

    const int blocks_for_atomic =
        std::min((n + BLOCK - 1) / BLOCK, 4096);

    std::printf("Reference (CPU double): %.3f\n", ref_sum);
    std::printf("%-24s %11s %12s\n", "kernel", "time", "bandwidth");

    // Single block: only useful to show why one block cannot saturate a GPU.
    {
        auto launch = [&]() {
            reduce_single_block<<<1, BLOCK>>>(d_x, d_out, n);
        };
        float ms = bench_ms(launch, 3, 10);
        float got = 0.0f;
        CUDA_CHECK(cudaMemcpy(&got, d_out, sizeof(float),
                              cudaMemcpyDeviceToHost));
        report("single_block", ms, got, ref_sum, n);
    }

    {
        auto launch = [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(float)));
            reduce_multi_block_atomic<<<blocks_for_atomic, BLOCK>>>(d_x, d_out,
                                                                   n);
        };
        float ms = bench_ms(launch, 3, 20);
        float got = 0.0f;
        CUDA_CHECK(cudaMemcpy(&got, d_out, sizeof(float),
                              cudaMemcpyDeviceToHost));
        report("multi_block_atomic", ms, got, ref_sum, n);
    }

    {
        auto launch = [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(float)));
            reduce_warp_shuffle<<<blocks_for_atomic, BLOCK>>>(d_x, d_out, n);
        };
        float ms = bench_ms(launch, 3, 20);
        float got = 0.0f;
        CUDA_CHECK(cudaMemcpy(&got, d_out, sizeof(float),
                              cudaMemcpyDeviceToHost));
        report("warp_shuffle", ms, got, ref_sum, n);
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_out));
    return EXIT_SUCCESS;
}
