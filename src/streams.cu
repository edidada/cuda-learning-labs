// Lab 4: streams, pinned memory and copy/compute overlap.
//
// Adds 4 chunks of 4M floats: first sequentially on the default stream, then
// in parallel streams (per-stream H2D -> kernel -> D2H), and compares wall
// time for the whole operation.
// Build: nvcc -O3 -arch=sm_75 src/streams.cu -o build/streams
// Run:   ./build/streams

#include "common.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

__global__ void vector_add(const float* a, const float* b, float* c, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

float pseudo_random(int i)
{
    unsigned int x = static_cast<unsigned int>(i) * 1664525u + 1013904223u;
    return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
}

template <typename Fn>
double bench_wall_ms(Fn&& fn, int warmups, int iters)
{
    for (int i = 0; i < warmups; ++i) {
        fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(stop - start).count() /
           iters;
}

}  // namespace

int main()
{
    print_device_info();

    constexpr int kChunks = 4;
    constexpr int kChunkElems = 1 << 22;  // 4M floats = 16 MiB per chunk
    constexpr int kTotalElems = kChunks * kChunkElems;
    constexpr int kThreads = 256;
    constexpr int kBlocks = (kChunkElems + kThreads - 1) / kThreads;
    const size_t kChunkBytes =
        static_cast<size_t>(kChunkElems) * sizeof(float);

    std::printf("Vector add: %d floats in %d chunks of %d (%.1f MiB each)\n",
                kTotalElems, kChunks, kChunkElems,
                kChunkBytes / (1024.0 * 1024.0));

    // Pinned host memory lets cudaMemcpyAsync overlap with kernels.
    float* h_a = nullptr;
    float* h_b = nullptr;
    float* h_c = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_a, static_cast<size_t>(kTotalElems) * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_b, static_cast<size_t>(kTotalElems) * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_c, static_cast<size_t>(kTotalElems) * sizeof(float)));
    for (int i = 0; i < kTotalElems; ++i) {
        h_a[i] = pseudo_random(i);
        h_b[i] = pseudo_random(i + kTotalElems);
    }

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, static_cast<size_t>(kTotalElems) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, static_cast<size_t>(kTotalElems) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, static_cast<size_t>(kTotalElems) * sizeof(float)));

    // Sequential: everything on the legacy default stream.
    auto sequential = [&]() {
        for (int c = 0; c < kChunks; ++c) {
            const size_t offset = static_cast<size_t>(c) * kChunkElems;
            CUDA_CHECK(cudaMemcpyAsync(d_a + offset, h_a + offset, kChunkBytes,
                                       cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpyAsync(d_b + offset, h_b + offset, kChunkBytes,
                                       cudaMemcpyHostToDevice));
            vector_add<<<kBlocks, kThreads>>>(d_a + offset, d_b + offset,
                                              d_c + offset, kChunkElems);
            CUDA_CHECK_LAST();
            CUDA_CHECK(cudaMemcpyAsync(h_c + offset, d_c + offset, kChunkBytes,
                                       cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    const double seq_ms = bench_wall_ms(sequential, 2, 10);

    // Streams: one stream per chunk, each owns its own copy + kernel.
    cudaStream_t streams[kChunks];
    for (int c = 0; c < kChunks; ++c) {
        CUDA_CHECK(cudaStreamCreate(&streams[c]));
    }
    auto pipelined = [&]() {
        for (int c = 0; c < kChunks; ++c) {
            const size_t offset = static_cast<size_t>(c) * kChunkElems;
            cudaStream_t s = streams[c];
            CUDA_CHECK(cudaMemcpyAsync(d_a + offset, h_a + offset, kChunkBytes,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_b + offset, h_b + offset, kChunkBytes,
                                       cudaMemcpyHostToDevice, s));
            vector_add<<<kBlocks, kThreads, 0, s>>>(d_a + offset, d_b + offset,
                                                    d_c + offset, kChunkElems);
            CUDA_CHECK_LAST();
            CUDA_CHECK(cudaMemcpyAsync(h_c + offset, d_c + offset, kChunkBytes,
                                       cudaMemcpyDeviceToHost, s));
        }
        for (int c = 0; c < kChunks; ++c) {
            CUDA_CHECK(cudaStreamSynchronize(streams[c]));
        }
    };

    const double pipelined_ms = bench_wall_ms(pipelined, 2, 10);

    bool ok = true;
    for (int i = 0; i < kTotalElems; ++i) {
        const float expected = h_a[i] + h_b[i];
        if (h_c[i] != expected) {
            ok = false;
            break;
        }
    }

    std::printf("\nResults:\n");
    std::printf("  %-24s %9.3f ms\n", "sequential (1 stream)", seq_ms);
    std::printf("  %-24s %9.3f ms\n", "pipelined (4 streams)",
                pipelined_ms);
    std::printf("  speedup: %.2fx\n", seq_ms / pipelined_ms);
    std::printf("  correctness: %s\n", ok ? "PASS" : "FAIL");

    for (int c = 0; c < kChunks; ++c) {
        CUDA_CHECK(cudaStreamDestroy(streams[c]));
    }
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFreeHost(h_a));
    CUDA_CHECK(cudaFreeHost(h_b));
    CUDA_CHECK(cudaFreeHost(h_c));
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
