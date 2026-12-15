# CUDA Learning Labs

配合 [langnote/notes/cuda.md](https://github.com/edidada/langnote/blob/master/notes/cuda.md) 学习路线使用的可运行作业集：
把「正确性 → 内存层次 → 性能分析 → 库与 Tensor Core」四个阶段各落成一个小型 kernel，
并用同一种范式验证：`build.sh` 只编译、GitHub Actions 做编译门禁、Colab T4 真机运行并记录结果。

## 目录

| 文件 | 内容 | 对应路线阶段 |
|---|---|---|
| `src/common.cuh` | CUDA 错误检查宏、CUDA events 计时、设备信息（用 `cudaDeviceGetAttribute` 兼容 CUDA 13） | 公共 |
| `src/matmul.cu` | 矩阵乘：naive → shared-memory tiled → padded tiled → cuBLAS 对照，CPU/cuBLAS 对拍 + 计时 | 阶段 1~2 |
| `src/reduce.cu` | 16M floats 归约：单 block → 多 block + 原子加 → warp shuffle + 原子加 | 阶段 1~2 |
| `src/transpose.cu` | 4096×4096 转置：naive（非合并写）→ 32×32 shared-memory tile（合并读写） | 阶段 2 |
| `src/streams.cu` | 4 chunk 向量加：单 stream 串行 copy/kernel/copy vs 4 stream 流水重叠 | 阶段 2 |
| `src/gemm_wmma.cu` | WMMA FP16（FP32 accumulate）最小 Tensor Core GEMM，与 CPU 参考对拍 | 阶段 3 |
| `build.sh` | 编译全部 lab，不运行；`CUDA_ARCH` 默认 `sm_75` | 构建 |
| `run_all.sh` | 在真实 GPU 上依次运行并收集结果到 `build/results.log` | 运行 |
| `.github/workflows/build.yml` | Actions 编译门禁（`nvidia/cuda:12.6.3-devel-ubuntu24.04` 里跑 `bash build.sh`） | CI |
| `docs/colab-run-2026-12-15.md` | 2026-12-15 Colab T4（CUDA 13.0）实测结果与结论 | 记录 |
| `docs/logs/` | 上述实测的原始输出日志 | 证据 |

## 构建与运行

```bash
# 只编译（本地 WSL / CI / Colab 均可，不需要 GPU）
bash build.sh
CUDA_ARCH=sm_86 bash build.sh      # 目标架构可覆盖，默认 sm_75（T4）

# 在真实 GPU 上运行全部 lab，结果写到 build/results.log
bash run_all.sh
bash run_all.sh --no-matmul-2048   # 跳过可选的 2048 矩阵乘
```

单独编译/运行某个 lab 也可以：

```bash
nvcc -O3 -std=c++17 -arch=sm_75 src/matmul.cu -lcublas -o build/matmul && ./build/matmul 1024
nvcc -O3 -std=c++17 -arch=sm_75 src/reduce.cu -o build/reduce && ./build/reduce 16777216
nvcc -O3 -std=c++17 -arch=sm_75 src/transpose.cu -o build/transpose && ./build/transpose 4096
nvcc -O3 -std=c++17 -arch=sm_75 src/streams.cu -o build/streams && ./build/streams
nvcc -O3 -std=c++17 -arch=sm_75 src/gemm_wmma.cu -o build/gemm_wmma && ./build/gemm_wmma 1024
```

> `gemm_wmma.cu` 需要 `sm_70+` 且 `n` 为 32 的倍数；其余 lab 只依赖 CUDA runtime（`matmul` 额外链接 `-lcublas`）。

## 2026-12-15 Colab T4 实测摘要

环境：Tesla T4（`sm_75`，40 SM，14.56 GiB，峰值带宽按属性计算 320.1 GB/s）、驱动 580.82.07、
CUDA 13.0.88、GCC 13.3.0、2 vCPU。5 个 lab 全部编译通过、全部 PASS，`run_all.sh` 6 个用例累计耗时约 9 秒。

| Lab | 关键结果 |
|---|---|
| `matmul` (n=1024) | naive 4.825 ms / tiled 3.391 ms / tiled_padded 4.379 ms / cuBLAS 0.591 ms；cuBLAS 比最好的手写 tile 快 5.74× |
| `matmul` (n=2048) | naive 28.690 ms / tiled 19.107 ms / tiled_padded 23.974 ms / cuBLAS 2.615 ms；cuBLAS 快 7.31× |
| `reduce` (16M floats, 64 MiB) | 单 block 2.198 ms（30.5 GB/s）→ 多 block 原子加 0.244 ms（275.4 GB/s）→ warp shuffle 0.242 ms（277.6 GB/s），达到理论带宽约 87% |
| `transpose` (4096×4096) | naive 1.318 ms（101.9 GB/s）→ tiled_padded 0.676 ms（198.6 GB/s），约 1.95× |
| `streams` (4×16 MiB) | 单 stream 16.899 ms → 4 stream 13.436 ms，1.26×（含 H2D/kernel/D2H 端到端墙钟） |
| `gemm_wmma` (1024, FP16 in / FP32 acc) | 1.568 ms，1.37 TFLOPS，max_rel_err 2.17e-05 PASS |

完整数字与解读见 [docs/colab-run-2026-12-15.md](docs/colab-run-2026-12-15.md)。

## 说明与边界

- 这些 lab 的目标是**教学对照**，不是刷性能：例如 `matmul` 的 `tiled_padded` 在 T4 上反而比 `tiled` 慢
  （当前访存顺序下 shared memory 本来就没有 32-way bank conflict，padding 只增加了占用），文档里如实记录了这一点。
- T4 是 `sm_75`：支持 WMMA FP16，但没有 Ampere 的 TF32/BF16 Tensor Core 与 `cp.async`；不要用 T4 的 FP64 指标下结论。
- Colab 共享 T4 上单次计时有明显抖动（同一份代码多次运行可差 10%~20%），对比时以同一次运行的同一批数据为准。
- 相关 fork 分支 `edidada/study` 上的 CUDA 13 兼容修复（`memoryClockRate` → `cudaDeviceGetAttribute`）见
  langnote 的路线记录；本仓库自身不依赖这些修复。
