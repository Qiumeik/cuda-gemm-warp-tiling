# CUDA GEMM Warp Tiling and Shared-Memory Padding

A hands-on FP32 GEMM study on an NVIDIA Tesla T4. This project investigates warp-level work mapping, register reuse and shared-memory bank conflicts by comparing V6 and V6-Pad4. Both kernels compute row-major C = A × B for square matrices.

## Implementation

| Parameter | V6 | V6-Pad4 |
|---|---:|---:|
| Block output tile (rows × columns) | 128 × 128 | 128 × 128 |
| K tile depth | 16 | 16 |
| Threads per block | 128 | 128 |
| Warps per block | 4 | 4 |
| Warp output tile | 64 × 64 | 64 × 64 |
| Output values per thread | 128 | 128 |
| Transposed A shared-memory layout | 16 × 128 | 16 × 132 |
| Nominal shared memory per block (bytes) | 16,384 | 16,640 |

Each warp covers a 64 × 64 region through four 64 × 16 subtiles. Each lane owns four 8 × 4 output regions. At a fixed K position, 8 A values and 16 B values support 128 multiply-add operations. The theoretical ratio is 128/24 = 5.33 FMA operations per input operand loaded by a thread. The earlier 8 × 8 thread tile uses 64/16 = 4, giving a theoretical improvement of 33.3% in operand reuse.

## Bank mapping and padding

For a 32-bank shared-memory layout with 4-byte floats, a word offset maps to `offset % 32`. In the scalar transposed-A store, the first four lanes target the following locations.

| Lane | Shared address | Bank, stride 128 | Bank, stride 132 |
|---|---|---:|---:|
| 0 | As[0][0] | 0 | 0 |
| 1 | As[4][0] | 0 | 16 |
| 2 | As[8][0] | 0 | 0 |
| 3 | As[12][0] | 0 | 16 |

Padding A by four floats changes this scalar store pattern from four-way to two-way conflicts while keeping each row stride divisible by 16 bytes for vectorized `float4` loads. The source selects padding at compile time through `AS_PADDING`.

## Build and reproduce

For Tesla T4 (SM 7.5) in a CUDA-enabled Linux or Colab environment:

```sh
nvcc -O3 -lineinfo -arch=sm_75 gemm_v6.cu -o gemm_v6
nvcc -O3 -lineinfo -arch=sm_75 -DAS_PADDING=4 gemm_v6.cu -o gemm_v6_pad4
./gemm_v6 4096
./gemm_v6_pad4 4096
```

The executable accepts square sizes that are positive multiples of 128, up to 16384. The benchmark initializes integer-valued FP32 inputs, compares 64 sampled output positions with CPU dot products, and reports the median of five CUDA Event measurements following a warm-up. A third argument selects a single profiling launch.

To compare repeated runs at each size, alternate baseline/padded execution order across three rounds and use the median of the three reported durations.

```sh
ncu --set full --launch-count 1 -o gemm_v6_details ./gemm_v6 4096 profile
ncu --set full --launch-count 1 -o gemm_v6_pad4_details ./gemm_v6_pad4 4096 profile
```

For direct comparison of shared-memory counters, run the following command for each executable and matrix size:

```sh
ncu --launch-count 1 --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum,launch__registers_per_thread ./gemm_v6 4096 profile
```

## Recorded Tesla T4 results

The following are the observed Colab measurements using separate baseline and padded builds. The 4096 result is from the initial comparison, and the other sizes are from the subsequent scale experiment. Both variants passed the sampled CPU reference checks.

| Matrix size (M = N = K) | V6 (ms) | V6-Pad4 (ms) | Runtime reduction |
|---|---:|---:|---:|
| 4,096 | 27.826 | 27.203 | 2.24% |
| 8,192 | 229.116 | 222.885 | 2.72% |
| 12,288 | 856.220 | 838.277 | 2.10% |
| 16,384 | 2,086.558 | 2,097.149 | -0.51% |

### Nsight Compute shared-memory counters

| Size | Metric | V6 | V6-Pad4 |
|---|---|---:|---:|
| 4,096 | Shared load bank conflicts | 0 | 158,434 |
| 4,096 | Shared store bank conflicts | 50,331,648 | 23,246,769 |
| 4,096 | Shared load wavefronts | 335,544,320 | 335,702,754 |
| 4,096 | Shared store wavefronts | 83,886,080 | 56,801,201 |
| 16,384 | Shared load bank conflicts | 0 | 2,715,591 |
| 16,384 | Shared store bank conflicts | 3,221,225,472 | 1,512,122,499 |
| 16,384 | Shared load wavefronts | 21,474,836,480 | 21,477,552,071 |
| 16,384 | Shared store wavefronts | 5,368,709,120 | 3,659,606,147 |

Padding reduced shared store bank conflicts by 53.81% at 4096 and 53.06% at 16384. The corresponding shared-store wavefront reductions were 32.29% and 31.83%. A small number of shared-load conflicts appeared in the padded variant.

### Additional 4096 profiling observations

| Metric | V6 | V6-Pad4 |
|---|---:|---:|
| Compute (SM) throughput | 82.92% | 85.00% |
| Registers per thread | 238 | 246 |
| Warp cycles per issued instruction | 4.31 | 4.20 |
| Eligible warps per scheduler | 0.74 | 0.77 |
| Active warps per scheduler | 1.96 | 1.96 |

The profiler runs used different section sets. CUDA Event results provide the main runtime comparison. At 16384, the median gap was smaller than the observed run-to-run variability, so the experiment does not establish a slowdown or a reliable speedup at that size. Reduced bank conflicts alone cannot establish the dominant end-to-end bottleneck.

The repository source packages the two measured layouts into one compile-time configuration; this packaged file has not been compiled or benchmarked locally. The measurements above came from the separate Colab builds.

## Learning reference

- CUDA course examples and Warp Tiling implementation reference: https://gitee.com/hellofss/cuda_code
