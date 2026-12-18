#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifndef AS_PADDING
#define AS_PADDING 0
#endif

static_assert(AS_PADDING == 0 || AS_PADDING == 4,
              "Use 0 or 4 for the measured configurations");

#define CHECK(x) do { \
    if ((x) != cudaSuccess) exit(1); \
} while(0)

#define V4(x) (reinterpret_cast<float4*>(&(x))[0])
#define CV4(x) (reinterpret_cast<const float4*>(&(x))[0])

__global__ void sgemm_v6(
    const float* A, const float* B, float* C, int N)
{
    constexpr int BM = 128, BN = 128, BK = 16;
    constexpr int WM = 64, WN = 64;
    constexpr int TM = 8, TN = 4;

    int tid = threadIdx.x;
    int warp = tid / 32;
    int lane = tid % 32;
    int warpRow = warp / 2;
    int warpCol = warp % 2;
    int threadRow = lane / 4;
    int threadCol = lane % 4;
    int row0 = blockIdx.y * BM;
    int col0 = blockIdx.x * BN;

    __shared__ __align__(16) float As[BK][BM + AS_PADDING];
    __shared__ __align__(16) float Bs[BK][BN];
    __align__(16) float regM[8];
    __align__(16) float regN[16];
    __align__(16) float accum[8][16] = {};

    for (int k = 0; k < N; k += BK) {
        // Cooperatively load A and transpose it into shared memory.
        for (int r = tid / 4; r < BM; r += 32) {
            int c = (tid % 4) * 4;
            float4 v = CV4(A[(row0 + r) * N + k + c]);
            As[c][r] = v.x;
            As[c + 1][r] = v.y;
            As[c + 2][r] = v.z;
            As[c + 3][r] = v.w;
        }

        // B retains its row-major layout.
        for (int r = tid / 32; r < BK; r += 4) {
            int c = (tid % 32) * 4;
            V4(Bs[r][c]) = CV4(B[(k + r) * N + col0 + c]);
        }
        __syncthreads();

        #pragma unroll
        for (int d = 0; d < BK; ++d) {
            int ar = warpRow * WM + threadRow * TM;
            #pragma unroll
            for (int m = 0; m < 8; m += 4)
                V4(regM[m]) = V4(As[d][ar + m]);

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int bc = warpCol * WN + s * 16 + threadCol * TN;
                V4(regN[s * 4]) = V4(Bs[d][bc]);
            }

            #pragma unroll
            for (int m = 0; m < 8; ++m)
                #pragma unroll
                for (int n = 0; n < 16; ++n)
                    accum[m][n] += regM[m] * regN[n];
        }
        __syncthreads();
    }

    // Each lane writes four disjoint 8 x 4 output regions.
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        int row = row0 + warpRow * WM + threadRow * TM + m;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int col = col0 + warpCol * WN + s * 16 + threadCol * TN;
            V4(C[row * N + col]) = V4(accum[m][s * 4]);
        }
    }
}

int main(int argc, char** argv)
{
    int N = argc > 1 ? atoi(argv[1]) : 4096;
    bool profile = argc > 2;
    if (N <= 0 || N % 128 != 0 || N > 16384) {
        std::fprintf(stderr, "Choose a positive multiple of 128 up to 16384.\n");
        return 1;
    }

    size_t bytes = size_t(N) * N * sizeof(float);
    float *A, *B, *C;
    CHECK(cudaMalloc(&A, bytes));
    CHECK(cudaMalloc(&B, bytes));
    CHECK(cudaMalloc(&C, bytes));

    std::vector<float> hA(size_t(N) * N);
    std::vector<float> hB(size_t(N) * N);
    for (size_t i = 0; i < hA.size(); ++i) {
        hA[i] = int(i % 7) - 3;
        hB[i] = int(i % 5) - 2;
    }
    CHECK(cudaMemcpy(A, hA.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(B, hB.data(), bytes, cudaMemcpyHostToDevice));

    dim3 grid(N / 128, N / 128);
    if (profile) {
        sgemm_v6<<<grid, 128>>>(A, B, C, N);
        CHECK(cudaDeviceSynchronize());
    } else {
        sgemm_v6<<<grid, 128>>>(A, B, C, N);
        CHECK(cudaDeviceSynchronize());

        // Match the 64-position CPU reference check used in Colab.
        for (int t = 0; t < 64; ++t) {
            int r = (t * 131) % N;
            int c = (t * 137) % N;
            float expected = 0;
            for (int k = 0; k < N; ++k)
                expected += hA[size_t(r) * N + k] * hB[size_t(k) * N + c];
            float actual;
            CHECK(cudaMemcpy(&actual, C + size_t(r) * N + c,
                             sizeof(float), cudaMemcpyDeviceToHost));
            if (actual != expected) {
                std::fprintf(stderr, "Correctness check failed at (%d,%d)\n", r, c);
                return 1;
            }
        }
        std::printf("V6-Pad%d sampled correctness check passed\n", AS_PADDING);

        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        std::vector<float> times;

        for (int i = 0; i < 5; ++i) {
            CHECK(cudaEventRecord(start));
            sgemm_v6<<<grid, 128>>>(A, B, C, N);
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        float ms = times[2];
        std::printf("%d^3 | V6-Pad%d | %.3f ms | %.3f TFLOP/s\n",
                    N, AS_PADDING, ms, 2.0 * N * N * N / (ms * 1e9));
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    return 0;
}
