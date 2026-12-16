#pragma once
#include "cuda_support.hpp"
#ifndef LAB3_ENABLE_WMMA
#define LAB3_ENABLE_WMMA 0
#endif

// STUDENT FILE. Implement the three mandatory stages here.
// A(m,k), B(k,n), C(m,n): contiguous COLUMN-MAJOR arrays.
// Required result: C = alpha*A*B + beta*C_initial.
// A,B must not be modified. beta==0: do not read old C (it may contain NaN).
// Preserve vector sizes, function names, argument order and return types.
// LaunchConfig was added to expose tile and per-thread output size to experiments.
// Launch kernels in CUDA default stream; the runner measures that stream.
// Do NOT call cuBLAS, Thrust GEMM, CUB or another ready GEMM in these functions.
// thrust::device_vector and raw_pointer_cast may be used for storage/pointers.
// After enqueueing your kernels, check cudaGetLastError() and return CUBLAS_STATUS_SUCCESS.
// Do not add a device synchronize in these wrappers; the caller synchronizes.
// Helper kernels can be defined above the relevant function or in an included local header.

namespace student {
// Параметры передаются ядру по значению. Входные буферы доступны только для чтения.
struct Gemm {
    const float *a, *b;
    float* c;
    int m, n, k;
    float alpha, beta;

    __device__ void store(int row, int col, float sum) const {
        const size_t pos = size_t(col) * m + row;
        // При beta=0 исходный C может содержать NaN.
        c[pos] = beta == 0.f ? alpha * sum : alpha * sum + beta * c[pos];
    }
};

static __global__ void naive_kernel(Gemm g) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= g.m || col >= g.n) return;

    float sum = 0.f;
    for (int q = 0; q < g.k; ++q)
        sum += g.a[size_t(q) * g.m + row] * g.b[size_t(col) * g.k + q];
    g.store(row, col, sum);
}

// При RM=RN=1 получаем обычный tiled GEMM. Размер результата блока всегда T×T.
template<int T, int RM, int RN>
__global__ void tile_kernel(Gemm g) {
    constexpr int SX = T / RM, SY = T / RN;
    const int x = threadIdx.x, y = threadIdx.y;
    const int row0 = blockIdx.x * T, col0 = blockIdx.y * T;
    __shared__ float as[T][T], bs[T][T];  // [столбец][строка]
    float sums[RN][RM] = {};

    for (int base = 0; base < g.k; base += T) {
        // Все потоки участвуют в загрузке, в том числе на краях матрицы.
        // Соседние x читают соседние строки одного столбца.
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                const int u = x + i * SX, v = y + j * SY;
                as[v][u] = row0 + u < g.m && base + v < g.k
                    ? g.a[size_t(base + v) * g.m + row0 + u] : 0.f;
                bs[v][u] = base + u < g.k && col0 + v < g.n
                    ? g.b[size_t(col0 + v) * g.k + base + u] : 0.f;
            }
        }
        __syncthreads();  // Обе плитки заполнены.
        #pragma unroll
        for (int q = 0; q < T; ++q) {
            float av[RM];
            #pragma unroll
            for (int i = 0; i < RM; ++i) av[i] = as[q][x + i * SX];
            #pragma unroll
            for (int j = 0; j < RN; ++j) {
                const float bv = bs[y + j * SY][q];
                #pragma unroll
                for (int i = 0; i < RM; ++i) sums[j][i] += av[i] * bv;
            }
        }
        __syncthreads();  // Никто не перезапишет данные до завершения чтения.
    }
    #pragma unroll
    for (int j = 0; j < RN; ++j) {
        #pragma unroll
        for (int i = 0; i < RM; ++i) {
            const int row = row0 + x + i * SX, col = col0 + y + j * SY;
            if (row < g.m && col < g.n) g.store(row, col, sums[j][i]);
        }
    }
}

enum class Mode { naive, tiled, registers };

// Значения из LaunchConfig выбирают специализацию с известным размером массива сумм.
template<int T, int RM>
inline void launch_columns(Gemm g, dim3 grid, int rn) {
    switch (rn) {
        case 1: tile_kernel<T, RM, 1><<<grid, dim3(T/RM, T)>>>(g); break;
        case 2: tile_kernel<T, RM, 2><<<grid, dim3(T/RM, T/2)>>>(g); break;
        case 4: tile_kernel<T, RM, 4><<<grid, dim3(T/RM, T/4)>>>(g); break;
    }
}

template<int T>
inline void launch_rows(Gemm g, dim3 grid, int rm, int rn) {
    switch (rm) {
        case 1: launch_columns<T, 1>(g, grid, rn); break;
        case 2: launch_columns<T, 2>(g, grid, rn); break;
        case 4: launch_columns<T, 4>(g, grid, rn); break;
    }
}

inline cublasStatus_t launch(Mode mode, lab3::DeviceVector& A, lab3::DeviceVector& B,
                             lab3::DeviceVector& C, int m, int n, int k, float alpha,
                             float beta, const lab3::LaunchConfig& cfg) {
    lab3::validate(cfg);
    Gemm g{lab3::ptr(A), lab3::ptr(B), lab3::ptr(C), m, n, k, alpha, beta};
    const int t = cfg.tile;
    const dim3 grid(1 + (m - 1) / t, 1 + (n - 1) / t);
    if (mode == Mode::naive) {
        naive_kernel<<<grid, dim3(t, t)>>>(g);
    } else {
        const int rm = mode == Mode::tiled ? 1 : cfg.reg_m;
        const int rn = mode == Mode::tiled ? 1 : cfg.reg_n;
        switch (t) {
            case 8:  launch_rows<8>(g, grid, rm, rn); break;
            case 16: launch_rows<16>(g, grid, rm, rn); break;
            case 32: launch_rows<32>(g, grid, rm, rn); break;
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return CUBLAS_STATUS_SUCCESS;
}
}  // namespace student

// One thread computes one C element; read A,B from global memory.
inline cublasStatus_t RunGPUImplNaive(
    thrust::device_vector<float>& A, thrust::device_vector<float>& B,
    thrust::device_vector<float>& C, int m, int n, int k,
    float alpha, float beta, const lab3::LaunchConfig& launch = {})
{
    return student::launch(student::Mode::naive, A, B, C, m, n, k, alpha, beta, launch);
}
// Cooperatively load two tiles, synchronize, accumulate and handle boundary tiles.
inline cublasStatus_t RunGPUImplLDS(
    thrust::device_vector<float>& A, thrust::device_vector<float>& B,
    thrust::device_vector<float>& C, int m, int n, int k,
    float alpha, float beta, const lab3::LaunchConfig& launch = {})
{
    return student::launch(student::Mode::tiled, A, B, C, m, n, k, alpha, beta, launch);
}
// One thread accumulates reg_m x reg_n outputs in registers, reusing tiled inputs.
inline cublasStatus_t RunGPUImplRegisters(
    thrust::device_vector<float>& A, thrust::device_vector<float>& B,
    thrust::device_vector<float>& C, int m, int n, int k,
    float alpha, float beta, const lab3::LaunchConfig& launch = {})
{
    return student::launch(student::Mode::registers, A, B, C, m, n, k, alpha, beta, launch);
}

#if LAB3_ENABLE_WMMA
// OPTIONAL (*): FP16 inputs + FP32 accumulation, WMMA; see task/TASK.md.
inline cublasStatus_t RunGPUImplTensorCore(
    thrust::device_vector<float>& A, thrust::device_vector<float>& B,
    thrust::device_vector<float>& C, int m, int n, int k,
    float alpha, float beta, const lab3::LaunchConfig& launch = {})
{
    (void)A; (void)B; (void)C; (void)m; (void)n; (void)k;
    (void)alpha; (void)beta; (void)launch;
    throw std::logic_error("TODO: implement RunGPUImplTensorCore in gtest/matmul.h");
}

#endif
