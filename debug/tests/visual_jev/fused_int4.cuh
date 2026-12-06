// Experimental WMMA kernel used to compare direct INT4 GEMM against weight caching.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

namespace visualjev {
namespace wmma = nvcuda::wmma;

template <typename T>
__device__ inline float activationFloat(T value) { return static_cast<float>(value); }
template <>
__device__ inline float activationFloat<half>(half value) { return __half2float(value); }

template <typename T>
__device__ inline T outputValue(float value) { return static_cast<T>(value); }
template <>
__device__ inline half outputValue<half>(float value) { return __float2half_rn(value); }

__device__ inline half unpackWeight(const unsigned char* packed, const float* scales,
                                     int k, int n, int K, int block) {
    const int blocks = (K + block - 1) / block;
    const int group = n * blocks + k / block;
    const int offset = group * (block / 2) + (k % block) / 2;
    const int value = ((packed[offset] >> (4 * (k & 1))) & 15) - 8;
    return __float2half_rn(value * scales[group]);
}

// A 64x64 output tile: weights are unpacked into shared memory only for the
// current K tile. No full FP16 copy of a layer's weights is materialized.
template <typename T>
__global__ void packedGemm(const T* activation, const unsigned char* packed,
                           const float* scales, T* output, int M, int K, int N, int block) {
    constexpr int tile = 64, depth = 32;
    __shared__ __align__(32) half a[tile * depth];
    __shared__ __align__(32) half b[tile * depth];
    __shared__ __align__(32) float result[tile * tile];
    const int warp = threadIdx.x / 32;
    const int row = blockIdx.y * tile, col = blockIdx.x * tile;
    const int warpRow = (warp / 2) * 32, warpCol = (warp % 2) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accum[2][2];
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) wmma::fill_fragment(accum[i][j], 0.f);
    for (int base = 0; base < K; base += depth) {
        for (int i = threadIdx.x; i < tile * depth; i += blockDim.x) {
            const int r = i / depth, k = base + i % depth;
            a[i] = row + r < M && k < K ? __float2half_rn(activationFloat(activation[(row + r) * K + k])) : __float2half(0.f);
            b[i] = col + r < N && k < K ? unpackWeight(packed, scales, k, col + r, K, block) : __float2half(0.f);
        }
        __syncthreads();
        for (int inner = 0; inner < depth; inner += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> lhs[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> rhs[2];
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(lhs[i], a + (warpRow + i * 16) * depth + inner, depth);
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(rhs[j], b + (warpCol + j * 16) * depth + inner, depth);
            for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j)
                wmma::mma_sync(accum[i][j], lhs[i], rhs[j], accum[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j)
        wmma::store_matrix_sync(result + (warpRow + i * 16) * tile + warpCol + j * 16,
                                accum[i][j], tile, wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < tile * tile; i += blockDim.x) {
        const int r = row + i / tile, c = col + i % tile;
        if (r < M && c < N) output[r * N + c] = outputValue<T>(result[i]);
    }
}

// Single/few-row decisions use one warp per output, reading the packed INT4
// values directly rather than launching a mostly empty matrix tile.
template <typename T>
__global__ void packedGemv(const T* activation, const unsigned char* packed,
                           const float* scales, T* output, int M, int K, int N, int block) {
    const int n = blockIdx.x * 4 + threadIdx.x / 32, m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (n >= N || m >= M) return;
    float sum = 0.f;
    for (int k = lane; k < K; k += 32)
        sum += __half2float(__float2half_rn(activationFloat(activation[m * K + k]))) *
               __half2float(unpackWeight(packed, scales, k, n, K, block));
    for (int step = 16; step; step /= 2) sum += __shfl_down_sync(0xffffffff, sum, step);
    if (lane == 0) output[m * N + n] = outputValue<T>(sum);
}

template <typename T>
int runPacked(const void* activation, const void* weight, const void* scales, void* output,
              int M, int K, int N, int block, cudaStream_t stream) {
    if (M <= 4)
        packedGemv<<<dim3((N + 3) / 4, M), 128, 0, stream>>>(static_cast<const T*>(activation),
            static_cast<const unsigned char*>(weight), static_cast<const float*>(scales), static_cast<T*>(output), M, K, N, block);
    else
        packedGemm<<<dim3((N + 63) / 64, (M + 63) / 64), 128, 0, stream>>>(static_cast<const T*>(activation),
            static_cast<const unsigned char*>(weight), static_cast<const float*>(scales), static_cast<T*>(output), M, K, N, block);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
}
} // namespace visualjev
