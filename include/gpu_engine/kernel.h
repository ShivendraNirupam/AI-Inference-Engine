#pragma once 
#include "cuda_runtime.h"
#include <cuda_fp16.h>
#include <cstddef>

namespace gpu {
    
    // Y = W * X
    void matvec(const float* W, const float* x, float* y, int rows, int cols, cudaStream_t s = 0);

    // Normalise 'rows' vectors of length n. x and y may be same
    void rms_norm(const float* x, const float* w, float* y, int rows, int n, float eps, cudaStream_t s = 0);

    // Rotates every head in x, which holds 'heads' vectors of length head_dim
    void rope(float* x, int heads, int head_dim, int pos, float theta, cudaStream_t s = 0);

    // a = SiLU(a) * b
    void silu_mul(float* a, const float* b, int n, cudaStream_t s = 0);

    // x += y
    void add(float* x, const float* y, int n, cudaStream_t s = 0);

    // Copies this token's keys and values into the cache at position pos
    void store_kv(const float* k, const float* v, float* k_cache, float* v_cache, 
                  int kv_heads, int head_dim, int pos, int max_len, cudaStream_t s = 0);
    
    // Attention for every query head over the first len positions of the cache
    void attention(const float* q, const float* k_cache, const float* v_cache, float* out,
                    int len, int max_len, int heads, int kv_heads, int head_dim, cudaStream_t s = 0);

    // Number of blocks used by argmax's first step; scratch buffers need this many entries
    constexpr int kArgmaxBlocks = 64;

    // *out = position of the largest value in x (the first one if there's a tie)
    void argmax(const float* x, int n, float* scratch_v, int* scratch_i, int* out,
            cudaStream_t s = 0);

    // y = W * x with half-size weights; the sums are done in FP32
    void matvec(const __half* W, const float* x, float* y, int rows, int cols, cudaStream_t s = 0);

    // Converts n floats to FP16
    void f32_to_f16(const float* in, __half* out, size_t n, cudaStream_t s = 0);

}