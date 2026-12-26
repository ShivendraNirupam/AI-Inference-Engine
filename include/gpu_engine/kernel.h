#pragma once 
#include "cuda_runtime.h"
#include <cuda_fp16.h>
#include <cstddef>

namespace gpu {

    // One matrix in a fused matvec: y = W * x (or y += W * x)
    struct MatvecJob {
        const void* W;      // float or __half, depending on `half`
        float* y;
        int rows;
    };

    // Y = X * W^T for a batch of tokens. X is tokens x cols, W is rows x cols, Y is tokens x rows.
    // With add = true, the result is added to Y.
    void gemm(const float* X, const void* W, float* Y, int tokens, int rows, int cols,
          bool half, bool add, cudaStream_t s = 0);

    // Up to 3 matrices that share the same input x, in one launch.
    // With add = true, each result is added to y instead of replacing it.
    void matvec_multi(const MatvecJob* jobs, int n_jobs, const float* x, int cols,
                  bool half, bool add, cudaStream_t s = 0);

    // out[r] = SiLU(gate row r · x) * (up row r · x)
    void gate_up_silu(const void* gate, const void* up, const float* x, float* out,
                  int rows, int cols, bool half, cudaStream_t s = 0);

    // Handles `tokens` consecutive tokens; token t is at position *pos + t
    void qk_norm_rope_store(float* q, const float* k, const float* v,
                        const float* q_norm, const float* k_norm,
                        float* k_cache, float* v_cache, const int* pos,
                        int heads, int kv_heads, int head_dim, int max_len, int tokens,
                        float theta, float eps, cudaStream_t s = 0);
    
    // Y = W * X
    void matvec(const float* W, const float* x, float* y, int rows, int cols, cudaStream_t s = 0);

    // Normalise 'rows' vectors of length n. x and y may be same
    void rms_norm(const float* x, const float* w, float* y, int rows, int n, float eps, cudaStream_t s = 0);

    // Rotates every head in x; the position is read from GPU memory
    void rope(float* x, int heads, int head_dim, const int* pos, float theta, cudaStream_t s = 0);

    // a = SiLU(a) * b
    void silu_mul(float* a, const float* b, int n, cudaStream_t s = 0);

    // x += y
    void add(float* x, const float* y, int n, cudaStream_t s = 0);

    // Copies this token's keys and values into the cache at position *pos
    void store_kv(const float* k, const float* v, float* k_cache, float* v_cache,
              int kv_heads, int head_dim, const int* pos, int max_len, cudaStream_t s = 0);

    // Causal attention for `tokens` consecutive tokens; token t sees positions 0 .. *pos + t
    void attention(const float* q, const float* k_cache, const float* v_cache, float* out,
               const int* pos, int max_len, int heads, int kv_heads, int head_dim, int tokens,
               cudaStream_t s = 0);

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