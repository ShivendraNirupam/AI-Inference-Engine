#pragma once 
#include "cuda_runtime.h"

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
}