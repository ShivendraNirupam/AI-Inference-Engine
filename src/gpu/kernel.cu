#include "gpu_engine/cuda_check.h"
#include "gpu_engine/kernel.h"
#include <cmath>

namespace {

    // Adds a value across the 32 threads of a warp
    __device__ __forceinline__ float warp_sum(float v) {
        for (int offset = 16; offset > 0; offset >>= 1) 
            v += __shfl_down_sync(0xffffffffu, v, offset);
        return v;
    }

    // Adds a value across the whole block. Every thread gets the total. 
    // The block size must be a multiple of 32.
    __device__ float block_sum(float v) {
        __shared__ float partial[32];
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;

        v = warp_sum(v);
        if (lane == 0) partial[warp] = v;            // one total per warp
        __syncthreads();

        const int warps = blockDim.x / 32;
        v = threadIdx.x < warps ? partial[threadIdx.x] : 0.0f;
        if (warp == 0) v = warp_sum(v);              // warp 0 adds the totals
        if (threadIdx.x == 0) partial[0] = v;
        __syncthreads();
        return partial[0];
    }

        __device__ __forceinline__ float warp_max(float v) {
        for (int offset = 16; offset > 0; offset >>= 1)
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
        return v;
    }

    // Largest value across the whole block. Every thread gets the result.
    __device__ float block_max(float v) {
        __shared__ float partial[32];
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;

        v = warp_max(v);
        if (lane == 0) partial[warp] = v;
        __syncthreads();

        const int warps = blockDim.x / 32;
        v = threadIdx.x < warps ? partial[threadIdx.x] : -INFINITY;
        if (warp == 0) v = warp_max(v);
        if (threadIdx.x == 0) partial[0] = v;
        __syncthreads();
        return partial[0];
    }

    // One thread per value: writes keys and values into each head's area of the cache
    __global__ void store_kv_kernel(const float* k, const float* v, float* k_cache,
                                    float* v_cache, int kv_heads, int head_dim,
                                    int pos, int max_len) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= kv_heads * head_dim) return;
        const int h = idx / head_dim, d = idx % head_dim;
        const size_t dst = (static_cast<size_t>(h) * max_len + pos) * head_dim + d;
        k_cache[dst] = k[idx];
        v_cache[dst] = v[idx];
    }

    // One block per query head
    __global__ void attention_kernel(const float* __restrict__ q,
                                     const float* __restrict__ k_cache,
                                     const float* __restrict__ v_cache,
                                     float* __restrict__ out, int len, int max_len,
                                     int head_dim, int group, float scale) {
        extern __shared__ float scores[];            // len floats, sized at launch
        const int h = blockIdx.x, kv = h / group;
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;
        const float* qh = q + static_cast<size_t>(h) * head_dim;
        const float* kh = k_cache + static_cast<size_t>(kv) * max_len * head_dim;
        const float* vh = v_cache + static_cast<size_t>(kv) * max_len * head_dim;

        // 1. A score for each position: each warp takes every 4th position
        for (int s = warp; s < len; s += warps) {
            const float* ks = kh + static_cast<size_t>(s) * head_dim;
            float d = 0.0f;
            for (int i = lane; i < head_dim; i += 32) d += qh[i] * ks[i];
            d = warp_sum(d);
            if (lane == 0) scores[s] = d * scale;
        }
        __syncthreads();

        // 2. Softmax
        float m = -INFINITY;
        for (int s = threadIdx.x; s < len; s += blockDim.x) m = fmaxf(m, scores[s]);
        m = block_max(m);
        float sum = 0.0f;
        for (int s = threadIdx.x; s < len; s += blockDim.x) {
            const float e = expf(scores[s] - m);
            scores[s] = e;
            sum += e;
        }
        sum = block_sum(sum);                        
        const float inv = 1.0f / sum;

        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float acc = 0.0f;
            for (int s = 0; s < len; ++s) acc += scores[s] * vh[static_cast<size_t>(s) * head_dim + d];
            out[static_cast<size_t>(h) * head_dim + d] = acc * inv;
        }
    }

    __global__ void matvec_kernel(const float* __restrict__ W, const float* __restrict__ x, 
                                  float* __restrict__ y, int rows, int cols) {

        const int lane = threadIdx.x % 32;
        const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        if (row >= rows) return;

        const float* w = W + static_cast<size_t>(row) * cols;
        float sum = 0.0f;
        if (cols % 4 == 0) {
            const float4* w4 = reinterpret_cast<const float4*>(w);
            const float4* x4 = reinterpret_cast<const float4*>(x);
            for(int i = lane; i < cols / 4; i += 32) {
                const float4 a = w4[i], b = x4[i];
                sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        } else {
            for (int i  = lane; i < cols; i += 32) sum += w[i] * x[i];
        }
        sum = warp_sum(sum);
        if (lane == 0) y[row] = sum;
    }

    __global__ void rms_norm_kernel(const float* x, const float* w, float* y, int n, float eps) {
        const float* xr = x + static_cast<size_t>(blockIdx.x) * n;
        float* yr = y + static_cast<size_t>(blockIdx.x) * n;

        float squares = 0.0f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) squares += xr[i] * xr[i];
        const float scale = rsqrtf(block_sum(squares) / n + eps);

        for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * scale * w[i];
    }

    __global__ void rope_kernel(float* x, int heads, int head_dim, int pos, float theta) {
        const int half = head_dim / 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if(idx >= heads * half) return;

        const int h = idx / half, i = idx % half;
        const float freq = powf(theta, -2.0f * i / head_dim);
        float s, c;
        sincosf(pos * freq, &s, &c);

        float* p = x + static_cast<size_t>(h) * head_dim;
        const float a = p[i], b = p[i + half];
        p[i] = a * c - b * s;
        p[i + half] = a * s + b * c;
    }

    __global__ void silu_mul_kernel(float* a, const float* b, int n) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        a[i] = a[i] / (1.0f + expf(-a[i])) * b[i];
    }

    __global__ void add_kernel(float* x, const float* y, int n) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            x[i] += y[i];
        }
    }

    int blocks_for(int n, int threads) { return (n + threads - 1) / threads; }

    __device__ __forceinline__ void better(float& v, int& i, float ov, int oi) {
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }

    __device__ __forceinline__ void warp_argmax(float& v, int& i) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, offset);
            const int oi = __shfl_down_sync(0xffffffffu, i, offset);
            better(v, i, ov, oi);
        }
    }

    __device__ void block_argmax(float& v, int& i) {
        __shared__ float sv[32];
        __shared__ int si[32];
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;

        warp_argmax(v, i);
        if (lane == 0) { sv[warp] = v; si[warp] = i; }
        __syncthreads();

        const int warps = blockDim.x / 32;
        if (threadIdx.x < warps) { v = sv[threadIdx.x]; i = si[threadIdx.x]; }
        else { v = -INFINITY; i = INT_MAX; }
        if (warp == 0) warp_argmax(v, i);
    }

    __global__ void argmax_partial_kernel(const float* x, int n, float* out_v, int* out_i) {
        float v = -INFINITY;
        int idx = INT_MAX;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            if (x[i] > v) { v = x[i]; idx = i; }     // positions rise, so ties keep the first
        block_argmax(v, idx);
        if (threadIdx.x == 0) { out_v[blockIdx.x] = v; out_i[blockIdx.x] = idx; }
    }

    __global__ void argmax_final_kernel(const float* in_v, const int* in_i, int n, int* out) {
        float v = -INFINITY;
        int idx = INT_MAX;
        for (int i = threadIdx.x; i < n; i += blockDim.x) better(v, idx, in_v[i], in_i[i]);
        block_argmax(v, idx);
        if (threadIdx.x == 0) *out = idx;
    }
   
    __global__ void matvec_f16_kernel(const __half* __restrict__ W, const float* __restrict__ x,
                                      float* __restrict__ y, int rows, int cols) {
        const int lane = threadIdx.x % 32;
        const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        if (row >= rows) return;

        const __half* w = W + static_cast<size_t>(row) * cols;
        float sum = 0.0f;
        if (cols % 8 == 0) {
            const uint4* w8 = reinterpret_cast<const uint4*>(w);       // 16 bytes = 8 weights
            const float4* x4 = reinterpret_cast<const float4*>(x);
            for (int i = lane; i < cols / 8; i += 32) {
                const uint4 raw = w8[i];
                const __half2* h = reinterpret_cast<const __half2*>(&raw);
                const float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
                const float2 c = __half22float2(h[2]), d = __half22float2(h[3]);
                const float4 x0 = x4[2 * i], x1 = x4[2 * i + 1];
                sum += a.x * x0.x + a.y * x0.y + b.x * x0.z + b.y * x0.w
                     + c.x * x1.x + c.y * x1.y + d.x * x1.z + d.y * x1.w;
            }
        } else {
            for (int i = lane; i < cols; i += 32) sum += __half2float(w[i]) * x[i];
        }
        sum = warp_sum(sum);
        if (lane == 0) y[row] = sum;
    }

    __global__ void f32_to_f16_kernel(const float* in, __half* out, size_t n) {
        const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
        for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += step)
            out[i] = __float2half(in[i]);        
    }
}

namespace gpu {
    void matvec(const float* W, const float* x, float* y, int rows, int cols, cudaStream_t s) {
        const int threads = 256, rows_per_block = threads / 32;
        matvec_kernel<<<blocks_for(rows, rows_per_block), threads, 0, s>>>(W, x, y, rows, cols);
        CUDA_CHECK(cudaGetLastError());
    }

    void rms_norm(const float* x, const float* w, float* y, int rows, int n, float eps, cudaStream_t s) {
        const int threads = n >= 256 ? 256 : 128;
        rms_norm_kernel<<<rows, threads, 0, s>>>(x, w, y, n, eps);
        CUDA_CHECK(cudaGetLastError());
    }

    void rope(float* x, int heads, int head_dim, int pos, float theta, cudaStream_t s) {
        const int pairs = heads * head_dim / 2;
        rope_kernel<<<blocks_for(pairs, 256), 256, 0, s>>>(x, heads, head_dim, pos, theta);
        CUDA_CHECK(cudaGetLastError());
    }

    void silu_mul(float* a, const float* b, int n, cudaStream_t s) {
        silu_mul_kernel<<<blocks_for(n, 256), 256, 0, s>>>(a, b, n);
        CUDA_CHECK(cudaGetLastError());
    }

    void add(float* x, const float* y, int n, cudaStream_t s) {
        add_kernel<<<blocks_for(n, 256), 256, 0, s>>>(x, y, n);
        CUDA_CHECK(cudaGetLastError());
    }

    void store_kv(const float* k, const float* v, float* k_cache, float* v_cache,
                  int kv_heads, int head_dim, int pos, int max_len, cudaStream_t s) {
        const int n = kv_heads * head_dim;
        store_kv_kernel<<<blocks_for(n, 256), 256, 0, s>>>(k, v, k_cache, v_cache,
                                                           kv_heads, head_dim, pos, max_len);
        CUDA_CHECK(cudaGetLastError());
    }

    void attention(const float* q, const float* k_cache, const float* v_cache, float* out,
                   int len, int max_len, int heads, int kv_heads, int head_dim, cudaStream_t s) {
        const size_t shared = static_cast<size_t>(len) * sizeof(float);
        if (shared > 48 * 1024) {
            std::fprintf(stderr, "attention: %d positions is too many\n", len);
            std::exit(1);
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        attention_kernel<<<heads, 128, shared, s>>>(q, k_cache, v_cache, out, len, max_len,
                                                    head_dim, heads / kv_heads, scale);
        CUDA_CHECK(cudaGetLastError());
    }

    void argmax(const float* x, int n, float* scratch_v, int* scratch_i, int* out,
                cudaStream_t s) {
        argmax_partial_kernel<<<kArgmaxBlocks, 256, 0, s>>>(x, n, scratch_v, scratch_i);
        CUDA_CHECK(cudaGetLastError());
        argmax_final_kernel<<<1, 64, 0, s>>>(scratch_v, scratch_i, kArgmaxBlocks, out);
        CUDA_CHECK(cudaGetLastError());
    }

    void matvec(const __half* W, const float* x, float* y, int rows, int cols, cudaStream_t s) {
        const int threads = 256, rows_per_block = threads / 32;
        matvec_f16_kernel<<<blocks_for(rows, rows_per_block), threads, 0, s>>>(W, x, y, rows, cols);
        CUDA_CHECK(cudaGetLastError());
    }

    void f32_to_f16(const float* in, __half* out, size_t n, cudaStream_t s) {
        f32_to_f16_kernel<<<1024, 256, 0, s>>>(in, out, n);
        CUDA_CHECK(cudaGetLastError());
    }
}