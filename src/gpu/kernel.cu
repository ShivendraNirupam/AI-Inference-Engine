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
                                    const int* pos_ptr, int max_len) {
        const int pos = *pos_ptr;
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
                                     float* __restrict__ out, const int* pos_ptr, int max_len,
                                     int head_dim, int group, float scale) {
        extern __shared__ float scores[];
        const int h = blockIdx.x, t = blockIdx.y, kv = h / group;
        const int len = *pos_ptr + t + 1;                   // causal: itself and everything before
        const size_t row = static_cast<size_t>(t) * gridDim.x * head_dim;   // token t's heads
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;
        const float* qh = q + row + static_cast<size_t>(h) * head_dim;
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
            out[row + static_cast<size_t>(h) * head_dim + d] = acc * inv;
        }
    }

    __global__ void rms_norm_kernel(const float* x, const float* w, float* y, int n, float eps) {
        const float* xr = x + static_cast<size_t>(blockIdx.x) * n;
        float* yr = y + static_cast<size_t>(blockIdx.x) * n;

        float squares = 0.0f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) squares += xr[i] * xr[i];
        const float scale = rsqrtf(block_sum(squares) / n + eps);

        for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * scale * w[i];
    }

    __global__ void rope_kernel(float* x, int heads, int head_dim, const int* pos_ptr, float theta) {
        const int pos = *pos_ptr;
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
   
    __global__ void f32_to_f16_kernel(const float* in, __half* out, size_t n) {
        const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
        for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += step)
            out[i] = __float2half(in[i]);        
    }

        // This lane's share of one row's dot product (not yet added across the warp)
    __device__ __forceinline__ float row_dot(const float* __restrict__ w, const float* __restrict__ x,
                                             int cols, int lane) {
        float sum = 0.0f;
        if (cols % 4 == 0) {
            const float4* w4 = reinterpret_cast<const float4*>(w);
            const float4* x4 = reinterpret_cast<const float4*>(x);
            for (int i = lane; i < cols / 4; i += 32) {
                const float4 a = w4[i], b = x4[i];
                sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        } else {
            for (int i = lane; i < cols; i += 32) sum += w[i] * x[i];
        }
        return sum;
    }

    __device__ __forceinline__ float row_dot(const __half* __restrict__ w, const float* __restrict__ x,
                                             int cols, int lane) {
        float sum = 0.0f;
        if (cols % 8 == 0) {
            const uint4* w8 = reinterpret_cast<const uint4*>(w);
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
        return sum;
    }

    // Kernel arguments are copied when launched, so this list is also safe in a graph
    struct Jobs3 {
        const void* W[3];
        float* y[3];
        int rows[3];
        int n;
    };

    // One warp per row, counting rows across all the jobs in order
    template <typename T, bool ADD>
    __global__ void matvec_multi_kernel(Jobs3 jobs, const float* __restrict__ x, int cols) {
        const int lane = threadIdx.x % 32;
        int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;

        // Fixed indices only, so the job list stays in fast parameter memory
        const void* W;
        float* y;
        const int end0 = jobs.rows[0], end1 = end0 + jobs.rows[1], end2 = end1 + jobs.rows[2];
        if (row < end0)      { W = jobs.W[0]; y = jobs.y[0]; }
        else if (row < end1) { W = jobs.W[1]; y = jobs.y[1]; row -= end0; }
        else if (row < end2) { W = jobs.W[2]; y = jobs.y[2]; row -= end1; }
        else return;                                   // past the last row

        const T* w = static_cast<const T*>(W) + static_cast<size_t>(row) * cols;
        const float sum = warp_sum(row_dot(w, x, cols, lane));
        if (lane == 0) {
            if constexpr (ADD) y[row] += sum;          // residual added in place
            else y[row] = sum;
        }
    }

    // A warp computes row r of both gate and up, then combines them
    template <typename T>
    __global__ void gate_up_silu_kernel(const T* gate, const T* up, const float* __restrict__ x,
                                        float* __restrict__ out, int rows, int cols) {
        const int lane = threadIdx.x % 32;
        const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        if (row >= rows) return;
        const size_t off = static_cast<size_t>(row) * cols;
        const float g = warp_sum(row_dot(gate + off, x, cols, lane));
        const float u = warp_sum(row_dot(up + off, x, cols, lane));
        if (lane == 0) out[row] = g / (1.0f + expf(-g)) * u;
    }

    __global__ void qk_norm_rope_store_kernel(float* q, const float* k, const float* v,
                                              const float* q_norm, const float* k_norm,
                                              float* k_cache, float* v_cache, const int* pos_ptr,
                                              int heads, int kv_heads, int head_dim, int max_len,
                                              float theta, float eps) {
        __shared__ float buf[256];
        const int b = blockIdx.x, t = blockIdx.y;          // head, token in the batch
        const bool is_q = b < heads;
        const int head = is_q ? b : b - heads;
        const int pos = *pos_ptr + t;
        float* qt = q + static_cast<size_t>(t) * heads * head_dim;        // this token's q
        const float* kt = k + static_cast<size_t>(t) * kv_heads * head_dim;
        const float* vt = v + static_cast<size_t>(t) * kv_heads * head_dim;
        const float* src = (is_q ? qt : kt) + static_cast<size_t>(head) * head_dim;
        const float* w = is_q ? q_norm : k_norm;

        // RMSNorm into shared memory
        float squares = 0.0f;
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) squares += src[i] * src[i];
        const float scale = rsqrtf(block_sum(squares) / head_dim + eps);
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) buf[i] = src[i] * scale * w[i];
        __syncthreads();

        // RoPE, written to q in place, or to the cache for k
        float* dst = is_q ? qt + static_cast<size_t>(head) * head_dim
                          : k_cache + (static_cast<size_t>(head) * max_len + pos) * head_dim;
        const int half = head_dim / 2;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            const float freq = powf(theta, -2.0f * i / head_dim);
            float s, c;
            sincosf(pos * freq, &s, &c);
            const float a = buf[i], bb = buf[i + half];
            dst[i] = a * c - bb * s;
            dst[i + half] = a * s + bb * c;
        }

        // Values only need copying into the cache
        if (!is_q) {
            const float* vs = vt + static_cast<size_t>(head) * head_dim;
            float* vd = v_cache + (static_cast<size_t>(head) * max_len + pos) * head_dim;
            for (int i = threadIdx.x; i < head_dim; i += blockDim.x) vd[i] = vs[i];
        }
    }

    constexpr int TM = 32, TN = 64, TK = 32;   // tile: tokens, rows, columns per step

    __device__ __forceinline__ float to_float(float v) { return v; }
    __device__ __forceinline__ float to_float(__half v) { return __half2float(v); }

    // Each block computes a TM x TN tile of Y; each of its 256 threads computes 2 x 4 of it
    template <typename T, bool ADD>
    __global__ void gemm_kernel(const float* __restrict__ X, const T* __restrict__ W,
                                float* __restrict__ Y, int tokens, int rows, int cols) {
        __shared__ float Xs[TM][TK + 1];       // +1 spreads rows across memory banks
        __shared__ float Ws[TN][TK + 1];
        const int tid = threadIdx.x;
        const int tx = tid % 16, ty = tid / 16;            // 16 x 16 threads
        const int t0 = blockIdx.y * TM, r0 = blockIdx.x * TN;
        float acc[2][4] = {};

        for (int k0 = 0; k0 < cols; k0 += TK) {
            // Load both tiles; neighbouring threads read neighbouring columns
            for (int i = tid; i < TM * TK; i += blockDim.x) {
                const int tt = i / TK, kk = i % TK, t = t0 + tt, c = k0 + kk;
                Xs[tt][kk] = (t < tokens && c < cols) ? X[static_cast<size_t>(t) * cols + c] : 0.0f;
            }
            for (int i = tid; i < TN * TK; i += blockDim.x) {
                const int rr = i / TK, kk = i % TK, r = r0 + rr, c = k0 + kk;
                Ws[rr][kk] = (r < rows && c < cols) ? to_float(W[static_cast<size_t>(r) * cols + c]) : 0.0f;
            }
            __syncthreads();

            // Each value read from shared memory feeds several sums
            #pragma unroll 8
            for (int kk = 0; kk < TK; ++kk) {
                const float a0 = Xs[ty * 2][kk], a1 = Xs[ty * 2 + 1][kk];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float b = Ws[tx * 4 + j][kk];
                    acc[0][j] += a0 * b;
                    acc[1][j] += a1 * b;
                }
            }
            __syncthreads();                               // before the tiles are overwritten
        }

        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 4; ++j) {
                const int t = t0 + ty * 2 + i, r = r0 + tx * 4 + j;
                if (t < tokens && r < rows) {
                    float* p = &Y[static_cast<size_t>(t) * rows + r];
                    if constexpr (ADD) *p += acc[i][j];
                    else *p = acc[i][j];
                }
            }
    }
}

namespace gpu {
    void matvec_multi(const MatvecJob* jobs, int n_jobs, const float* x, int cols,
                      bool half, bool add, cudaStream_t s) {
        if (n_jobs < 1 || n_jobs > 3) {
            std::fprintf(stderr, "matvec_multi: 1 to 3 jobs\n");
            std::exit(1);
        }
        Jobs3 j{};
        int total = 0;
        for (int i = 0; i < n_jobs; ++i) {
            j.W[i] = jobs[i].W;
            j.y[i] = jobs[i].y;
            j.rows[i] = jobs[i].rows;
            total += jobs[i].rows;
        }
        j.n = n_jobs;
        const int threads = 256, blocks = blocks_for(total, threads / 32);
        if (half) {
            if (add) matvec_multi_kernel<__half, true><<<blocks, threads, 0, s>>>(j, x, cols);
            else     matvec_multi_kernel<__half, false><<<blocks, threads, 0, s>>>(j, x, cols);
        } else {
            if (add) matvec_multi_kernel<float, true><<<blocks, threads, 0, s>>>(j, x, cols);
            else     matvec_multi_kernel<float, false><<<blocks, threads, 0, s>>>(j, x, cols);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    void matvec(const float* W, const float* x, float* y, int rows, int cols, cudaStream_t s) {
        const MatvecJob job{W, y, rows};
        matvec_multi(&job, 1, x, cols, false, false, s);
    }

    void matvec(const __half* W, const float* x, float* y, int rows, int cols, cudaStream_t s) {
        const MatvecJob job{W, y, rows};
        matvec_multi(&job, 1, x, cols, true, false, s);
    }

    void gate_up_silu(const void* gate, const void* up, const float* x, float* out,
                      int rows, int cols, bool half, cudaStream_t s) {
        const int threads = 256, blocks = blocks_for(rows, threads / 32);
        if (half)
            gate_up_silu_kernel<<<blocks, threads, 0, s>>>(static_cast<const __half*>(gate),
                                                           static_cast<const __half*>(up),
                                                           x, out, rows, cols);
        else
            gate_up_silu_kernel<<<blocks, threads, 0, s>>>(static_cast<const float*>(gate),
                                                           static_cast<const float*>(up),
                                                           x, out, rows, cols);
        CUDA_CHECK(cudaGetLastError());
    }


    void rms_norm(const float* x, const float* w, float* y, int rows, int n, float eps, cudaStream_t s) {
        const int threads = n >= 256 ? 256 : 128;
        rms_norm_kernel<<<rows, threads, 0, s>>>(x, w, y, n, eps);
        CUDA_CHECK(cudaGetLastError());
    }

    void rope(float* x, int heads, int head_dim, const int* pos, float theta, cudaStream_t s) {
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
                  int kv_heads, int head_dim, const int* pos, int max_len, cudaStream_t s) {
        const int n = kv_heads * head_dim;
        store_kv_kernel<<<blocks_for(n, 256), 256, 0, s>>>(k, v, k_cache, v_cache,
                                                           kv_heads, head_dim, pos, max_len);
        CUDA_CHECK(cudaGetLastError());
    }

    void attention(const float* q, const float* k_cache, const float* v_cache, float* out,
                   const int* pos, int max_len, int heads, int kv_heads, int head_dim,
                   cudaStream_t s) {
        const size_t shared = static_cast<size_t>(max_len) * sizeof(float);   // fixed size
        if (shared > 48 * 1024) {
            std::fprintf(stderr, "attention: max_len %d is too large\n", max_len);
            std::exit(1);
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        attention_kernel<<<heads, 128, shared, s>>>(q, k_cache, v_cache, out, pos, max_len,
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

    void f32_to_f16(const float* in, __half* out, size_t n, cudaStream_t s) {
        f32_to_f16_kernel<<<1024, 256, 0, s>>>(in, out, n);
        CUDA_CHECK(cudaGetLastError());
    }

    void gemm(const float* X, const void* W, float* Y, int tokens, int rows, int cols,
              bool half, bool add, cudaStream_t s) {
        const dim3 grid((rows + TN - 1) / TN, (tokens + TM - 1) / TM);
        if (half) {
            const __half* w = static_cast<const __half*>(W);
            if (add) gemm_kernel<__half, true><<<grid, 256, 0, s>>>(X, w, Y, tokens, rows, cols);
            else     gemm_kernel<__half, false><<<grid, 256, 0, s>>>(X, w, Y, tokens, rows, cols);
        } else {
            const float* w = static_cast<const float*>(W);
            if (add) gemm_kernel<float, true><<<grid, 256, 0, s>>>(X, w, Y, tokens, rows, cols);
            else     gemm_kernel<float, false><<<grid, 256, 0, s>>>(X, w, Y, tokens, rows, cols);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    void qk_norm_rope_store(float* q, const float* k, const float* v,
                            const float* q_norm, const float* k_norm,
                            float* k_cache, float* v_cache, const int* pos,
                            int heads, int kv_heads, int head_dim, int max_len, int tokens,
                            float theta, float eps, cudaStream_t s) {
        if (head_dim > 256) {
            std::fprintf(stderr, "qk_norm_rope_store: head_dim above 256\n");
            std::exit(1);
        }
        const dim3 grid(heads + kv_heads, tokens);
        qk_norm_rope_store_kernel<<<grid, 128, 0, s>>>(q, k, v, q_norm, k_norm, k_cache, v_cache,
                                                       pos, heads, kv_heads, head_dim, max_len,
                                                       theta, eps);
        CUDA_CHECK(cudaGetLastError());
    }

    void attention(const float* q, const float* k_cache, const float* v_cache, float* out,
                   const int* pos, int max_len, int heads, int kv_heads, int head_dim, int tokens,
                   cudaStream_t s) {
        const size_t shared = static_cast<size_t>(max_len) * sizeof(float);
        if (shared > 48 * 1024) {
            std::fprintf(stderr, "attention: max_len %d is too large\n", max_len);
            std::exit(1);
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const dim3 grid(heads, tokens);
        attention_kernel<<<grid, 128, shared, s>>>(q, k_cache, v_cache, out, pos, max_len,
                                                   head_dim, heads / kv_heads, scale);
        CUDA_CHECK(cudaGetLastError());
    }
}