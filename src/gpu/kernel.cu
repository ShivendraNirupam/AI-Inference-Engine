#include "gpu_engine/cuda_check.h"
#include "gpu_engine/kernel.h"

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
}