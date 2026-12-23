#include "gpu_engine/cuda_check.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

__global__ void add(const float* a, const float* b, float* c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// Read every value once, 4 float at a time
__global__ void read_all(const float4* x, size_t n4, float* out) {
    float sum = 0.0f;
    const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n4; i += step) {
        const float4 v = x[i];
        sum += v.x + v.y + v.z + v.w;
    }

    if (sum == 1234567.0f) *out = sum;
}

__global__ void empty() {}

template <typename F>
static float gpu_ms(F work) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    work();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

int main() {
    // GPU details
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    size_t free_mem = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    std::printf("GPU:             %s (compute %d.%d)\n", p.name, p.major, p.minor);
    std::printf("SMs:             %d\n", p.multiProcessorCount);
    std::printf("Memory:          %.0f MB total, %.0f MB free\n", total_mem / 1e6, free_mem / 1e6);
    std::printf("L2 cache:        %.1f MB\n", p.l2CacheSize / 1e6);
    std::printf("Shared per SM:   %zu KB\n", p.sharedMemPerMultiprocessor / 1024);

    const int n = 1 << 24;                              
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    std::vector<float> a(n), b(n), c(n);
    for (int i = 0; i < n; ++i) { a[i] = std::sin(i * 0.001f); b[i] = std::cos(i * 0.002f); }

    float *da, *db, *dc;
    CUDA_CHECK(cudaMalloc(&da, bytes));
    CUDA_CHECK(cudaMalloc(&db, bytes));
    CUDA_CHECK(cudaMalloc(&dc, bytes));

    const float copy_ms = gpu_ms([&] {
        CUDA_CHECK(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));
    });

    const int threads = 256, blocks = (n + threads - 1) / threads;
    add<<<blocks, threads>>>(da, db, dc, n);
    CUDA_CHECK(cudaGetLastError());                     
    CUDA_CHECK(cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost));   

    float worst = 0;
    for (int i = 0; i < n; ++i) worst = std::fmax(worst, std::fabs(c[i] - (a[i] + b[i])));
    std::printf("\nVector add:      %s (largest error %g)\n", worst == 0 ? "PASS" : "FAIL", worst);
    std::printf("CPU -> GPU copy: %.1f GB/s\n", 2 * bytes / copy_ms / 1e6);

    // 3. VRAM read speed
    const size_t big = 256u << 20;                      
    float *dx, *dout;
    CUDA_CHECK(cudaMalloc(&dx, big));
    CUDA_CHECK(cudaMalloc(&dout, sizeof(float)));
    CUDA_CHECK(cudaMemset(dx, 0, big));
    const size_t n4 = big / sizeof(float4);
    const int read_blocks = p.multiProcessorCount * 16;

    read_all<<<read_blocks, 256>>>(reinterpret_cast<float4*>(dx), n4, dout);   // warm-up
    CUDA_CHECK(cudaGetLastError());
    const int reps = 20;
    const float read_ms = gpu_ms([&] {
        for (int r = 0; r < reps; ++r)
            read_all<<<read_blocks, 256>>>(reinterpret_cast<float4*>(dx), n4, dout);
    });
    CUDA_CHECK(cudaGetLastError());
    std::printf("VRAM read speed: %.1f GB/s\n", static_cast<double>(big) * reps / read_ms / 1e6);

    const int launches = 10000;
    empty<<<1, 32>>>();
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < launches; ++i) empty<<<1, 32>>>();
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;
    std::printf("Kernel launch:   %.2f us each\n", 1e6 * dt.count() / launches);

    CUDA_CHECK(cudaFree(da)); CUDA_CHECK(cudaFree(db)); CUDA_CHECK(cudaFree(dc));
    CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dout));

}
