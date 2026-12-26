#include "gpu_engine/device_buffer.h"
#include "gpu_engine/kernel.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <cuda_fp16.h>

static std::mt19937 rng(42);

static DeviceBuffer upload_int(int value) {
    DeviceBuffer b(sizeof(int));
    CUDA_CHECK(cudaMemcpy(b.as(), &value, sizeof(int), cudaMemcpyHostToDevice));
    return b;
}

static std::vector<float> random_vec(size_t n) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

static DeviceBuffer upload(const std::vector<float>& v) {
    DeviceBuffer b(v.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpy(b.as(), v.data(), b.size(), cudaMemcpyHostToDevice));
    return b;
}

static std::vector<float> download(const DeviceBuffer& b, size_t n) {
    std::vector<float> v(n);
    CUDA_CHECK(cudaMemcpy(v.data(), b.as(), n * sizeof(float), cudaMemcpyDeviceToHost));
    return v;
}

static bool ok = true;

// Largest difference, compared with the largest value in the reference
static void check(const char* name, const std::vector<float>& gpu, const std::vector<float>& ref, double limit = 1e-5) {
    double diff = 0, size = 1e-12;
    for (size_t i = 0; i < ref.size(); ++i) {
        diff = std::max(diff, std::fabs(static_cast<double>(gpu[i]) - ref[i]));
        size = std::max(size, std::fabs(static_cast<double>(ref[i])));
    }
    const bool pass = diff / size < limit;
    ok = ok && pass;
    std::printf("%-30s relative error %.2e  %s\n", name, diff / size, pass ? "ok" : "WRONG");
}

static void test_matvec(int rows, int cols) {
    const auto W = random_vec(static_cast<size_t>(rows) * cols), x = random_vec(cols);
    std::vector<float> ref(rows);
    for (int r = 0; r < rows; ++r) {
        double s = 0;
        for (int c = 0; c < cols; ++c) s += static_cast<double>(W[static_cast<size_t>(r) * cols + c]) * x[c];
        ref[r] = static_cast<float>(s);
    }
    DeviceBuffer dW = upload(W), dx = upload(x), dy(rows * sizeof(float));
    gpu::matvec(dW.as<float>(), dx.as<float>(), dy.as<float>(), rows, cols);
    char name[64];
    std::snprintf(name, sizeof(name), "matvec %d x %d", rows, cols);
    check(name, download(dy, rows), ref);
}

static void test_rms_norm(int rows, int n) {
    const auto x = random_vec(static_cast<size_t>(rows) * n), w = random_vec(n);
    std::vector<float> ref(x.size());
    for (int r = 0; r < rows; ++r) {
        double sq = 0;
        for (int i = 0; i < n; ++i) sq += static_cast<double>(x[r * n + i]) * x[r * n + i];
        const double scale = 1.0 / std::sqrt(sq / n + 1e-6);
        for (int i = 0; i < n; ++i) ref[r * n + i] = static_cast<float>(x[r * n + i] * scale * w[i]);
    }
    DeviceBuffer dx = upload(x), dw = upload(w);
    gpu::rms_norm(dx.as<float>(), dw.as<float>(), dx.as<float>(), rows, n, 1e-6f);   // in place
    char name[64];
    std::snprintf(name, sizeof(name), "rms_norm %d x %d", rows, n);
    check(name, download(dx, x.size()), ref);
}

static void test_rope(int heads, int hd, int pos) {
    const auto x = random_vec(static_cast<size_t>(heads) * hd);
    std::vector<float> ref = x;
    const float theta = 1000000.0f;
    for (int h = 0; h < heads; ++h)
        for (int i = 0; i < hd / 2; ++i) {
            const double freq = std::pow(static_cast<double>(theta), -2.0 * i / hd);
            const double c = std::cos(pos * freq), s = std::sin(pos * freq);
            const double a = x[h * hd + i], b = x[h * hd + i + hd / 2];
            ref[h * hd + i] = static_cast<float>(a * c - b * s);
            ref[h * hd + i + hd / 2] = static_cast<float>(a * s + b * c);
        }
    DeviceBuffer dx = upload(x), dpos = upload_int(pos);
    gpu::rope(dx.as<float>(), heads, hd, dpos.as<int>(), theta);
    char name[64];
    std::snprintf(name, sizeof(name), "rope %d heads, pos %d", heads, pos);
    check(name, download(dx, x.size()), ref, 1e-4);
}

static void test_elementwise(int n) {
    const auto a = random_vec(n), b = random_vec(n);
    std::vector<float> ref_silu(n), ref_add(n);
    for (int i = 0; i < n; ++i) {
        ref_silu[i] = static_cast<float>(a[i] / (1.0 + std::exp(-static_cast<double>(a[i]))) * b[i]);
        ref_add[i] = a[i] + b[i];
    }
    DeviceBuffer d1 = upload(a), d2 = upload(b), d3 = upload(a);
    gpu::silu_mul(d1.as<float>(), d2.as<float>(), n);
    gpu::add(d3.as<float>(), d2.as<float>(), n);
    check("silu_mul", download(d1, n), ref_silu);
    check("add", download(d3, n), ref_add);
}

// Measures how close matvec gets to the memory speed
static void bench_matvec(int rows, int cols) {
    DeviceBuffer W(static_cast<size_t>(rows) * cols * sizeof(float));
    DeviceBuffer x(cols * sizeof(float)), y(rows * sizeof(float));
    CUDA_CHECK(cudaMemset(W.as(), 0, W.size()));
    CUDA_CHECK(cudaMemset(x.as(), 0, x.size()));
    gpu::matvec(W.as<float>(), x.as<float>(), y.as<float>(), rows, cols);   

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    const int reps = 50;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < 300; ++i)                                     // let the clock settle
        gpu::matvec(W.as<float>(), x.as<float>(), y.as<float>(), rows, cols);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    std::printf("matvec %6d x %4d: %7.1f us, %6.1f GB/s\n", rows, cols,
                1000.0 * ms / reps, W.size() * reps / (ms * 1e6));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}

static void test_attention(int len) {
    const int heads = 16, kv_heads = 8, hd = 128, max_len = 64;
    const auto q = random_vec(heads * hd);
    const auto kc = random_vec(static_cast<size_t>(kv_heads) * max_len * hd);
    const auto vc = random_vec(static_cast<size_t>(kv_heads) * max_len * hd);

    std::vector<float> ref(heads * hd);
    for (int h = 0; h < heads; ++h) {
        const int kv = h / (heads / kv_heads);
        std::vector<double> p(len);
        double m = -1e300, sum = 0;
        for (int s = 0; s < len; ++s) {
            double dot = 0;
            for (int i = 0; i < hd; ++i)
                dot += static_cast<double>(q[h * hd + i]) * kc[(static_cast<size_t>(kv) * max_len + s) * hd + i];
            p[s] = dot / std::sqrt(static_cast<double>(hd));
            m = std::max(m, p[s]);
        }
        for (double& x : p) { x = std::exp(x - m); sum += x; }
        for (int i = 0; i < hd; ++i) {
            double acc = 0;
            for (int s = 0; s < len; ++s) acc += p[s] * vc[(static_cast<size_t>(kv) * max_len + s) * hd + i];
            ref[h * hd + i] = static_cast<float>(acc / sum);
        }
    }

    DeviceBuffer dq = upload(q), dk = upload(kc), dv = upload(vc), dout(heads * hd * sizeof(float));
    DeviceBuffer dpos = upload_int(len - 1);
    gpu::attention(dq.as<float>(), dk.as<float>(), dv.as<float>(), dout.as<float>(),
                   dpos.as<int>(), max_len, heads, kv_heads, hd, 1);
    char name[64];
    std::snprintf(name, sizeof(name), "attention, %d positions", len);
    check(name, download(dout, ref.size()), ref);
}

static void test_argmax(int n, int tie_at) {
    auto x = random_vec(n);
    int expected = static_cast<int>(std::max_element(x.begin(), x.end()) - x.begin());
    if (tie_at >= 0 && tie_at != expected) {           // add a tie later in the array
        const int later = std::max(expected, tie_at), earlier = std::min(expected, tie_at);
        x[later] = x[earlier] = x[expected];
        expected = earlier;                            // the first one must win
    }
    DeviceBuffer dx = upload(x), sv(gpu::kArgmaxBlocks * sizeof(float));
    DeviceBuffer si(gpu::kArgmaxBlocks * sizeof(int)), out(sizeof(int));
    gpu::argmax(dx.as<float>(), n, sv.as<float>(), si.as<int>(), out.as<int>());
    int got = -1;
    CUDA_CHECK(cudaMemcpy(&got, out.as(), sizeof(int), cudaMemcpyDeviceToHost));
    const bool pass = got == expected;
    ok = ok && pass;
    std::printf("argmax n=%-7d tie=%-6d got %d, expected %d  %s\n",
                n, tie_at, got, expected, pass ? "ok" : "WRONG");
}

static void test_matvec_f16(int rows, int cols) {
    auto W = random_vec(static_cast<size_t>(rows) * cols);
    for (float& w : W) w = __half2float(__float2half(w));    // the values FP16 can store
    const auto x = random_vec(cols);
    std::vector<float> ref(rows);
    for (int r = 0; r < rows; ++r) {
        double s = 0;
        for (int c = 0; c < cols; ++c) s += static_cast<double>(W[static_cast<size_t>(r) * cols + c]) * x[c];
        ref[r] = static_cast<float>(s);
    }
    DeviceBuffer dW32 = upload(W), dx = upload(x), dy(rows * sizeof(float));
    DeviceBuffer dW16(W.size() * sizeof(__half));
    gpu::f32_to_f16(dW32.as<float>(), dW16.as<__half>(), W.size());
    gpu::matvec(dW16.as<__half>(), dx.as<float>(), dy.as<float>(), rows, cols);
    char name[64];
    std::snprintf(name, sizeof(name), "matvec f16 %d x %d", rows, cols);
    check(name, download(dy, rows), ref);
}

// Three matrices in one launch, then a residual add
static void test_matvec_multi() {
    const int cols = 1024, rows[3] = {2048, 1024, 1024};
    std::vector<std::vector<float>> W(3), ref(3);
    std::vector<DeviceBuffer> dW, dy;
    const auto x = random_vec(cols);
    gpu::MatvecJob jobs[3];
    for (int j = 0; j < 3; ++j) {
        W[j] = random_vec(static_cast<size_t>(rows[j]) * cols);
        ref[j].resize(rows[j]);
        for (int r = 0; r < rows[j]; ++r) {
            double s = 0;
            for (int c = 0; c < cols; ++c) s += static_cast<double>(W[j][static_cast<size_t>(r) * cols + c]) * x[c];
            ref[j][r] = static_cast<float>(s);
        }
        dW.push_back(upload(W[j]));
        dy.emplace_back(rows[j] * sizeof(float));
        jobs[j] = {dW[j].as(), dy[j].as<float>(), rows[j]};
    }
    DeviceBuffer dx = upload(x);
    gpu::matvec_multi(jobs, 3, dx.as<float>(), cols, false, false);
    check("matvec_multi q", download(dy[0], rows[0]), ref[0]);
    check("matvec_multi k", download(dy[1], rows[1]), ref[1]);
    check("matvec_multi v", download(dy[2], rows[2]), ref[2]);

    // add = true: y already holds y0, so the result must be y0 + W x
    const auto y0 = random_vec(rows[1]);
    DeviceBuffer dy0 = upload(y0);
    const gpu::MatvecJob add_job{dW[1].as(), dy0.as<float>(), rows[1]};
    gpu::matvec_multi(&add_job, 1, dx.as<float>(), cols, false, true);
    std::vector<float> ref_add(rows[1]);
    for (int r = 0; r < rows[1]; ++r) ref_add[r] = y0[r] + ref[1][r];
    check("matvec_multi add", download(dy0, rows[1]), ref_add);
}

static void test_gate_up_silu(bool half) {
    const int rows = 3072, cols = 1024;
    auto G = random_vec(static_cast<size_t>(rows) * cols), U = random_vec(G.size());
    if (half)
        for (size_t i = 0; i < G.size(); ++i) {
            G[i] = __half2float(__float2half(G[i]));
            U[i] = __half2float(__float2half(U[i]));
        }
    const auto x = random_vec(cols);
    std::vector<float> ref(rows);
    for (int r = 0; r < rows; ++r) {
        double g = 0, u = 0;
        for (int c = 0; c < cols; ++c) {
            g += static_cast<double>(G[static_cast<size_t>(r) * cols + c]) * x[c];
            u += static_cast<double>(U[static_cast<size_t>(r) * cols + c]) * x[c];
        }
        ref[r] = static_cast<float>(g / (1.0 + std::exp(-g)) * u);
    }
    DeviceBuffer dG = upload(G), dU = upload(U), dx = upload(x), dout(rows * sizeof(float));
    DeviceBuffer dG16(G.size() * sizeof(__half)), dU16(U.size() * sizeof(__half));
    const void *gp = dG.as(), *up = dU.as();
    if (half) {
        gpu::f32_to_f16(dG.as<float>(), dG16.as<__half>(), G.size());
        gpu::f32_to_f16(dU.as<float>(), dU16.as<__half>(), U.size());
        gp = dG16.as();
        up = dU16.as();
    }
    gpu::gate_up_silu(gp, up, dx.as<float>(), dout.as<float>(), rows, cols, half);
    check(half ? "gate_up_silu f16" : "gate_up_silu", download(dout, rows), ref);
}

// The fused kernel must match the separate, already-tested kernels
static void test_qk_fused(int pos) {
    const int nh = 16, nkv = 8, hd = 128, max_len = 64;
    const float theta = 1000000.0f, eps = 1e-6f;
    const auto q = random_vec(nh * hd), k = random_vec(nkv * hd), v = random_vec(nkv * hd);
    const auto qw = random_vec(hd), kw = random_vec(hd);
    const size_t cache = static_cast<size_t>(nkv) * max_len * hd;
    DeviceBuffer dpos = upload_int(pos), dqw = upload(qw), dkw = upload(kw), dv = upload(v);

    // Separate kernels
    DeviceBuffer q1 = upload(q), k1 = upload(k);
    DeviceBuffer kc1 = upload(std::vector<float>(cache, 0.0f)), vc1 = upload(std::vector<float>(cache, 0.0f));
    gpu::rms_norm(q1.as<float>(), dqw.as<float>(), q1.as<float>(), nh, hd, eps);
    gpu::rms_norm(k1.as<float>(), dkw.as<float>(), k1.as<float>(), nkv, hd, eps);
    gpu::rope(q1.as<float>(), nh, hd, dpos.as<int>(), theta);
    gpu::rope(k1.as<float>(), nkv, hd, dpos.as<int>(), theta);
    gpu::store_kv(k1.as<float>(), dv.as<float>(), kc1.as<float>(), vc1.as<float>(),
                  nkv, hd, dpos.as<int>(), max_len);

    // Fused kernel
    DeviceBuffer q2 = upload(q), k2 = upload(k);
    DeviceBuffer kc2 = upload(std::vector<float>(cache, 0.0f)), vc2 = upload(std::vector<float>(cache, 0.0f));
    gpu::qk_norm_rope_store(q2.as<float>(), k2.as<float>(), dv.as<float>(), dqw.as<float>(),
                            dkw.as<float>(), kc2.as<float>(), vc2.as<float>(), dpos.as<int>(),
                            nh, nkv, hd, max_len, 1, theta, eps);

    char name[64];
    std::snprintf(name, sizeof(name), "fused q, pos %d", pos);
    check(name, download(q2, q.size()), download(q1, q.size()));
    std::snprintf(name, sizeof(name), "fused k cache, pos %d", pos);
    check(name, download(kc2, cache), download(kc1, cache));
    std::snprintf(name, sizeof(name), "fused v cache, pos %d", pos);
    check(name, download(vc2, cache), download(vc1, cache));
}

// GEMM against the matvec, run once per token
static void test_gemm(int T, int rows, int cols, bool half, bool add) {
    auto W = random_vec(static_cast<size_t>(rows) * cols);
    if (half) for (float& w : W) w = __half2float(__float2half(w));
    const auto X = random_vec(static_cast<size_t>(T) * cols);
    const auto y0 = random_vec(static_cast<size_t>(T) * rows);
    DeviceBuffer dW = upload(W), dW16(W.size() * sizeof(__half)), dX = upload(X);
    DeviceBuffer dY = upload(y0), dy1(rows * sizeof(float));
    const void* wp = dW.as();
    if (half) { gpu::f32_to_f16(dW.as<float>(), dW16.as<__half>(), W.size()); wp = dW16.as(); }

    gpu::gemm(dX.as<float>(), wp, dY.as<float>(), T, rows, cols, half, add);

    std::vector<float> ref(static_cast<size_t>(T) * rows);
    for (int t = 0; t < T; ++t) {
        const float* xt = dX.as<float>() + static_cast<size_t>(t) * cols;
        if (half) gpu::matvec(dW16.as<__half>(), xt, dy1.as<float>(), rows, cols);
        else gpu::matvec(dW.as<float>(), xt, dy1.as<float>(), rows, cols);
        const auto r = download(dy1, rows);
        for (int i = 0; i < rows; ++i)
            ref[static_cast<size_t>(t) * rows + i] = r[i] + (add ? y0[static_cast<size_t>(t) * rows + i] : 0.0f);
    }
    char name[64];
    std::snprintf(name, sizeof(name), "gemm %d x %d x %d%s%s", T, rows, cols,
                  half ? " f16" : "", add ? " add" : "");
    check(name, download(dY, ref.size()), ref);
}

// Batched causal attention against one call per token
static void test_attention_batch(int start, int T) {
    const int nh = 16, nkv = 8, hd = 128, max_len = 256;
    const auto q = random_vec(static_cast<size_t>(T) * nh * hd);
    const auto kc = random_vec(static_cast<size_t>(nkv) * max_len * hd);
    const auto vc = random_vec(kc.size());
    DeviceBuffer dq = upload(q), dk = upload(kc), dv = upload(vc);
    DeviceBuffer dout(q.size() * sizeof(float)), dref(q.size() * sizeof(float));
    DeviceBuffer dstart = upload_int(start);

    gpu::attention(dq.as<float>(), dk.as<float>(), dv.as<float>(), dout.as<float>(),
                   dstart.as<int>(), max_len, nh, nkv, hd, T);
    for (int t = 0; t < T; ++t) {
        DeviceBuffer dp = upload_int(start + t);
        const size_t off = static_cast<size_t>(t) * nh * hd;
        gpu::attention(dq.as<float>() + off, dk.as<float>(), dv.as<float>(), dref.as<float>() + off,
                       dp.as<int>(), max_len, nh, nkv, hd, 1);
    }
    char name[64];
    std::snprintf(name, sizeof(name), "attention batch start %d, %d tokens", start, T);
    check(name, download(dout, q.size()), download(dref, q.size()));
}

// Batched fused norm/RoPE/store against one call per token
static void test_qk_batch(int start, int T) {
    const int nh = 16, nkv = 8, hd = 128, max_len = 256;
    const float theta = 1000000.0f, eps = 1e-6f;
    const auto q = random_vec(static_cast<size_t>(T) * nh * hd);
    const auto k = random_vec(static_cast<size_t>(T) * nkv * hd), v = random_vec(k.size());
    const auto qw = random_vec(hd), kw = random_vec(hd);
    const size_t cache = static_cast<size_t>(nkv) * max_len * hd;
    const std::vector<float> zeros(cache, 0.0f);
    DeviceBuffer dqw = upload(qw), dkw = upload(kw), dk = upload(k), dv = upload(v);

    DeviceBuffer q1 = upload(q), kc1 = upload(zeros), vc1 = upload(zeros), dstart = upload_int(start);
    gpu::qk_norm_rope_store(q1.as<float>(), dk.as<float>(), dv.as<float>(), dqw.as<float>(),
                            dkw.as<float>(), kc1.as<float>(), vc1.as<float>(), dstart.as<int>(),
                            nh, nkv, hd, max_len, T, theta, eps);

    DeviceBuffer q2 = upload(q), kc2 = upload(zeros), vc2 = upload(zeros);
    for (int t = 0; t < T; ++t) {
        DeviceBuffer dp = upload_int(start + t);
        gpu::qk_norm_rope_store(q2.as<float>() + static_cast<size_t>(t) * nh * hd,
                                dk.as<float>() + static_cast<size_t>(t) * nkv * hd,
                                dv.as<float>() + static_cast<size_t>(t) * nkv * hd,
                                dqw.as<float>(), dkw.as<float>(), kc2.as<float>(), vc2.as<float>(),
                                dp.as<int>(), nh, nkv, hd, max_len, 1, theta, eps);
    }
    check("qk batch: q", download(q1, q.size()), download(q2, q.size()));
    check("qk batch: k cache", download(kc1, cache), download(kc2, cache));
    check("qk batch: v cache", download(vc1, cache), download(vc2, cache));
}


int main() {
    test_matvec(64, 1024);
    test_matvec(3072, 1024);
    test_matvec(1024, 3072);
    test_matvec(37, 1001);          // odd sizes use the slow path
    test_rms_norm(1, 1024);
    test_rms_norm(24, 128);         // per-head norm
    test_rms_norm(3, 1000);
    test_rope(16, 128, 0);
    test_rope(16, 128, 1500);
    test_elementwise(3072);
    test_elementwise(1001);
    test_attention(1);
    test_attention(5);
    test_attention(64);
    test_argmax(151936, -1);
    test_argmax(151936, 150000);     // tie: the earlier position must win
    test_argmax(100, -1);
    test_matvec_f16(3072, 1024);
    test_matvec_f16(1024, 3072);
    test_matvec_f16(37, 1001);       // odd size: slow path
    test_matvec_multi();
    test_gate_up_silu(false);
    test_gate_up_silu(true);
    test_qk_fused(0);
    test_qk_fused(37);
    test_gemm(128, 2048, 1024, false, false);
    test_gemm(128, 1024, 3072, true, true);
    test_gemm(37, 100, 1000, true, false);       // sizes that don't fill whole tiles
    test_gemm(1, 3072, 1024, false, false);
    test_attention_batch(0, 20);
    test_attention_batch(50, 33);
    test_qk_batch(0, 5);
    test_qk_batch(40, 17);
    std::printf(ok ? "PASS\n\n" : "FAIL\n\n");

    bench_matvec(1024, 1024);       // attn_k, attn_v
    bench_matvec(3072, 1024);       // ffn_gate, ffn_up
    bench_matvec(1024, 3072);       // ffn_down
    bench_matvec(151936, 1024);     // output
    return ok ? 0 : 1;
}