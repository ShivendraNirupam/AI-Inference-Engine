#include "cpu_engine/kernel.h"
#include "cpu_engine/thread_pool.h"
#include <memory>
#include <omp.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <chrono>

static std::unique_ptr<ThreadPool> pool = std::make_unique<ThreadPool>(4);

void set_threads(int n) {
    n = std::max(1, n);
    pool = std::make_unique<ThreadPool>(n);
    omp_set_num_threads(n);          // still used by quantize_q8
}

// Calls fn(r) for every row, split evenly across the threads
template <typename F>
static void parallel_rows(size_t rows, F fn) {
    pool->run([&](int id, int n) {
        const size_t t = static_cast<size_t>(id), nt = static_cast<size_t>(n);
        const size_t end = rows * (t + 1) / nt;
        for (size_t r = rows * t / nt; r < end; ++r) fn(r);
    });
}

static inline float hsum(__m256 v) {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_shuffle_ps(x, x, 1));
    return _mm_cvtss_f32(x);
}

float dot(const float* a, const float* b, size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    float sum = hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < n; ++i) sum += a[i] * b[i];   // leftovers
    return sum;
}

void matvec(const float* W, const float* x, float* y, size_t rows, size_t cols) {
    parallel_rows(rows, [&](size_t r) { y[r] = dot(W + r * cols, x, cols); });
}

static constexpr size_t BLOCK = 32;
static inline uint16_t to_half(float v) { return _cvtss_sh(v, 0); }
static inline float from_half(uint16_t v) { return _cvtsh_ss(v); }

static inline __m128 load_scales(const uint16_t* s) {
    return _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s)));
}

float Matrix::scale_at(size_t i) const { return from_half(scale[i]); }

static void quantize_row(const float* x, int8_t* q, float* scale, size_t n) {
    const __m256 no_sign = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (size_t b = 0; b < n / BLOCK; ++b) {
        const float* p = x + b * BLOCK;
        const __m256 v0 = _mm256_loadu_ps(p),      v1 = _mm256_loadu_ps(p + 8);
        const __m256 v2 = _mm256_loadu_ps(p + 16), v3 = _mm256_loadu_ps(p + 24);

        const __m256 m = _mm256_max_ps(
            _mm256_max_ps(_mm256_and_ps(v0, no_sign), _mm256_and_ps(v1, no_sign)),
            _mm256_max_ps(_mm256_and_ps(v2, no_sign), _mm256_and_ps(v3, no_sign)));
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
        const float amax = _mm_cvtss_f32(h);

        scale[b] = amax / 127.0f;
        const __m256 inv = _mm256_set1_ps(amax > 0.0f ? 127.0f / amax : 0.0f);

        const __m256i i01 = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, inv)),
                                               _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv)));
        const __m256i i23 = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, inv)),
                                               _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv)));
        const __m256i out = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(i01, i23), order);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + b * BLOCK), out);
    }
}

static constexpr size_t PREFETCH = 1024;   // bytes ahead; we'll tune this

static inline __m256 block_q8(const int8_t* a, const int8_t* b) {
    const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    // maddubs needs unsigned * signed, so use |a| * (b with a's sign)
    const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(va, va),
                                             _mm256_sign_epi8(vb, va));
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, _mm256_set1_epi16(1)));
}

static float dot_q8(const int8_t* a, const uint16_t* sa,
                    const int8_t* b, const float* sb, size_t blocks) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 4 <= blocks; i += 4) {
        const int8_t* pa = a + i * BLOCK;
        const int8_t* pb = b + i * BLOCK;
        _mm_prefetch(reinterpret_cast<const char*>(pa + PREFETCH), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pa + PREFETCH + 64), _MM_HINT_T0);
        const __m128 sc = _mm_mul_ps(load_scales(sa + i), _mm_loadu_ps(sb + i));
        s0 = _mm256_fmadd_ps(block_q8(pa,      pb),
                             _mm256_broadcastss_ps(sc), s0);
        s1 = _mm256_fmadd_ps(block_q8(pa + 32, pb + 32),
                             _mm256_broadcastss_ps(_mm_shuffle_ps(sc, sc, 0x55)), s1);
        s2 = _mm256_fmadd_ps(block_q8(pa + 64, pb + 64),
                             _mm256_broadcastss_ps(_mm_shuffle_ps(sc, sc, 0xAA)), s2);
        s3 = _mm256_fmadd_ps(block_q8(pa + 96, pb + 96),
                             _mm256_broadcastss_ps(_mm_shuffle_ps(sc, sc, 0xFF)), s3);
    }
    for (; i < blocks; ++i)
        s0 = _mm256_fmadd_ps(block_q8(a + i * BLOCK, b + i * BLOCK),
                             _mm256_set1_ps(from_half(sa[i]) * sb[i]), s0);
    return hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

void quantize_q8(Matrix& m) {
    if (m.cols % BLOCK != 0) throw std::runtime_error("columns must be a multiple of 32");
    const size_t blocks = m.cols / BLOCK;
    m.q8.resize(m.rows * m.cols);
    m.scale.resize(m.rows * blocks);
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < m.rows; ++r) {
        std::vector<float> s(blocks);
        quantize_row(m.f32 + r * m.cols, &m.q8[r * m.cols], s.data(), m.cols);
        for (size_t b = 0; b < blocks; ++b) m.scale[r * blocks + b] = to_half(s[b]);
    }
}

static inline int q4_code(float v, float inv) {
    const long n = std::lrint(v * inv);
    return static_cast<int>(std::min(7L, std::max(-8L, n)));
}

void quantize_q4(Matrix& m) {
    if (m.cols % BLOCK != 0) throw std::runtime_error("columns must be a multiple of 32");
    const size_t blocks = m.cols / BLOCK;
    m.q4.resize(m.rows * blocks * 16);
    m.scale.resize(m.rows * blocks);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < m.rows * blocks; ++i) {
        const float* p = m.f32 + i * BLOCK;
        float big = 0.0f;                             
        for (size_t j = 0; j < BLOCK; ++j)
            if (std::fabs(p[j]) > std::fabs(big)) big = p[j];

        float best_inv = 0.0f, best_scale = 0.0f, best_gain = 0.0f;
        for (int k = 0; k <= 20 && big != 0.0f; ++k) {
            const float inv = -8.0f / (big * (0.70f + 0.02f * static_cast<float>(k)));
            float xl = 0.0f, ll = 0.0f;
            for (size_t j = 0; j < BLOCK; ++j) {
                const float l = static_cast<float>(q4_code(p[j], inv));
                const float w = 1.0f;                  
                xl += w * p[j] * l;
                ll += w * l * l;
            }
            
            if (ll > 0.0f && xl * xl / ll > best_gain) {
                best_gain = xl * xl / ll;
                best_inv = inv;
                best_scale = xl / ll;
            }
        }
        m.scale[i] = to_half(best_scale);

        for (size_t j = 0; j < 16; ++j) {
            const int lo = q4_code(p[j], best_inv) + 8;
            const int hi = q4_code(p[j + 16], best_inv) + 8;
            m.q4[i * 16 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

static inline __m256 block_q4(const uint8_t* a, const int8_t* b) {
    // Unpack 16 bytes into 32 weights, then shift 0..15 down to -8..7
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
    __m256i va = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
    va = _mm256_and_si256(va, _mm256_set1_epi8(15));
    va = _mm256_sub_epi8(va, _mm256_set1_epi8(8));
    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(va, va),
                                             _mm256_sign_epi8(vb, va));
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, _mm256_set1_epi16(1)));
}

static float dot_q4(const uint8_t* a, const uint16_t* sa,
                    const int8_t* b, const float* sb, size_t blocks) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 4 <= blocks; i += 4) {
        const uint8_t* pa = a + i * 16;
        const int8_t* pb = b + i * BLOCK;
        _mm_prefetch(reinterpret_cast<const char*>(pa + PREFETCH), _MM_HINT_T0);
        const __m128 sc = _mm_mul_ps(load_scales(sa + i), _mm_loadu_ps(sb + i));
        s0 = _mm256_fmadd_ps(block_q4(pa,      pb),
                             _mm256_broadcastss_ps(sc), s0);
        s1 = _mm256_fmadd_ps(block_q4(pa + 16, pb + 32),
                             _mm256_broadcastss_ps(_mm_shuffle_ps(sc, sc, 0x55)), s1);
        s2 = _mm256_fmadd_ps(block_q4(pa + 32, pb + 64),
                             _mm256_broadcastss_ps(_mm_shuffle_ps(sc, sc, 0xAA)), s2);
        s3 = _mm256_fmadd_ps(block_q4(pa + 48, pb + 96),
                             _mm256_broadcastss_ps(_mm_shuffle_ps(sc, sc, 0xFF)), s3);
    }
    for (; i < blocks; ++i) {                          // leftover blocks
        const float scale = from_half(sa[i]) * sb[i];
        s0 = _mm256_fmadd_ps(block_q4(a + i * 16, b + i * BLOCK),
                             _mm256_set1_ps(scale), s0);
    }
    return hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

Prof prof;

static void dot_q8_x4(const int8_t* a, const uint16_t* sa, const int8_t* b, size_t stride,
                      const float* sb, size_t blocks, float* out) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (size_t i = 0; i < blocks; ++i) {
        // The weights are loaded and prepared once, then used 4 times
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i * BLOCK));
        const __m256i abs_a = _mm256_sign_epi8(va, va);
        auto part = [&](size_t t) {
            const __m256i vb = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(b + t * stride + i * BLOCK));
            const __m256i p16 = _mm256_maddubs_epi16(abs_a, _mm256_sign_epi8(vb, va));
            return _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones));
        };
        const __m128 sc = _mm_mul_ps(_mm_set1_ps(from_half(sa[i])), _mm_loadu_ps(sb + i * 4));
        s0 = _mm256_fmadd_ps(part(0), _mm256_broadcastss_ps(sc), s0);
        s1 = _mm256_fmadd_ps(part(1), _mm256_broadcastss_ps(_mm_shuffle_ps(sc, sc, 0x55)), s1);
        s2 = _mm256_fmadd_ps(part(2), _mm256_broadcastss_ps(_mm_shuffle_ps(sc, sc, 0xAA)), s2);
        s3 = _mm256_fmadd_ps(part(3), _mm256_broadcastss_ps(_mm_shuffle_ps(sc, sc, 0xFF)), s3);
    }
    const __m256 t = _mm256_hadd_ps(_mm256_hadd_ps(s0, s1), _mm256_hadd_ps(s2, s3));
    _mm_storeu_ps(out, _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1)));
}

static void mul_impl(const Matrix& m, const float* x, float* y, size_t T) {
    const size_t rows = m.rows, cols = m.cols, blocks = cols / BLOCK;

    if (m.q8.empty() && m.q4.empty()) {
        parallel_rows(rows, [&](size_t r) {
            for (size_t t = 0; t < T; ++t)
                y[t * rows + r] = dot(m.f32 + r * cols, x + t * cols, cols);
        });
        return;
    }

    static std::vector<int8_t> xq;
    static std::vector<float> xs, xs4;
    xq.resize(T * cols);
    xs.resize(T * blocks);
    for (size_t t = 0; t < T; ++t)
        quantize_row(x + t * cols, &xq[t * cols], &xs[t * blocks], cols);

    if (!m.q4.empty()) {
        parallel_rows(rows, [&](size_t r) {
            for (size_t t = 0; t < T; ++t)
                y[t * rows + r] = dot_q4(&m.q4[r * blocks * 16], &m.scale[r * blocks],
                                         &xq[t * cols], &xs[t * blocks], blocks);
        });
        return;
    }
        if (T < 4) {                                       // writing: one token at a time
        parallel_rows(rows, [&](size_t r) {
            for (size_t t = 0; t < T; ++t)
                y[t * rows + r] = dot_q8(&m.q8[r * cols], &m.scale[r * blocks],
                                         &xq[t * cols], &xs[t * blocks], blocks);
        });
        return;
    }

    const size_t T4 = T / 4 * 4;                      
    xs4.resize(T4 * blocks);
    for (size_t t = 0; t < T4; t += 4)
        for (size_t i = 0; i < blocks; ++i)
            for (size_t j = 0; j < 4; ++j)
                xs4[t * blocks + i * 4 + j] = xs[(t + j) * blocks + i];

    const size_t tile = 32;
    parallel_rows((rows + tile - 1) / tile, [&](size_t c) {
        const size_t r0 = c * tile, r1 = std::min(rows, r0 + tile);
        for (size_t t0 = 0; t0 < T4; t0 += 16)
            for (size_t r = r0; r < r1; ++r)
                for (size_t t = t0; t < std::min(T4, t0 + 16); t += 4) {
                    float o[4];
                    dot_q8_x4(&m.q8[r * cols], &m.scale[r * blocks], &xq[t * cols], cols,
                              &xs4[t * blocks], blocks, o);
                    for (size_t j = 0; j < 4; ++j) y[(t + j) * rows + r] = o[j];
                }
        for (size_t t = T4; t < T; ++t)               
            for (size_t r = r0; r < r1; ++r)
                y[t * rows + r] = dot_q8(&m.q8[r * cols], &m.scale[r * blocks],
                                         &xq[t * cols], &xs[t * blocks], blocks);
    });
}

void mul(const Matrix& m, const float* x, float* y, size_t T) {
    const auto t0 = std::chrono::steady_clock::now();
    mul_impl(m, x, y, T);
    prof.mul_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++prof.calls;
}

void axpy(float a, const float* x, float* y, size_t n) {
    const __m256 va = _mm256_set1_ps(a);
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; ++i) y[i] += a * x[i];
}

void parallel_for(size_t n, const std::function<void(size_t)>& fn) {
    parallel_rows(n, [&](size_t i) { fn(i); });
}