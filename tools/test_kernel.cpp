#include "cpu_engine/kernel.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    bool ok = true;

    for (size_t cols : {32, 64, 96, 160, 1024, 2048, 3072}) {
        const size_t rows = 64, blocks = cols / 32;
        std::vector<float> w(rows * cols), x(cols), y(rows);
        for (float& v : w) v = dist(rng);
        for (float& v : x) v = dist(rng);

        Matrix m;                       // the weights
        m.rows = rows; m.cols = cols; m.f32 = w.data();
        quantize_q8(m);
        Matrix q;                       // the input, quantized the same way
        q.rows = 1; q.cols = cols; q.f32 = x.data();
        quantize_q8(q);

        std::vector<float> xs(blocks);
        for (size_t b = 0; b < blocks; ++b) {
            float big = 0;
            for (size_t j = 0; j < 32; ++j) big = std::max(big, std::fabs(x[b * 32 + j]));
            xs[b] = big / 127.0f;
        }

        mul(m, x.data(), y.data());     // fast version

        double worst = 0;
        for (size_t r = 0; r < rows; ++r) {
            double ref = 0, size = 0;
            for (size_t b = 0; b < blocks; ++b) {
                int sum = 0;
                for (size_t j = 0; j < 32; ++j)
                    sum += m.q8[r * cols + b * 32 + j] * q.q8[b * 32 + j];
                    const double term = static_cast<double>(sum) * m.scale_at(r * blocks + b) * xs[b];
                ref += term;
                size += std::fabs(term);
            }
            worst = std::max(worst, std::fabs(y[r] - ref) / (size + 1e-9));
        }
        const bool pass = worst < 1e-5;
        ok = ok && pass;
        std::printf("cols %4zu: error %.2e %s\n", cols, worst, pass ? "ok" : "WRONG");

                Matrix m4;
        m4.rows = rows; m4.cols = cols; m4.f32 = w.data();
        quantize_q4(m4);
        mul(m4, x.data(), y.data());
        double worst4 = 0;
        for (size_t r = 0; r < rows; ++r) {
            double ref = 0, size = 0;
            for (size_t b = 0; b < blocks; ++b) {
                int sum = 0;
                for (size_t j = 0; j < 32; ++j) {
                    const int byte = m4.q4[(r * blocks + b) * 16 + j % 16];
                    sum += ((j < 16 ? byte & 15 : byte >> 4) - 8) * q.q8[b * 32 + j];
                }
                const double term = static_cast<double>(sum) * m4.scale_at(r * blocks + b) * xs[b];
                ref += term;
                size += std::fabs(term);
            }
            worst4 = std::max(worst4, std::fabs(y[r] - ref) / (size + 1e-9));
        }
        ok = ok && worst4 < 1e-5;
        std::printf("   int4: error %.2e %s\n", worst4, worst4 < 1e-5 ? "ok" : "WRONG");

        const size_t T = 23;
        std::vector<float> xb(T * cols), yb(T * rows);
        for (float& v : xb) v = dist(rng);
        mul(m, xb.data(), yb.data(), T);
        double worst_b = 0;
        for (size_t t = 0; t < T; ++t) {
            mul(m, &xb[t * cols], y.data());
            for (size_t r = 0; r < rows; ++r)
                worst_b = std::max(worst_b, std::fabs(static_cast<double>(yb[t * rows + r]) - y[r]));
        }
        ok = ok && worst_b < 1e-3;
        std::printf("   batch: difference %.2e %s\n", worst_b, worst_b < 1e-3 ? "ok" : "WRONG");
    }
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}