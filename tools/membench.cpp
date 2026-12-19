#include "cpu_engine/kernel.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <omp.h>
#include <vector>

int main() {
    const size_t CHUNK = 1 << 16, CHUNKS = 1 << 12;      // 1 GiB of floats
    std::vector<float> a(CHUNK * CHUNKS, 1.0f);
    const double gb = static_cast<double>(a.size() * sizeof(float)) / 1e9;

    for (int threads : {1, 2, 4, 6, 8}) {
        omp_set_num_threads(threads);
        double best = 0, total = 0;
        for (int rep = 0; rep < 5; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            #pragma omp parallel for schedule(static) reduction(+ : total)
            for (size_t c = 0; c < CHUNKS; ++c) {
                const float* p = &a[c * CHUNK];
                total += dot(p, p, CHUNK);
            }
            const std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;
            best = std::max(best, gb / dt.count());
        }
        std::printf("%d threads: %.1f GB/s  (check %.0f)\n", threads, best, total);
    }
}