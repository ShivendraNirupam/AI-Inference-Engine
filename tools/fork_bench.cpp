#include "cpu_engine/thread_pool.h"
#include <chrono>
#include <cstdio>
#include <omp.h>
#include <vector>

int main() {
    const int reps = 20000;
    for (int n : {2, 4, 6, 8}) {
        std::vector<int> count(static_cast<size_t>(n) * 16, 0);
        omp_set_num_threads(n);

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            #pragma omp parallel
            count[static_cast<size_t>(omp_get_thread_num()) * 16]++;
        }
        const std::chrono::duration<double> a = std::chrono::steady_clock::now() - t0;

        ThreadPool pool(n);
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i)
            pool.run([&](int id, int) { count[static_cast<size_t>(id) * 16]++; });
        const std::chrono::duration<double> b = std::chrono::steady_clock::now() - t0;

        std::printf("%d threads: OpenMP %.2f us, pool %.2f us per call (check %d)\n",
                    n, 1e6 * a.count() / reps, 1e6 * b.count() / reps, count[0]);
    }
}