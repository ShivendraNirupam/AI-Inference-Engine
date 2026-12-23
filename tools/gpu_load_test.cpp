#include "cpu_engine/gguf.h"
#include "gpu_engine/weights.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: gpu_load_test <model.gguf>\n");
        return 1;
    }
    try {
        CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
        size_t free_before = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_before, &total));

        GgufFile g(argv[1]);
        const auto t0 = std::chrono::steady_clock::now();
        GpuWeights w(g);
        const std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;

        size_t bad = 0; 
        std::vector<uint8_t> back;
        for (const auto& [name, dt2] : w.all()) {
            back.resize(dt2.host->nbytes);
            CUDA_CHECK(cudaMemcpy(back.data(), w.base() + dt2.offset, back.size(), cudaMemcpyDeviceToHost));
            if (std::memcmp(back.data(), dt2.host->data, back.size()) != 0) {
                std::printf("MISMATCH: %S\n", name.c_str());
                ++bad;
            }
        }
        std::printf(bad == 0 ? "PASS: every tensor matches the file\n" : "FAIL\n"):
        return bad == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}