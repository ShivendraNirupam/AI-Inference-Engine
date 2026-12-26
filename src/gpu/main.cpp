#include "cpu_engine/gguf.h"
#include "gpu_engine/model.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: gpu_engine <model.gguf> <new tokens> [--f16] [--host] [--no-graph] <token ids...>\n");
        return 1;
    }
    try {
        const int n_new = std::stoi(argv[2]);
        bool host = false;
        bool half = false;
        bool graph = true;
        bool fused = true;
        bool by_token = false;
        std::vector<int32_t> prompt;
        for (int i = 3; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--host") host = true;
            else if (a == "--f16") half = true;
            else if (a == "--no-graph") graph = false;
            else if (a == "--unfused") fused = false;
            else if (a == "--by-token") by_token = true;
            else prompt.push_back(std::stoi(a));
        }

        GgufFile g(argv[1]);
        GpuModel model(g, 2048, half);
        model.use_graph(graph);
        // Warm up: give the GPU time to raise its clock before anything is timed
        for (int i = 0; i < 300; ++i) {
            if (model.len() == 2047) model.reset();
            model.forward(prompt[0]);
            if (i % 50 == 49) model.argmax();            // waits for the GPU now and then
        }
        model.reset();
        std::printf("weights %s: %zu MB on the GPU\n", half ? "FP16" : "FP32", model.weight_bytes() >> 20);
        const int vocab = model.config().vocab;

        // Prompt: in batches, or one token at a time for comparison
        const auto t0 = Clock::now();
        if (by_token) for (int32_t t : prompt) model.forward(t);
        else model.prefill(prompt);
        const float* z = model.logits();
        const std::chrono::duration<double> pre = Clock::now() - t0;

        std::ofstream f("logits.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(z), static_cast<std::streamsize>(vocab * sizeof(float)));
        f.close();

        std::vector<int> ids(vocab);
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + 5, ids.end(),
                          [&](int a, int b) { return z[a] > z[b]; });
        for (int i = 0; i < 5; ++i) std::printf("%6d  %.4f\n", ids[i], z[ids[i]]);

        // Greedy generation
        std::vector<int32_t> out;
        const auto t1 = Clock::now();
        for (int i = 0; i < n_new; ++i) {
            int32_t next;
            if (host) {
                const float* l = model.logits();
                next = static_cast<int32_t>(std::max_element(l, l + vocab) - l);
            } else {
                next = model.argmax();
            }
            out.push_back(next);
            if (i + 1 == n_new) break;
            model.forward(next);
        }
        const std::chrono::duration<double> dec = Clock::now() - t1;

        for (int32_t id : out) std::printf("%d ", id);
        std::printf("\nnext token chosen on the %s, graph %s, %s\n", host ? "CPU" : "GPU",
                    graph ? "on" : "off", fused ? "fused" : "unfused");
        std::printf("prompt: %zu tokens, %.2f ms per token, %.0f tok/s (%s)\n", prompt.size(),
                    1000 * pre.count() / prompt.size(), prompt.size() / pre.count(),
                    by_token ? "one at a time" : "batched");
        if (n_new > 1)
            std::printf("decode: %d tokens, %.2f ms per token, %.1f tok/s\n",
                        n_new - 1, 1000 * dec.count() / (n_new - 1), (n_new - 1) / dec.count());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}