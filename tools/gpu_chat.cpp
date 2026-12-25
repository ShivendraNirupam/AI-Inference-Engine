#define NOMINMAX
#include "cpu_engine/gguf.h"
#include "cpu_engine/tokenizer.h"
#include "gpu_engine/model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include <windows.h>

// Picks randomly among the most likely tokens
static int32_t sample(const float* logits, int vocab, std::mt19937& rng) {
    const int top_k = 20;
    const float temperature = 0.7f, top_p = 0.8f;
    std::vector<int32_t> ids(vocab);
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + top_k, ids.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });

    std::vector<float> p(top_k);
    float sum = 0;
    for (int i = 0; i < top_k; ++i) {
        p[i] = std::exp((logits[ids[i]] - logits[ids[0]]) / temperature);
        sum += p[i];
    }
    float kept = 0;
    int n = 0;
    while (n < top_k && kept < top_p * sum) kept += p[n++];
    float r = std::uniform_real_distribution<float>(0.0f, kept)(rng);
    for (int i = 0; i < n; ++i)
        if ((r -= p[i]) <= 0) return ids[i];
    return ids[0];
}

// False if the text ends in the middle of a UTF-8 character
static bool complete(const std::string& s) {
    for (size_t back = 1; back <= 4 && back <= s.size(); ++back) {
        const unsigned char b = static_cast<unsigned char>(s[s.size() - back]);
        if ((b & 0xC0) == 0x80) continue;
        const size_t need = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1;
        return back >= need;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: gpu_chat <model.gguf> [--greedy]\n");
        return 1;
    }
    SetConsoleOutputCP(CP_UTF8);
    try {
        const std::string mode = argc > 2 ? argv[2] : "";
        const bool greedy = mode == "--greedy";
        const int max_len = 2048;

        std::printf("Loading...\n");
        GgufFile g(argv[1]);
        Tokenizer tok(g);
        const bool half = mode != "--f32";
        GpuModel model(g, max_len, half);
        const int vocab = model.config().vocab;
        std::mt19937 rng(std::random_device{}());

        const int32_t im_start = tok.special("<|im_start|>"), im_end = tok.special("<|im_end|>");
        const int32_t end_text = tok.special("<|endoftext|>");
        const int32_t think = tok.special("<think>"), end_think = tok.special("</think>");

        std::printf("Ready (GPU). Type a message, /clear to start over, or /exit to quit.\n");
        std::string line;
        while (std::printf("\n> "), std::fflush(stdout), std::getline(std::cin, line)) {
            if (line == "/exit" || line == "exit") break;
            if (line == "/clear") { model.reset(); continue; }
            if (line.empty()) continue;

            std::vector<int32_t> ids;
            auto add = [&](const std::string& s) {
                for (int32_t id : tok.encode(s)) ids.push_back(id);
            };
            if (model.len() > 0) { ids.push_back(im_end); add("\n"); }
            ids.push_back(im_start); add("user\n" + line); ids.push_back(im_end); add("\n");
            ids.push_back(im_start); add("assistant\n");
            ids.push_back(think); add("\n\n"); ids.push_back(end_think); add("\n\n");

            if (model.len() + static_cast<int>(ids.size()) >= max_len) {
                std::printf("[conversation is full, use /clear]\n");
                continue;
            }
            for (int32_t id : ids) model.forward(id);

            std::string pending;
            int count = 0;
            const auto t0 = std::chrono::steady_clock::now();
            while (true) {
                const int32_t next = greedy ? model.argmax() : sample(model.logits(), vocab, rng);
                if (next == im_end || next == end_text) break;
                pending += tok.decode(next);
                if (complete(pending)) {
                    std::fwrite(pending.data(), 1, pending.size(), stdout);
                    std::fflush(stdout);
                    pending.clear();
                }
                if (model.len() == max_len) { std::printf("\n[conversation is full]"); break; }
                model.forward(next);
                ++count;
            }
            const std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;
            std::printf("\n[%d tokens, %.1f tok/s]\n", count, count / dt.count());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}