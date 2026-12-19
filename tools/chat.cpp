#include "cpu_engine/gguf.h"
#include "cpu_engine/kernel.h"
#include "cpu_engine/model.h"
#include "cpu_engine/tokenizer.h"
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
static int32_t sample(const std::vector<float>& logits, std::mt19937& rng) {
    const size_t top_k = 20;
    const float temperature = 0.7f, top_p = 0.8f;
    std::vector<int32_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    auto score = [&](int32_t i) { return logits[static_cast<size_t>(i)]; };
    std::partial_sort(ids.begin(), ids.begin() + top_k, ids.end(),
                      [&](int32_t a, int32_t b) { return score(a) > score(b); });

    std::vector<float> p(top_k);
    float sum = 0;
    for (size_t i = 0; i < top_k; ++i) {
        p[i] = std::exp((score(ids[i]) - score(ids[0])) / temperature);
        sum += p[i];
    }
    float kept = 0;
    size_t n = 0;
    while (n < top_k && kept < top_p * sum) kept += p[n++];   // drop the unlikely tail
    float r = std::uniform_real_distribution<float>(0.0f, kept)(rng);
    for (size_t i = 0; i < n; ++i)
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
        std::fprintf(stderr, "usage: chat <model.gguf> [--q4 | --mix | --f32]\n");
        return 1;
    }
    SetConsoleOutputCP(CP_UTF8);
    try {
        int bits = 8;
        std::vector<std::string> keep8;
        const std::string mode = argc > 2 ? argv[2] : "";
        if (mode == "--q4") bits = 4;
        if (mode == "--f32") bits = 32;
        if (mode == "--mix") { bits = 4; keep8 = {".attn_v.", ".attn_k.", ".ffn_down."}; }

        std::printf("Loading...\n");
        GgufFile g(argv[1]);
        Tokenizer tok(g);
        Model model(g, bits, keep8);
        KVCache cache(model.config(), 2048);           // about 470 MB
        std::mt19937 rng(std::random_device{}());

        const int32_t im_start = tok.special("<|im_start|>"), im_end = tok.special("<|im_end|>");
        const int32_t end_text = tok.special("<|endoftext|>");
        const int32_t think = tok.special("<think>"), end_think = tok.special("</think>");

        std::printf("Ready. Type a message, /clear to start over, or /exit to quit.\n");
        std::string line;
        while (std::printf("\n> "), std::fflush(stdout), std::getline(std::cin, line)) {
            if (line == "/exit") break;
            if (line == "/clear") { cache.len = 0; continue; }
            if (line.empty()) continue;

            std::vector<int32_t> ids;
            auto add = [&](const std::string& s) {
                for (int32_t id : tok.encode(s)) ids.push_back(id);
            };
            if (cache.len > 0) { ids.push_back(im_end); add("\n"); }   // close the last reply
            ids.push_back(im_start); add("user\n" + line); ids.push_back(im_end); add("\n");
            ids.push_back(im_start); add("assistant\n");
            ids.push_back(think); add("\n\n"); ids.push_back(end_think); add("\n\n");  // skip thinking

            if (ids.size() >= cache.max_len - cache.len) {
                std::printf("[conversation is full, use /clear]\n");
                continue;
            }

            std::vector<float> logits = model.forward(ids, cache);
            std::string pending;
            int count = 0;
            const auto t0 = std::chrono::steady_clock::now();
            while (true) {
                const int32_t next = sample(logits, rng);
                if (next == im_end || next == end_text) break;
                pending += tok.decode(next);
                if (complete(pending)) {
                    std::fwrite(pending.data(), 1, pending.size(), stdout);
                    std::fflush(stdout);
                    pending.clear();
                }
                if (cache.len == cache.max_len) { std::printf("\n[conversation is full]"); break; }
                logits = model.forward({next}, cache);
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