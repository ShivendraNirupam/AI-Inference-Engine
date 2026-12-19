#include "cpu_engine/gguf.h"
#include "cpu_engine/model.h"
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

static int32_t argmax(const std::vector<float>& v) {
    return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: cpu_engine <model.gguf> <new tokens> [--verify] <token ids...>\n");
        return 1;
    }
    try {
        const int n_new = std::stoi(argv[2]);
        if (n_new < 1) throw std::runtime_error("new tokens must be at least 1");
        bool verify = false;
        int bits = 32;
        std::vector<std::string> keep8;
        std::vector<int32_t> prompt;
        for (int i = 3; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--verify") verify = true;
            else if (a == "-t" && i + 1 < argc) set_threads(std::stoi(argv[++i]));
            else if (a == "--q8") bits = 8;
            else if (a == "--q4") bits = 4;
            else if (a == "--mix") { bits = 4; keep8 = {".attn_v.", ".attn_k.", ".ffn_down."}; }
            else prompt.push_back(std::stoi(a));
        }
        if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma"))
            throw std::runtime_error("this CPU does not support AVX2/FMA");

        GgufFile g(argv[1]);
        Model model(g, bits, keep8);
        const int32_t eos = static_cast<int32_t>(g.get_uint("tokenizer.ggml.eos_token_id"));
        KVCache cache(model.config(), prompt.size() + static_cast<size_t>(n_new));

        // Prefill: the whole prompt at once
        const auto t0 = Clock::now();
        std::vector<float> logits = model.forward(prompt, cache);
        const auto t1 = Clock::now();
        const Prof pp = prof;

        std::ofstream f("logits.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(logits.data()),
                static_cast<std::streamsize>(logits.size() * sizeof(float)));
        f.close();

        // Decode: one token at a time
        std::vector<int32_t> out;
        int steps = 0;
        const auto t2 = Clock::now();
        prof = {};
        while (true) {
            const int32_t next = argmax(logits);
            if (next == eos) break;
            out.push_back(next);
            if (static_cast<int>(out.size()) == n_new) break;
            logits = model.forward({next}, cache);
            ++steps;
        }
        const auto t3 = Clock::now();
        const Prof p = prof;
        for (int32_t id : out) std::printf("%d ", id);

        const double pre = seconds(t0, t1), dec = seconds(t2, t3);
        std::printf("\nprefill: %zu tokens, %.2f s, %.2f tok/s\n",
                    prompt.size(), pre, static_cast<double>(prompt.size()) / pre);
        std::printf("prefill split: mul %.2f s, other %.2f s\n",
                    pp.mul_seconds, pre - pp.mul_seconds);
        if (steps > 0)
            std::printf("decode:  %d tokens, %.2f s, %.2f tok/s\n", steps, dec, steps / dec);
                
        if (steps > 0)
            std::printf("per token: mul %.2f ms, other %.2f ms, %zu mul calls\n",
                        1000 * p.mul_seconds / steps,
                        1000 * (dec - p.mul_seconds) / steps,
                        p.calls / static_cast<size_t>(steps));
        
        if (verify) {
            std::vector<int32_t> seq = prompt;
            for (size_t i = 0; i < out.size(); ++i) {
                const int32_t expected = argmax(model.forward(seq));
                if (expected != out[i]) {
                    std::printf("FAIL at token %zu: cached %d, uncached %d\n", i, out[i], expected);
                    return 1;
                }
                seq.push_back(expected);
            }
            std::printf("PASS: cached and uncached tokens match\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}