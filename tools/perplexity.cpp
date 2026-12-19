#include "cpu_engine/gguf.h"
#include "cpu_engine/model.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Result {
    std::vector<double> nll;      // surprise at each position
    std::vector<int32_t> top;     // favourite token at each position
};

static Result evaluate(const Model& model, const std::vector<int32_t>& tokens) {
    const size_t chunk = 512;
    Result r;
    for (size_t c = 0; c + chunk <= tokens.size(); c += chunk) {
        KVCache cache(model.config(), chunk);
        for (size_t i = 0; i + 1 < chunk; ++i) {
            const std::vector<float> z = model.forward({tokens[c + i]}, cache);
            const auto best = std::max_element(z.begin(), z.end());
            double sum = 0;
            for (float v : z) sum += std::exp(static_cast<double>(v - *best));
            const float actual = z[static_cast<size_t>(tokens[c + i + 1])];
            r.nll.push_back(std::log(sum) - static_cast<double>(actual - *best));
            r.top.push_back(static_cast<int32_t>(best - z.begin()));
        }
    }
    return r;
}

static void report(const char* name, const Result& r, const Result& base) {
    const size_t count = r.nll.size();
    const double n = static_cast<double>(count);
    double total = 0, diff = 0, var = 0, same = 0;
    for (size_t i = 0; i < count; ++i) {
        total += r.nll[i];
        diff += r.nll[i] - base.nll[i];
        same += r.top[i] == base.top[i];
    }
    diff /= n;
    for (size_t i = 0; i < count; ++i) {
        const double e = r.nll[i] - base.nll[i] - diff;
        var += e * e;
    }
    const double margin = 1.96 * std::sqrt(var / n / n);
    std::printf("%-22s ppl %.3f  %+6.2f%% (+/- %.2f)  same top %.1f%%\n", name,
                std::exp(total / n), 100 * (std::exp(diff) - 1),
                100 * std::exp(diff) * margin, 100 * same / n);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: perplexity <model.gguf> <tokens.bin>\n");
        return 1;
    }
    try {
        std::ifstream f(argv[2], std::ios::binary);
        std::vector<int32_t> tokens;
        int32_t id;
        while (f.read(reinterpret_cast<char*>(&id), sizeof(id))) tokens.push_back(id);
        if (tokens.size() < 512) throw std::runtime_error("need at least 512 tokens");

        GgufFile g(argv[1]);
        const Result base = evaluate(Model(g, 32), tokens);
        report("F32", base, base);
        report("int8", evaluate(Model(g, 8), tokens), base);
        report("int4", evaluate(Model(g, 4), tokens), base);

        report("mix v+down", evaluate(Model(g, 4, {".attn_v.", ".ffn_down."}), tokens), base);
        report("mix v+k+down",
               evaluate(Model(g, 4, {".attn_v.", ".attn_k.", ".ffn_down."}), tokens), base);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}