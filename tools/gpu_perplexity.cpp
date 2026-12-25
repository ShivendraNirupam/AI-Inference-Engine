#include "cpu_engine/gguf.h"
#include "gpu_engine/model.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <vector>

// Average surprise at the next token, in chunks of 512 with a fresh context each time
static double evaluate(GpuModel& m, const std::vector<int32_t>& tokens, size_t chunk) {
    const int vocab = m.config().vocab;
    double nll = 0;
    size_t n = 0;
    for (size_t c = 0; c + chunk <= tokens.size(); c += chunk) {
        m.reset();
        for (size_t i = 0; i + 1 < chunk; ++i) {
            m.forward(tokens[c + i]);
            const float* z = m.logits();
            const float best = *std::max_element(z, z + vocab);
            double sum = 0;
            for (int j = 0; j < vocab; ++j) sum += std::exp(static_cast<double>(z[j] - best));
            nll += std::log(sum) - static_cast<double>(z[tokens[c + i + 1]] - best);
            ++n;
        }
    }
    return std::exp(nll / static_cast<double>(n));
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: gpu_perplexity <model.gguf> <tokens.bin>\n");
        return 1;
    }
    try {
        std::ifstream f(argv[2], std::ios::binary);
        std::vector<int32_t> tokens;
        int32_t id;
        while (f.read(reinterpret_cast<char*>(&id), sizeof(id))) tokens.push_back(id);
        const size_t chunk = 512;
        if (tokens.size() < chunk) throw std::runtime_error("need at least 512 tokens");

        GgufFile g(argv[1]);
        double base = 0;
        for (bool half : {false, true}) {
            double ppl;
            {
                GpuModel m(g, static_cast<int>(chunk), half);   // freed at the end of this block
                ppl = evaluate(m, tokens, chunk);
            }
            if (!half) base = ppl;
            std::printf("%s: perplexity %.3f (%+.2f%%)\n", half ? "FP16" : "FP32",
                        ppl, 100 * (ppl / base - 1));
            std::fflush(stdout);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}