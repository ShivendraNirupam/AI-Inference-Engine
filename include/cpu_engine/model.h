#pragma once
#include "gguf.h"
#include "kernel.h"
#include <vector>

struct Config {
    size_t n_layers, dim, ffn_dim, n_heads, n_kv_heads, head_dim, vocab;
    float rope_theta, rms_eps;
};

struct Layer {
    const float *attn_norm, *q_norm, *k_norm, *ffn_norm;
    Matrix q, k, v, o, gate, up, down;
};

struct KVCache {
    KVCache(const Config& c, size_t max_tokens) 
        : max_len(max_tokens),
          k(c.n_layers, std::vector<float>(max_tokens * c.n_kv_heads * c.head_dim)), 
          v(c.n_layers, std::vector<float>(max_tokens * c.n_kv_heads * c.head_dim)) {}

    size_t max_len;
    size_t len = 0;                        // token store so far
    std::vector<std::vector<float>> k, v; // one buffer per layer
};

class Model {
    public:
        explicit Model(const GgufFile& g, int bits = 32, const std::vector<std::string>& keep8 = {});
        const Config& config() const { return cfg_; }

        // Return the logits for the token after the last one.
        std::vector<float> forward(const std::vector<int32_t>& tokens) const;

        // Process only the new tokens and adds them to the cache
        std::vector<float> forward(const std::vector<int32_t>& tokens, KVCache& cache) const;

    private:
        void attention(const Layer& l, std::vector<float>& x, size_t T, size_t start,
            size_t max_len, float* k, float* v) const;
        void feed_forward(const Layer& l, std::vector<float>& x, size_t T) const;

        Config cfg_{};
        std::vector<Layer> layers_;
        const float* token_embd_ = nullptr;
        const float* output_norm_ = nullptr;
        Matrix output_;
};