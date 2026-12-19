#include "cpu_engine/model.h"
#include "cpu_engine/kernel.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

    void rms_norm(const float* x, const float* weight, float* y, size_t n, float eps) {
        const float scale = 1.0f / std::sqrt(dot(x, x, n) / static_cast<float>(n) + eps);
        for(size_t i = 0; i < n; ++i) {
            y[i] = x[i] * scale * weight[i];
        }
    }

    // The angles depend only on the position, so all heads can share them
    void rope_table(std::vector<float>& c, std::vector<float>& s, size_t n, size_t pos, float theta) {
        for (size_t i = 0; i < n / 2; ++i) {
           const float freq = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(n));
           const float angle = static_cast<float>(pos) * freq;
           c[i] = std::cos(angle);
           s[i] = std::sin(angle);
        }
    }

    void rope(float* x, size_t n, const float* c, const float* s) {
        const size_t half = n / 2;
        for (size_t i = 0; i < half; ++i) {
            const float a = x[i], b = x[i + half];
            x[i]        = a * c[i] - b * s[i];
            x[i + half] = a * s[i] + b * c[i];
        }
    }

    void softmax(float* x, size_t n) {
        const float mx = *std::max_element(x, x + n);
        float sum = 0.0f;
        for(size_t i = 0; i < n; ++i) {
            x[i] = std::exp(x[i] - mx);
            sum += x[i];
        }
        for(size_t i = 0; i < n; ++i) {
            x[i] /= sum;
        }
    }
}

Model::Model(const GgufFile& g, int bits, const std::vector<std::string>& keep8) {
    const std::string arch = g.get_string("general.architecture");
    if(arch != "qwen3") throw std::runtime_error("unsupported architecture: " + arch);
    auto u = [&](const char* k) { return static_cast<size_t>(g.get_uint(arch + "." + k)); };

    cfg_.n_layers       = u("block_count");
    cfg_.dim            = u("embedding_length");
    cfg_.ffn_dim        = u("feed_forward_length");
    cfg_.n_heads        = u("attention.head_count");
    cfg_.n_kv_heads     = u("attention.head_count_kv");
    cfg_.head_dim       = u("attention.key_length");
    cfg_.rope_theta     = static_cast<float>(g.get_float(arch + ".rope.freq_base"));
    cfg_.rms_eps        = static_cast<float>(g.get_float(arch + ".attention.layer_norm_rms_epsilon"));
    cfg_.vocab          = static_cast<size_t>(g.tensor("token_embd.weight").dims.back());

    if(cfg_.n_kv_heads == 0 || cfg_.n_heads % cfg_.n_kv_heads != 0)
        throw std::runtime_error("bad head counts");

    // Load a tensor and check its shape (GGUF order: columns first)
    auto load = [&](const std::string& name, std::vector<uint64_t> dims) {
        const Tensor& t = g.tensor(name);
        if(t.dims != dims) throw std::runtime_error("unexpected" + name);
        return t.f32();
    };

    auto load_mat = [&](const std::string& name, uint64_t rows, uint64_t cols) {
        Matrix m;
        m.rows = rows;
        m.cols = cols;
        m.f32 = load(name, {cols, rows});
        bool q4 = bits == 4 && name.rfind("blk.", 0) == 0;
        for (const std::string& s : keep8)
            if (name.find(s) != std::string::npos) q4 = false;
        if (q4) quantize_q4(m);
        else if (bits < 32) quantize_q8(m);
        return m;
    };

    const uint64_t d = cfg_.dim, f = cfg_.ffn_dim, hd = cfg_.head_dim, vocab = cfg_.vocab;
    const uint64_t qd = cfg_.n_heads * hd, kd = cfg_.n_kv_heads * hd;

    token_embd_  = load("token_embd.weight", {d, vocab});
    output_norm_ = load("output_norm.weight", {d});
    output_ = load_mat(g.has_tensor("output.weight") ? "output.weight" : "token_embd.weight",
                       vocab, d);

    for (size_t i = 0; i < cfg_.n_layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        Layer l;
        l.attn_norm = load(p + "attn_norm.weight", {d});
        l.q_norm    = load(p + "attn_q_norm.weight", {hd});
        l.k_norm    = load(p + "attn_k_norm.weight", {hd});
        l.ffn_norm  = load(p + "ffn_norm.weight", {d});
        l.q    = load_mat(p + "attn_q.weight", qd, d);
        l.k    = load_mat(p + "attn_k.weight", kd, d);
        l.v    = load_mat(p + "attn_v.weight", kd, d);
        l.o    = load_mat(p + "attn_output.weight", d, qd);
        l.gate = load_mat(p + "ffn_gate.weight", f, d);
        l.up   = load_mat(p + "ffn_up.weight", f, d);
        l.down = load_mat(p + "ffn_down.weight", d, f);
        layers_.push_back(std::move(l));
    }
}

void Model::attention(const Layer& l, std::vector<float>& x, size_t T, size_t start,
                      size_t max_len, float* k, float* v) const {
    const size_t d = cfg_.dim, hd = cfg_.head_dim;
    const size_t nh = cfg_.n_heads, nkv = cfg_.n_kv_heads;
    const size_t qd = nh * hd, kd = nkv * hd, group = nh / nkv;

    std::vector<float> rc(hd / 2), rs(hd / 2);
    static std::vector<float> h, q, out, knew, vnew;   
    h.resize(T * d);
    q.resize(T * qd);
    out.assign(T * qd, 0.0f);                         
    knew.resize(T * kd);
    vnew.resize(T * kd);

    for (size_t t = 0; t < T; ++t)
        rms_norm(&x[t * d], l.attn_norm, &h[t * d], d, cfg_.rms_eps);
        mul(l.q, h.data(), q.data(), T);
        mul(l.k, h.data(), knew.data(), T);
        mul(l.v, h.data(), vnew.data(), T);

    for (size_t t = 0; t < T; ++t) {
        const size_t pos = start + t;
        rope_table(rc, rs, hd, pos, cfg_.rope_theta);
        for (size_t i = 0; i < nh; ++i) {
            float* p = &q[t * qd + i * hd];
            rms_norm(p, l.q_norm, p, hd, cfg_.rms_eps);
            rope(p, hd, rc.data(), rs.data());
        }
        for (size_t i = 0; i < nkv; ++i) {
            float* p = &knew[t * kd + i * hd];
            rms_norm(p, l.k_norm, p, hd, cfg_.rms_eps);
            rope(p, hd, rc.data(), rs.data());
            const float* pv = &vnew[t * kd + i * hd];
            std::copy(p, p + hd, k + (i * max_len + pos) * hd);
            std::copy(pv, pv + hd, v + (i * max_len + pos) * hd);
        }
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    parallel_for(nh, [&](size_t i) {                   // heads are independent
        const size_t kv = i / group;
        const float* kh = k + kv * max_len * hd;       // this head's keys, back to back
        const float* vh = v + kv * max_len * hd;
        std::vector<float> scores(start + T);
        for (size_t t = 0; t < T; ++t) {
            const size_t pos = start + t;
            const float* qi = &q[t * qd + i * hd];
            float* o = &out[t * qd + i * hd];
            for (size_t s = 0; s <= pos; ++s)
                scores[s] = dot(qi, kh + s * hd, hd) * scale;
            softmax(scores.data(), pos + 1);
            for (size_t s = 0; s <= pos; ++s)
                axpy(scores[s], vh + s * hd, o, hd);
        }
    });

    mul(l.o, out.data(), h.data(), T);
    for (size_t j = 0; j < T * d; ++j) x[j] += h[j];
}

void Model::feed_forward(const Layer& l, std::vector<float>& x, size_t T) const {
    const size_t d = cfg_.dim, f = cfg_.ffn_dim;
    static std::vector<float> h, a, b;
    h.resize(T * d);
    a.resize(T * f);
    b.resize(T * f);
    for (size_t t = 0; t < T; ++t)
        rms_norm(&x[t * d], l.ffn_norm, &h[t * d], d, cfg_.rms_eps);
    mul(l.gate, h.data(), a.data(), T);
    mul(l.up, h.data(), b.data(), T);
    parallel_for(T, [&](size_t t) {
        for (size_t j = t * f; j < (t + 1) * f; ++j)
            a[j] = a[j] / (1.0f + std::exp(-a[j])) * b[j];
    });
    mul(l.down, a.data(), h.data(), T);
    for (size_t j = 0; j < T * d; ++j) x[j] += h[j];
}

std::vector<float> Model::forward(const std::vector<int32_t>& tokens, KVCache& cache) const {
    if (tokens.empty()) throw std::runtime_error("no tokens");
    const size_t T = tokens.size(), d = cfg_.dim;
    if (T > cache.max_len - cache.len) throw std::runtime_error("KV cache is full");

    const size_t batch = 64;                           
    if (T > batch) {
        std::vector<float> logits;
        for (size_t i = 0; i < T; i += batch) {
            const auto b = tokens.begin() + static_cast<std::ptrdiff_t>(i);
            const auto e = tokens.begin() + static_cast<std::ptrdiff_t>(std::min(T, i + batch));
            logits = forward(std::vector<int32_t>(b, e), cache);
        }
        return logits;
    }

    std::vector<float> x(T * d);
    for (size_t t = 0; t < T; ++t) {
        if (tokens[t] < 0 || static_cast<size_t>(tokens[t]) >= cfg_.vocab)
            throw std::runtime_error("token id out of range");
        const float* e = token_embd_ + static_cast<size_t>(tokens[t]) * d;
        std::copy(e, e + d, &x[t * d]);
    }

    for (size_t i = 0; i < layers_.size(); ++i) {
        attention(layers_[i], x, T, cache.len, cache.max_len, cache.k[i].data(), cache.v[i].data());
        feed_forward(layers_[i], x, T);
    }
    cache.len += T;                                // only after every layer is done

    std::vector<float> h(d), logits(cfg_.vocab);
    rms_norm(&x[(T - 1) * d], output_norm_, h.data(), d, cfg_.rms_eps);
    mul(output_, h.data(), logits.data());
    return logits;
}

// No reuse: starts from an empty cache every time
std::vector<float> Model::forward(const std::vector<int32_t>& tokens) const {
    KVCache cache(cfg_, tokens.size());
    return forward(tokens, cache);
}