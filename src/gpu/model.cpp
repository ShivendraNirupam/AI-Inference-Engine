#include "gpu_engine/model.h"
#include "gpu_engine/kernel.h"
#include <stdexcept>
#include <string>
#include <cstring>
#include <algorithm>

GpuModel::GpuModel(const GgufFile& g, int max_len, bool half)
    : max_len_(max_len), half_(half), w_(g, half) {
    const std::string arch = g.get_string("general.architecture");
    if (arch != "qwen3") throw std::runtime_error("unsupported architecture: " + arch);
    auto u = [&](const char* k) { return static_cast<int>(g.get_uint(arch + "." + k)); };
    cfg_.n_layers   = u("block_count");
    cfg_.dim        = u("embedding_length");
    cfg_.ffn_dim    = u("feed_forward_length");
    cfg_.n_heads    = u("attention.head_count");
    cfg_.n_kv_heads = u("attention.head_count_kv");
    cfg_.head_dim   = u("attention.key_length");
    cfg_.rope_theta = static_cast<float>(g.get_float(arch + ".rope.freq_base"));
    cfg_.rms_eps    = static_cast<float>(g.get_float(arch + ".attention.layer_norm_rms_epsilon"));

    const uint64_t d = cfg_.dim, f = cfg_.ffn_dim, hd = cfg_.head_dim;
    const uint64_t qd = cfg_.n_heads * hd, kd = cfg_.n_kv_heads * hd;

    const Tensor& e = g.tensor("token_embd.weight");
    cfg_.vocab = static_cast<int>(e.dims.back());
    if (e.type != 0 || e.dims != std::vector<uint64_t>{d, static_cast<uint64_t>(cfg_.vocab)})
        throw std::runtime_error("unexpected token_embd.weight");
    embd_ = e.f32();

    auto mat = [&](const std::string& name, uint64_t rows, uint64_t cols) {
        if (w_.get(name).host->dims != std::vector<uint64_t>{cols, rows})
            throw std::runtime_error("unexpected shape: " + name);
        return w_.ptr(name);
    };

    auto vec = [&](const std::string& name, uint64_t n) {
        if (w_.get(name).host->dims != std::vector<uint64_t>{n})
            throw std::runtime_error("unexpected shape: " + name);
        return w_.f32(name);
    };

    if (!g.has_tensor("output.weight"))
        throw std::runtime_error("models that share the embedding and output matrix aren't supported yet");
    out_norm_ = vec("output_norm.weight", d);
    output_   = mat("output.weight", cfg_.vocab, d);

    for (int i = 0; i < cfg_.n_layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        GpuLayer l;
        l.attn_norm = vec(p + "attn_norm.weight", d);
        l.q         = mat(p + "attn_q.weight", qd, d);
        l.k         = mat(p + "attn_k.weight", kd, d);
        l.v         = mat(p + "attn_v.weight", kd, d);
        l.o         = mat(p + "attn_output.weight", d, qd);
        l.q_norm    = vec(p + "attn_q_norm.weight", hd);
        l.k_norm    = vec(p + "attn_k_norm.weight", hd);
        l.ffn_norm  = vec(p + "ffn_norm.weight", d);
        l.gate      = mat(p + "ffn_gate.weight", f, d);
        l.up        = mat(p + "ffn_up.weight", f, d);
        l.down      = mat(p + "ffn_down.weight", d, f);
        layers_.push_back(l);
    }

    // Allocate everything once, so nothing is allocated per token
    const size_t cache = 2ull * cfg_.n_layers * kd * max_len_ * sizeof(float);
    size_t free_mem = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    if (cache > free_mem)
        throw std::runtime_error("KV cache needs " + std::to_string(cache >> 20) + " MB, only " +
                                 std::to_string(free_mem >> 20) + " MB free; use a shorter context");
    kv_ = DeviceBuffer(cache);

    auto floats = [](uint64_t n) { return DeviceBuffer(n * sizeof(float)); };

     // The embedding row and the position travel together, in one copy
    const size_t step_bytes = d * sizeof(float) + sizeof(int);
    step_ = DeviceBuffer(step_bytes);
    staging_ = PinnedBuffer(step_bytes);
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    h_ = floats(d);
    q_ = floats(qd);  k_ = floats(kd);  v_ = floats(kd);  att_ = floats(qd);
    a_ = floats(f);   b_ = floats(f);
    logits_ = floats(cfg_.vocab);
    argmax_v_ = DeviceBuffer(gpu::kArgmaxBlocks * sizeof(float));
    argmax_i_ = DeviceBuffer(gpu::kArgmaxBlocks * sizeof(int));
    next_ = DeviceBuffer(sizeof(int));
    host_logits_ = PinnedBuffer(static_cast<size_t>(cfg_.vocab) * sizeof(float));
    host_next_ = PinnedBuffer(sizeof(int));

    // Batch-sized buffers for the prompt. The start position sits after the last row.
    const size_t B = kBatch;
    px_ = floats(B * d + 4);
    pstage_ = PinnedBuffer((B * d + 4) * sizeof(float));
    ph_ = floats(B * d);
    pq_ = floats(B * qd);  pk_ = floats(B * kd);  pv_ = floats(B * kd);  patt_ = floats(B * qd);
    pa_ = floats(B * f);   pb_ = floats(B * f);
}

GpuModel::~GpuModel() {
    if (graph_) cudaGraphExecDestroy(graph_);
    if (stream_) cudaStreamDestroy(stream_);
}

void GpuModel::prefill(const std::vector<int32_t>& tokens) {
    if (tokens.empty()) throw std::runtime_error("no tokens");
    if (len_ + static_cast<int>(tokens.size()) > max_len_) throw std::runtime_error("KV cache is full");
    for (size_t i = 0; i < tokens.size(); i += kBatch) {
        const int n = static_cast<int>(std::min<size_t>(kBatch, tokens.size() - i));
        prefill_chunk(tokens.data() + i, n);
    }
}

void GpuModel::prefill_chunk(const int32_t* tokens, int n) {
    const int d = cfg_.dim, f = cfg_.ffn_dim, hd = cfg_.head_dim;
    const int nh = cfg_.n_heads, nkv = cfg_.n_kv_heads, qd = nh * hd, kd = nkv * hd;
    const float eps = cfg_.rms_eps, theta = cfg_.rope_theta;
    const size_t layer_cache = static_cast<size_t>(nkv) * max_len_ * hd;
    const size_t pos_at = static_cast<size_t>(kBatch) * d;
    cudaStream_t s = stream_;

    // Fill the staging buffer once the previous work has finished with it
    CUDA_CHECK(cudaStreamSynchronize(s));
    float* st = pstage_.as<float>();
    for (int t = 0; t < n; ++t) {
        if (tokens[t] < 0 || tokens[t] >= cfg_.vocab) throw std::runtime_error("token id out of range");
        std::memcpy(st + static_cast<size_t>(t) * d, embd_ + static_cast<size_t>(tokens[t]) * d,
                    d * sizeof(float));
    }
    *reinterpret_cast<int*>(st + pos_at) = len_;
    CUDA_CHECK(cudaMemcpyAsync(px_.as(), st, static_cast<size_t>(n) * d * sizeof(float),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(px_.as<float>() + pos_at, st + pos_at, sizeof(int),
                               cudaMemcpyHostToDevice, s));

    float* x = px_.as<float>();
    const int* pos = reinterpret_cast<const int*>(x + pos_at);
    float *h = ph_.as<float>(), *q = pq_.as<float>(), *k = pk_.as<float>(), *v = pv_.as<float>();
    float *att = patt_.as<float>(), *a = pa_.as<float>(), *b = pb_.as<float>();

    for (int i = 0; i < cfg_.n_layers; ++i) {
        const GpuLayer& l = layers_[i];
        float* kc = kv_.as<float>() + (2ull * i) * layer_cache;
        float* vc = kc + layer_cache;

        gpu::rms_norm(x, l.attn_norm, h, n, d, eps, s);                 // n rows at once
        gpu::gemm(h, l.q, q, n, qd, d, half_, false, s);
        gpu::gemm(h, l.k, k, n, kd, d, half_, false, s);
        gpu::gemm(h, l.v, v, n, kd, d, half_, false, s);
        gpu::qk_norm_rope_store(q, k, v, l.q_norm, l.k_norm, kc, vc, pos,
                                nh, nkv, hd, max_len_, n, theta, eps, s);
        gpu::attention(q, kc, vc, att, pos, max_len_, nh, nkv, hd, n, s);
        gpu::gemm(att, l.o, x, n, d, qd, half_, true, s);               // x += ...

        gpu::rms_norm(x, l.ffn_norm, h, n, d, eps, s);
        gpu::gemm(h, l.gate, a, n, f, d, half_, false, s);
        gpu::gemm(h, l.up, b, n, f, d, half_, false, s);
        gpu::silu_mul(a, b, n * f, s);
        gpu::gemm(a, l.down, x, n, d, f, half_, true, s);
    }

    // Only the last token's logits are needed
    gpu::rms_norm(x + static_cast<size_t>(n - 1) * d, out_norm_, h, 1, d, eps, s);
    mv(output_, h, logits_.as<float>(), cfg_.vocab, d);
    len_ += n;
}

void GpuModel::mv(const void* W, const float* x, float* y, int rows, int cols) const {
    if (half_) gpu::matvec(static_cast<const __half*>(W), x, y, rows, cols, stream_);
    else gpu::matvec(static_cast<const float*>(W), x, y, rows, cols, stream_);
}

void GpuModel::forward(int32_t token) {
    if (len_ >= max_len_) throw std::runtime_error("KV cache is full");
    if (token < 0 || token >= cfg_.vocab) throw std::runtime_error("token id out of range");
    const int d = cfg_.dim;

    // Wait until the previous token has finished with the staging buffer
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    float* st = staging_.as<float>();
    std::memcpy(st, embd_ + static_cast<size_t>(token) * d, d * sizeof(float));
    *reinterpret_cast<int*>(st + d) = len_;          // the position goes after the row

    if (use_graph_) {
        if (!graph_) capture();
        CUDA_CHECK(cudaGraphLaunch(graph_, stream_));
    } else {
        enqueue();
    }
    ++len_;
}

void GpuModel::capture() {
    cudaGraph_t graph;
    CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
    enqueue();                                       // recorded, not run
    CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));             // the prepared copy is all we need
}

void GpuModel::enqueue() {
    const int d = cfg_.dim, f = cfg_.ffn_dim, hd = cfg_.head_dim;
    const int nh = cfg_.n_heads, nkv = cfg_.n_kv_heads, qd = nh * hd, kd = nkv * hd;
    const float eps = cfg_.rms_eps, theta = cfg_.rope_theta;
    const size_t layer_cache = static_cast<size_t>(nkv) * max_len_ * hd;
    cudaStream_t s = stream_;

    float* x = step_.as<float>();
    const int* pos = reinterpret_cast<const int*>(x + d);
    float *h = h_.as<float>();
    float *q = q_.as<float>(), *k = k_.as<float>(), *v = v_.as<float>(), *att = att_.as<float>();
    float *a = a_.as<float>(), *b = b_.as<float>();

    // The staging buffer always has the same address, so this copy can be recorded
    CUDA_CHECK(cudaMemcpyAsync(step_.as(), staging_.as(), step_.size(),
                               cudaMemcpyHostToDevice, s));

    for (int i = 0; i < cfg_.n_layers; ++i) {
        const GpuLayer& l = layers_[i];
        float* kc = kv_.as<float>() + (2ull * i) * layer_cache;
        float* vc = kc + layer_cache;

        if (fused_) {
            // Attention block: 5 launches instead of 12
            gpu::rms_norm(x, l.attn_norm, h, 1, d, eps, s);
            const gpu::MatvecJob qkv[3] = {{l.q, q, qd}, {l.k, k, kd}, {l.v, v, kd}};
            gpu::matvec_multi(qkv, 3, h, d, half_, false, s);
            gpu::qk_norm_rope_store(q, k, v, l.q_norm, l.k_norm, kc, vc, pos,
                                    nh, nkv, hd, max_len_, 1, theta, eps, s);
            gpu::attention(q, kc, vc, att, pos, max_len_, nh, nkv, hd, 1, s);
            const gpu::MatvecJob o{l.o, x, d};
            gpu::matvec_multi(&o, 1, att, qd, half_, true, s);       // x += o * att

            // Feed-forward block: 3 launches instead of 6
            gpu::rms_norm(x, l.ffn_norm, h, 1, d, eps, s);
            gpu::gate_up_silu(l.gate, l.up, h, a, f, d, half_, s);
            const gpu::MatvecJob down{l.down, x, d};
            gpu::matvec_multi(&down, 1, a, f, half_, true, s);       // x += down * a
        } else {
            // The 6b sequence: 18 launches per layer
            gpu::rms_norm(x, l.attn_norm, h, 1, d, eps, s);
            mv(l.q, h, q, qd, d);
            mv(l.k, h, k, kd, d);
            mv(l.v, h, v, kd, d);
            gpu::rms_norm(q, l.q_norm, q, nh, hd, eps, s);
            gpu::rms_norm(k, l.k_norm, k, nkv, hd, eps, s);
            gpu::rope(q, nh, hd, pos, theta, s);
            gpu::rope(k, nkv, hd, pos, theta, s);
            gpu::store_kv(k, v, kc, vc, nkv, hd, pos, max_len_, s);
            gpu::attention(q, kc, vc, att, pos, max_len_, nh, nkv, hd, 1, s);
            mv(l.o, att, h, d, qd);
            gpu::add(x, h, d, s);

            gpu::rms_norm(x, l.ffn_norm, h, 1, d, eps, s);
            mv(l.gate, h, a, f, d);
            mv(l.up, h, b, f, d);
            gpu::silu_mul(a, b, f, s);
            mv(l.down, a, h, d, f);
            gpu::add(x, h, d, s);
        }
    }
    gpu::rms_norm(x, out_norm_, h, 1, d, eps, s);
    mv(output_, h, logits_.as<float>(), cfg_.vocab, d);
}

const float* GpuModel::logits() {
    CUDA_CHECK(cudaMemcpyAsync(host_logits_.as(), logits_.as(), host_logits_.size(),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return host_logits_.as<float>();
}

int32_t GpuModel::argmax() {
    gpu::argmax(logits_.as<float>(), cfg_.vocab, argmax_v_.as<float>(), argmax_i_.as<int>(),
                next_.as<int>(), stream_);
    CUDA_CHECK(cudaMemcpyAsync(host_next_.as(), next_.as(), sizeof(int),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return *host_next_.as<int32_t>();
}