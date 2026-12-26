#pragma once
#include "cpu_engine/gguf.h"
#include "gpu_engine/device_buffer.h"
#include "gpu_engine/weights.h"
#include <cstdint>
#include <vector>

struct GpuConfig {
    int n_layers, dim, ffn_dim, n_heads, n_kv_heads, head_dim, vocab;
    float rope_theta, rms_eps;
};

struct GpuLayer {                    
    const float *attn_norm, *q_norm, *k_norm, *ffn_norm;      // always FP32
    const void *q, *k, *v, *o, *gate, *up, *down;             // FP32 or FP16
};

class GpuModel {
public:
    GpuModel(const GgufFile& g, int max_len, bool half);
    ~GpuModel();
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    void use_graph(bool on) { use_graph_ = on; }   
    bool half() const { return half_; }    

    void forward(int32_t token);                   
    const float* logits();                         
    int32_t argmax();                                      
    void reset() { len_ = 0; }

    int len() const { return len_; }
    const GpuConfig& config() const { return cfg_; }
    size_t weight_bytes() const { return w_.bytes(); }
    size_t cache_bytes() const { return kv_.size(); }
    void use_fused(bool on) { fused_ = on; }    
    
    static constexpr int kBatch = 128;              // prompt tokens per chunk
    void prefill(const std::vector<int32_t>& tokens);   // the whole prompt, in chunks

private:
    GpuConfig cfg_{};
    int max_len_;
    int len_ = 0;                                  
    bool half_;   
    GpuWeights w_;
    bool fused_ = true;
    std::vector<GpuLayer> layers_;
    const float* embd_ = nullptr;                  
    const float* out_norm_ = nullptr;
    const void* output_ = nullptr;
    DeviceBuffer kv_;                              
    DeviceBuffer h_, q_, k_, v_, att_, a_, b_, logits_;   
    DeviceBuffer argmax_v_, argmax_i_, next_;      
    PinnedBuffer host_logits_, host_next_;    

    void enqueue();                                // puts one token's work into the stream
    void capture();                                // records enqueue() as a graph

    cudaStream_t stream_ = nullptr;
    cudaGraphExec_t graph_ = nullptr;
    bool use_graph_ = true;
    DeviceBuffer step_;                            // embedding row, then the position (int)
    PinnedBuffer staging_;                         // the same layout, filled by the CPU
    void mv(const void* W, const float* x, float* y, int rows, int cols) const;

    void prefill_chunk(const int32_t* tokens, int n);
    DeviceBuffer px_, ph_, pq_, pk_, pv_, patt_, pa_, pb_;   // batch-sized buffers
    PinnedBuffer pstage_;                                     // embedding rows, then the start position
};