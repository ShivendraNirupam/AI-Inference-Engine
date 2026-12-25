#include "gpu_engine/weights.h"
#include "gpu_engine/kernel.h"
#include <algorithm>
#include <stdexcept>
#include <string>

static size_t align_up(size_t n) { return (n + 255) / 256 * 256; }

GpuWeights::GpuWeights(const GgufFile& g, bool half) {
    size_t total = 0, staging = 0;
    for (const Tensor& t : g.tensors()) {
        if (t.name == "token_embd.weight") continue;     // stays on the CPU
        if (t.type != 0) throw std::runtime_error(t.name + ": the GPU engine needs an F32 file");
        const bool h = half && t.dims.size() == 2;       // matrices only
        tensors_.emplace(t.name, DeviceTensor{&t, total, h});
        total += align_up(h ? t.nbytes / 2 : t.nbytes);
        if (h) staging = std::max(staging, t.nbytes);
    }

    size_t free_mem = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    if (total + staging > free_mem)
        throw std::runtime_error("not enough GPU memory: need " +
                                 std::to_string((total + staging) >> 20) + " MB, " +
                                 std::to_string(free_mem >> 20) + " MB free");

    arena_ = DeviceBuffer(total);
    DeviceBuffer stage(staging);                         
    for (const auto& [name, dt] : tensors_) {
        uint8_t* dst = arena_.as<uint8_t>() + dt.offset;
        if (!dt.half) {
            CUDA_CHECK(cudaMemcpy(dst, dt.host->data, dt.host->nbytes, cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemcpy(stage.as(), dt.host->data, dt.host->nbytes,
                                  cudaMemcpyHostToDevice));
            gpu::f32_to_f16(stage.as<float>(), reinterpret_cast<__half*>(dst),
                            dt.host->nbytes / sizeof(float));
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());                 
}

const DeviceTensor& GpuWeights::get(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("not on the GPU: " + name);
    return it->second;
}

const void* GpuWeights::ptr(const std::string& name) const {
    return base() + get(name).offset;
}

const float* GpuWeights::f32(const std::string& name) const {
    const DeviceTensor& t = get(name);
    if (t.half) throw std::runtime_error(name + " is stored as FP16");
    return reinterpret_cast<const float*>(base() + t.offset);
}