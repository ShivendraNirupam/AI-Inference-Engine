#include "gpu_engine/weights.h"
#include <stdexcept>

static size_t align_up(size_t n) { return (n + 255) / 256 * 256; }

GpuWeights::GpuWeights(const GgufFile& g) {
    size_t total = 0;
    for (const Tensor& t : g.tensors()) {
        if (t.name == "token_embd.weight") continue;
        tensors_.emplace(t.name, DeviceTensor{&t, total});
        total += align_up(t.nbytes);
    }

    size_t free_mem = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    if (total > free_mem) 
        throw std::runtime_error("not enough GPU memory: need " + std::to_string(total >> 20) +
                                 " MB, " + std::to_string(free_mem >> 20) + " MB free");

    arena_ = DeviceBuffer(total);
    for (const auto& [name, dt] : tensors_)
        CUDA_CHECK(cudaMemcpy(arena_.as<uint8_t>() + dt.offset, dt.host->data,
                              dt.host->nbytes, cudaMemcpyHostToDevice));
}

const float* GpuWeights::f32(const std::string& name) const {
    const DeviceTensor& t = get(name);
    if (t.host->type != 0) throw std::runtime_error(name + " is not F32");
    return reinterpret_cast<const float*>(base() + t.offset);
}