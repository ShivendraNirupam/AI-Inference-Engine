#pragma once
#include "cpu_engine/gguf.h"
#include "gpu_engine/device_buffer.h"
#include <cstdint>
#include <string>
#include <unordered_map>

struct DeviceTensor {
    const Tensor* host = nullptr;   
    size_t offset = 0;              
    bool half = false;              
};


class GpuWeights {
public:
    GpuWeights(const GgufFile& g, bool half);     

    const DeviceTensor& get(const std::string& name) const;
    const void* ptr(const std::string& name) const;     
    const float* f32(const std::string& name) const;    
    const uint8_t* base() const { return arena_.as<uint8_t>(); }
    size_t bytes() const { return arena_.size(); }
    const std::unordered_map<std::string, DeviceTensor>& all() const { return tensors_; }

private:
    DeviceBuffer arena_;
    std::unordered_map<std::string, DeviceTensor> tensors_;
};