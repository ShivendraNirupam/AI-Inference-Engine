#pragma once
#include "mapped_file.h"
#include <unordered_map>
#include <variant>
#include <vector>

using GgufValue = std::variant<uint64_t, int64_t, double, bool, std::string, std::vector<int64_t>, std::vector<double>, std::vector<std::string>>;


struct Tensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    const uint8_t* data = nullptr;

    const float* f32() const;
};

class GgufFile {
    public:
        explicit GgufFile(const std::string& path);

        uint32_t version() const { return version_; }
        const std::unordered_map<std::string, GgufValue>& metadata() const { return meta_; }
        const std::vector<Tensor>& tensors() const { return tensors_; }

        const Tensor& tensor(const std::string& name) const;
        uint64_t get_uint(const std::string& key) const;
        double get_float(const std::string& key) const;
        bool has_tensor(const std::string& name) const { return index_.count(name) != 0; }
        const std::string& get_string(const std::string& key) const;

    private:
        MappedFile file_;
        uint32_t version_ = 0;
        std::unordered_map<std::string, GgufValue> meta_;
        std::vector<Tensor> tensors_;
        std::unordered_map<std::string, size_t> index_;
};