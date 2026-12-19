#pragma once
#include "cpu_engine/gguf.h"
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

class Tokenizer {
public:
    explicit Tokenizer(const GgufFile& g);
    std::vector<int32_t> encode(const std::string& text) const;  
    std::string decode(int32_t id) const;                        
    int32_t special(const std::string& name) const;              

private:
    void bpe(const std::string& piece, std::vector<int32_t>& out) const;

    std::vector<std::string> tokens_;
    std::vector<int64_t> types_;
    std::unordered_map<std::string, int32_t> ids_;
    std::unordered_map<std::string, int> ranks_;       
    std::array<std::string, 256> byte_to_text_;
    std::unordered_map<uint32_t, char> char_to_byte_;
};