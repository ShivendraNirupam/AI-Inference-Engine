#include "cpu_engine/gguf.h"
#include <cstring>
#include <stdexcept>
#include <utility>

namespace {
    enum ValueType : uint32_t {
        U8 = 0, I8, U16, I16, U32, I32,F32, BOOL, STRING, ARRAY, U64, I64, F64
    };

    class Cursor {
        public:
            Cursor(const uint8_t* data, size_t size) : data_(data), size_(size) {}

            template <typename T>
            T read() {
                need(sizeof(T));
                T value;
                std::memcpy(&value, data_ + pos_, sizeof(T));
                pos_ += sizeof(T);
                return value;
            }

            std::string read_string() {
                const uint64_t len = read<uint64_t>();
                need(len);
                std::string s(reinterpret_cast<const char*>(data_ + pos_), static_cast<size_t>(len));
                pos_ += static_cast<size_t>(len);
                return s;
            }

            size_t pos() const { return pos_; }
            size_t remaining() const { return size_ - pos_; }

        private:
            void need(uint64_t n) const {
                if(n > size_ - pos_) throw std::runtime_error("GGUF: truncated file");
            }
            const uint8_t* data_;
            size_t size_;
            size_t pos_ = 0;
    };

    GgufValue read_scalar(Cursor& c, uint32_t type) {
        switch (type) {
            case U8:        return static_cast<uint64_t>(c.read<uint8_t>());
            case U16:       return static_cast<uint64_t>(c.read<uint16_t>());
            case U32:       return static_cast<uint64_t>(c.read<uint32_t>());
            case U64:       return c.read<uint64_t>();
            case I8:        return static_cast<int64_t>(c.read<int8_t>());
            case I16:       return static_cast<int64_t>(c.read<int16_t>());
            case I32:       return static_cast<int64_t>(c.read<int32_t>());
            case I64:       return c.read<int64_t>();
            case F32:       return static_cast<double>(c.read<float>());
            case F64:       return c.read<double>();
            case BOOL:      return c.read<uint8_t>() != 0;
            case STRING:    return c.read_string();
            default:        throw std::runtime_error("GGUF: unknown metadata type");
        }
    }

    GgufValue read_value(Cursor& c, uint32_t type) {
        if(type != ARRAY) return read_scalar(c, type);

        const uint32_t elem = c.read<uint32_t>();
        const uint64_t count = c.read<uint64_t>();
        if(count > c.remaining()) throw std::runtime_error("GGUF: bad array size");

        if(elem == STRING) {
            std::vector<std::string> out;
            out.reserve(static_cast<size_t>(count));
            for (uint64_t i = 0; i < count; ++i) {
                out.push_back(c.read_string());
            }
            return out;
        }

        if(elem == F32 || elem == F64) {
            std::vector<double> out;
            out.reserve(static_cast<size_t>(count));
            for(uint64_t i = 0; i < count; ++i)
                out.push_back(std::get<double>(read_scalar(c, elem)));
            return out;
        }

        std::vector<int64_t> out;
        out.reserve(static_cast<size_t>(count));
        for(uint64_t i = 0; i < count; ++i) {
            GgufValue v = read_scalar(c, elem);
            if(auto* u = std::get_if<uint64_t>(&v)) 
                out.push_back(static_cast<int64_t>(*u));
            
            else if (auto* s = std::get_if<int64_t>(&v))
                out.push_back(*s);
            
            else out.push_back(std::get<bool>(v) ? 1 : 0);
        }

        return out;
    }
}


const float* Tensor::f32() const {
    if(type != 0) throw std::runtime_error(name + " is not F32");
    return reinterpret_cast<const float*>(data);
}

GgufFile::GgufFile(const std::string& path) : file_(path) {
    Cursor c(file_.data(), file_.size());

    if(c.read<uint32_t>() != 0x46554747u) 
        throw std::runtime_error("not a GGUF file");
        
    version_ = c.read<uint32_t>();
    if(version_ != 2 && version_ != 3) 
        throw std::runtime_error("unsupported GGUF version");

    const uint64_t n_tensors = c.read<uint64_t>();
    const uint64_t n_meta = c.read<uint64_t>();

    for (uint64_t i = 0; i < n_meta; ++i) {
        std::string key = c.read_string();
        const uint32_t type = c.read<uint32_t>();
        meta_.emplace(std::move(key), read_value(c, type));
    }

    for(uint64_t i = 0; i < n_tensors; ++i) {
        Tensor t;
        t.name = c.read_string();

        const uint32_t n_dims = c.read<uint32_t>();
        if(n_dims == 0 || n_dims > 4) throw std::runtime_error("GGUF: bad n_dims");

        for(uint32_t d = 0; d < n_dims; ++d) {
            t.dims.push_back(c.read<uint64_t>());
        }

        t.type = c.read<uint32_t>();
        t.offset = c.read<uint64_t>();

        if(t.type > 1) throw std::runtime_error(t.name + ": only F32/F16 for now");
        uint64_t count = 1;
        for(uint64_t d : t.dims) {
            if(d == 0 || count > file_.size() / d) 
                throw std::runtime_error(t.name + ": bad shape");
            count *= d;
        }

        t.nbytes = count * (t.type == 0 ? 4 : 2);

        if(!index_.emplace(t.name, tensors_.size()).second)
            throw std::runtime_error("duplicate tensor" + t.name);
        
        tensors_.push_back(std::move(t));
    }

    const uint64_t align = meta_.count("general.alignment") ? get_uint("general.alignment") : 32;

    if(align == 0 || align % 8 != 0) throw std::runtime_error("GGUF: bad alignment");

    const uint64_t start = (c.pos() + align - 1) / align * align;
    if(start > file_.size()) throw std::runtime_error("GGUF: missing tensor data");
    const uint64_t available = file_.size() - start;


    for(Tensor& t : tensors_) {
        if(t.offset % align != 0 || t.offset > available || t.nbytes > available - t.offset)
            throw std::runtime_error(t.name + ": data out of bounds");
        
        t.data = file_.data() + start + t.offset;
    }
}   

const Tensor& GgufFile::tensor(const std::string& name) const {
    auto it = index_.find(name);
    if(it == index_.end()) throw std::runtime_error("missing tensor " + name);
    return tensors_[it->second];
}

uint64_t GgufFile::get_uint(const std::string& key) const {
    auto it = meta_.find(key);
    if(it == meta_.end()) throw std::runtime_error("missing key " + key );
    if(auto* v = std::get_if<uint64_t>(&it->second)) return *v;
    throw std::runtime_error(key + " is not an unsigned integer");
}

const std::string& GgufFile::get_string(const std::string& key) const {
    auto it = meta_.find(key);
    if(it == meta_.end()) throw std::runtime_error("missing key " + key);
    if(auto* v = std::get_if<std::string>(&it->second)) return *v;
    throw std::runtime_error(key + " is not a string");
}

double GgufFile::get_float(const std::string& key) const {
    auto it = meta_.find(key);
    if(it == meta_.end()) throw std::runtime_error("missing key " + key);
    if(auto* v = std::get_if<double>(&it->second)) return *v;
    throw std::runtime_error(key + " is not a float");
}