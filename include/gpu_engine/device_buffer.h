#pragma once
#include "gpu_engine/cuda_check.h"
#include <cstddef>
#include <utility>

class DeviceBuffer {
    public:
        DeviceBuffer() = default;
        explicit DeviceBuffer(size_t bytes) : bytes_(bytes) {
            if (bytes_ > 0) CUDA_CHECK(cudaMalloc(&ptr_, bytes_));
        }
        ~DeviceBuffer() {
            if (ptr_) cudaFree(ptr_);
        }

        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;

        DeviceBuffer(DeviceBuffer&& o) noexcept 
            : ptr_(std::exchange(o.ptr_, nullptr)), bytes_(std::exchange(o.bytes_, 0)) {}
        DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
            if (this != &o) {
                if (ptr_) cudaFree(ptr_);
                ptr_ = std::exchange(o.ptr_,nullptr);
                bytes_ = std::exchange(o.bytes_, 0); 
            }
            return *this;
        }

        template <typename T = void>
        T* as() const { return static_cast<T*>(ptr_); }
        size_t size() const { return bytes_; }

    private:
        void* ptr_ = nullptr;
        size_t bytes_ = 0;
};

// CPU memory that Windows won't move, so the GPU can copy to it directly
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    explicit PinnedBuffer(size_t bytes) : bytes_(bytes) {
        if (bytes_ > 0) CUDA_CHECK(cudaMallocHost(&ptr_, bytes_));
    }
    ~PinnedBuffer() {
        if (ptr_) cudaFreeHost(ptr_);
    }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    PinnedBuffer(PinnedBuffer&& o) noexcept
        : ptr_(std::exchange(o.ptr_, nullptr)), bytes_(std::exchange(o.bytes_, 0)) {}
    PinnedBuffer& operator=(PinnedBuffer&& o) noexcept {
        if (this != &o) {
            if (ptr_) cudaFreeHost(ptr_);
            ptr_ = std::exchange(o.ptr_, nullptr);
            bytes_ = std::exchange(o.bytes_, 0);
        }
        return *this;
    }

    template <typename T = void>
    T* as() const { return static_cast<T*>(ptr_); }
    size_t size() const { return bytes_; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};
