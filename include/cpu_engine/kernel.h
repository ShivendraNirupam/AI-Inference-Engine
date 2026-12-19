#pragma once 
#include <cstddef>
#include <cstdint>
#include <vector>
#include <functional>

float dot(const float* a, const float* b, size_t n);

void matvec(const float* W, const float* x, float* y, size_t rows, size_t cols);

struct Matrix {
    size_t rows = 0, cols = 0;
    const float* f32 = nullptr;
    std::vector<int8_t> q8;
    std::vector<uint8_t> q4;
    std::vector<uint16_t> scale;          
    float scale_at(size_t i) const;       
};

void quantize_q8(Matrix& m);
void quantize_q4(Matrix& m);
void mul(const Matrix& m, const float* x, float* y, size_t T = 1);

void axpy(float a, const float* x, float* y, size_t n);
void parallel_for(size_t n, const std::function<void(size_t)>& fn);

struct Prof {
    double mul_seconds = 0;
    size_t calls = 0;
};
extern Prof prof;

void set_threads(int n);