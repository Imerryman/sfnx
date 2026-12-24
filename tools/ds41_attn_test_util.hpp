#pragma once
#include "../src/ds41_attn.hpp"
#include "../src/ds41_ref.hpp"
#include <iostream>
#include <random>
#include <cstdlib>
namespace da = fnx::ds41_attn;
namespace dr = fnx::ds41_ref;
inline void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
inline int required = 0;   // what was asked for, and was so
inline void require(bool b, const char* msg) {
    ++required;
    if (!b)
        throw std::runtime_error(msg);
}
template <class T> struct Buf {
    T* p = nullptr;
    size_t n;
    explicit Buf(size_t count) : n(count) {
        check(cudaMalloc(&p, n * sizeof(T)));
        check(cudaMemset(p, 0, n * sizeof(T)));
    }
    explicit Buf(const std::vector<T>& x) : Buf(x.size()) {
        put(x);
    }
    ~Buf() {
        cudaFree(p);
    }
    Buf(const Buf&) = delete;
    void put(const std::vector<T>& x) {
        require(x.size() <= n, "buffer upload");
        check(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> x(n);
        check(cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return x;
    }
};
inline std::vector<float> randoms(size_t n, float scale = 1) {
    std::mt19937 rng(937 + unsigned(n));
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<float> x(n);
    for (auto& v : x)
        v = d(rng);
    return x;
}
inline void close(const std::vector<float>& a, const std::vector<float>& b, float atol, float rtol, const char* msg) {
    require(a.size() == b.size(), "compare size");
    float mx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        float e = std::abs(a[i] - b[i]);
        mx = std::max(mx, e);
        if (!std::isfinite(a[i]) || e > atol + rtol * std::abs(b[i])) {
            std::cerr << msg << " at " << i << " got " << a[i] << " expected " << b[i] << " error " << e << '\n';
            throw std::runtime_error(msg);
        }
    }
    std::cout << msg << " max_abs " << mx << '\n';
}
inline float unpack(const da::Compressed& x, int d) {
    return dr::e2m1((x.code[d / 2] >> (4 * (d & 1))) & 15) * dr::e4m3(x.scale[d / 16]);
}
inline float unpack(const da::IndexKey& x, int d) {
    return dr::e2m1((x.code[d / 2] >> (4 * (d & 1))) & 15) * std::ldexp(1.f, int(x.scale[d / 32]) - 127);
}
inline float unpack(const da::Window& x, int d) {
    unsigned c = x.code[d];
    return std::ldexp(std::copysign(dr::e4m3(c & 127), (c & 128) ? -1.f : 1.f), x.scale[d / 32]);
}
