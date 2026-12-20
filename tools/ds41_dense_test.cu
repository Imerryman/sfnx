// The shared Q8_0 projection path at ds41's widths, against an independent
// integer-dot oracle. One card; no model or peer contexts needed.
#include "../src/kernels.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace fnx;
namespace {
void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Memory {
    std::vector<void*> p;
    ~Memory() { for (void* q : p) cudaFree(q); }
    template<class T> T* alloc(size_t n) {
        T* q = nullptr;
        ck(cudaMalloc(&q, n * sizeof(T)));
        p.push_back(q);
        return q;
    }
};
void run(int cols, int rows, int T, bool twin) {
    Memory mem;
    const int nb = cols / 32, stride = rows + 7;
    std::vector<int8_t> w(size_t(rows) * cols);
    std::vector<__half> d(size_t(rows) * nb);
    std::vector<float> x(size_t(T) * cols), expected(size_t(T) * rows);
    // Exactly representable activations, with amax 127 in each block: q8_1's
    // scale is exactly 1. The oracle therefore needs no copy of device output.
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < cols; ++i)
            x[size_t(t) * cols + i] = i % 32 == 0 ? 127.f : float((i * 13 + t * 7) % 127 - 63);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) d[size_t(r) * nb + b] = __float2half((1 + (r + b) % 3) / 128.f);
        for (int i = 0; i < cols; ++i) w[size_t(r) * cols + i] = int8_t((r * 17 + i * 3) % 31 - 15);
    }
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < rows; ++r) {
            float sum = 0;
            for (int b = 0; b < nb; ++b) {
                int dot = 0;
                for (int k = 0; k < 32; ++k)
                    dot += int(w[size_t(r) * cols + b * 32 + k]) * int(x[size_t(t) * cols + b * 32 + k]);
                sum += dot * __half2float(d[size_t(r) * nb + b]);
            }
            expected[size_t(t) * rows + r] = sum;
        }
    auto* dw = mem.alloc<int8_t>(w.size());
    auto* dd = mem.alloc<__half>(d.size());
    auto* dx = mem.alloc<float>(x.size());
    auto* dq = mem.alloc<uint8_t>(size_t(T) * q8_1_bytes(cols));
    auto* dy = mem.alloc<float>(size_t(T) * stride);
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dd, d.data(), d.size() * 2, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    std::vector<float> y(size_t(T) * stride, -12345.f);
    ck(cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice));
    if (twin) q8_twin(dq, size_t(T) * q8_1_bytes(cols), mem.alloc<int8_t>(x.size()), mem.alloc<float>(size_t(T) * nb));
    cudaStream_t stream;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    quantize_q8_1(dx, dq, cols, T, stream);
    q8s_gemv({dw, reinterpret_cast<uint16_t*>(dd), nullptr}, rows, cols, dq, dy, stride, T, stream);
    cudaGraph_t graph;
    ck(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t exec;
    ck(cudaGraphInstantiate(&exec, graph, 0));
    // Replaying also checks that twin lookup during capture left stable pointers.
    for (int replay = 0; replay < 2; ++replay) ck(cudaGraphLaunch(exec, stream));
    ck(cudaStreamSynchronize(stream));
    ck(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
    ck(cudaGraphExecDestroy(exec));
    ck(cudaGraphDestroy(graph));
    ck(cudaStreamDestroy(stream));
    if (twin) q8_untwin(dq);
    float worst = 0;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < rows; ++r) {
            const float got = y[size_t(t) * stride + r], ref = expected[size_t(t) * rows + r];
            if (!std::isfinite(got)) throw std::runtime_error("nonfinite projection");
            worst = std::max(worst, std::abs(got - ref));
        }
        for (int r = rows; r < stride; ++r)
            if (y[size_t(t) * stride + r] != -12345.f) throw std::runtime_error("output row stride overwritten");
    }
    if (worst != 0.f) throw std::runtime_error("integer-dot projection mismatch: " + std::to_string(worst));
    std::printf("Q8_0 %d x %d T=%d twin=%d graph replay exact, stride intact\n", rows, cols, T, twin);
}
} // namespace
int main() {
    try {
        // q_a / q_b, grouped o_a / o_b, compressor, Engram and output head
        // widths; a row tail exercises non-tile-aligned output slices.
        for (auto shape : {std::pair<int,int>{5120,1280}, {1280,8192}, {4096,1024}, {2048,5120}, {5120,512}, {6144,257}, {5120,32320}})
            for (int T : {1,6,16})
                for (bool twin : {false,true}) run(shape.first, shape.second, T, twin);
        std::puts("ds41_dense_test: PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ds41_dense_test: %s\n", e.what());
        return 1;
    }
}
