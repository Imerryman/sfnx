// The shared Q8_0 projection path at ds41's widths, against an independent
// integer-dot oracle. One card; no model or peer contexts needed.
#include "../src/ds41_kernels.hpp"
#include "../src/kernels.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace fnx;
namespace {
int checks = 0;   // matrices compared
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
    ck(cudaDeviceSynchronize());   // the uploads: see fused()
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

// ---- dense_rows against q8s_gemv, bit for bit: the sets of matrices ds41's layers launch together, then both ways' speed
struct Shape {
    int cols, rows, input;   // input: which of the set's inputs it reads
    int at;                  // its first column there
};
template<class F> double graph_us(cudaStream_t st, int reps, F body) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaEvent_t a, b;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    body();
    ck(cudaStreamEndCapture(st, &graph));
    ck(cudaGraphInstantiate(&exec, graph, 0));
    ck(cudaEventCreate(&a)), ck(cudaEventCreate(&b));
    ck(cudaGraphLaunch(exec, st));
    ck(cudaEventRecord(a, st));
    for (int i = 0; i < reps; ++i) ck(cudaGraphLaunch(exec, st));
    ck(cudaEventRecord(b, st));
    ck(cudaEventSynchronize(b));
    float ms;
    ck(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a), cudaEventDestroy(b), cudaGraphExecDestroy(exec), cudaGraphDestroy(graph);
    return 1e3 * ms / reps;
}
// What comes before a launch in a window: megabytes of other weights, so that nothing of its own lies in the L2 (6 MB). In a loop of its own a kernel finds half of its matrix there
constexpr size_t OTHER = size_t(14) << 20;
__global__ void k_other(const int4* p, size_t n, int* out) {
    int4 a{0, 0, 0, 0};
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) { const int4 v = __ldg(p + i); a.x ^= v.x, a.y ^= v.y, a.z ^= v.z, a.w ^= v.w; }
    if ((a.x ^ a.y ^ a.z ^ a.w) == 0x7fffffff) *out = 1;
}
// us a launch of body behind those reads
template<class F> double behind_us(cudaStream_t st, int4* other, F body) {
    const auto read = [&] { k_other<<<160, 256, 0, st>>>(other, OTHER / 16 - 1, reinterpret_cast<int*>(other + OTHER / 16 - 1)); };
    return (graph_us(st, 6, [&] { for (int i = 0; i < 8; ++i) read(), body(); }) - graph_us(st, 6, [&] { for (int i = 0; i < 8; ++i) read(); })) / 8;
}
void fused(const char* name, const std::vector<Shape>& set, const std::vector<int>& widths) {
    unsigned seed = 7;
    const auto next = [&] { return (seed = seed * 1664525u + 1013904223u) >> 8; };
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    Memory mem;
    auto* other = mem.alloc<int4>(OTHER / 16);
    ck(cudaMemset(other, 1, OTHER));
    std::vector<Q8S> w;
    std::vector<std::vector<int8_t>> host_q;
    std::vector<std::vector<__half>> host_d;
    double bytes = 0;
    for (const auto& s : set) {
        std::vector<int8_t> q(size_t(s.rows) * s.cols);
        std::vector<__half> d(q.size() / 32);
        for (auto& v : q) v = int8_t(int(next() % 255) - 127);
        for (auto& v : d) v = __float2half(1e-4f * (1 + next() % 1000));
        auto* dq = mem.alloc<int8_t>(q.size());
        auto* dd = mem.alloc<__half>(d.size());
        ck(cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dd, d.data(), d.size() * 2, cudaMemcpyHostToDevice));
        w.push_back({dq, reinterpret_cast<uint16_t*>(dd), nullptr});
        bytes += double(q.size()) * 34 / 32;
        host_q.push_back(std::move(q)), host_d.push_back(std::move(d));
    }
    for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 11, 16, 23, 32}) {
        Memory rows;
        std::vector<int8_t*> tq;
        std::vector<float*> td, f32;
        std::vector<int> all;
        for (const int cols : widths) {
            std::vector<float> x(size_t(T) * cols);
            for (auto& v : x) v = (int(next() % 2001) - 1000) * 1e-3f * (next() % 7);
            for (int i = 0; i < 32; ++i) x[size_t(next() % T) * cols + i] = 0.f;
            f32.push_back(rows.alloc<float>(x.size()));
            ck(cudaMemcpy(f32.back(), x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            tq.push_back(rows.alloc<int8_t>(x.size())), td.push_back(rows.alloc<float>(x.size() / 32));
            all.push_back(cols);
        }
        // As the engine did: each matrix after a quantization of its own columns, 16 rows a launch.
        std::vector<float*> want, got;
        std::vector<uint8_t*> packed;
        std::vector<int8_t*> twin_q;
        std::vector<float*> twin_d;
        std::vector<int> stride;
        for (const auto& s : set) {
            stride.push_back(s.rows + 5);
            want.push_back(rows.alloc<float>(size_t(T) * stride.back())), got.push_back(rows.alloc<float>(size_t(T) * stride.back()));
            packed.push_back(rows.alloc<uint8_t>(size_t(T) * q8_1_bytes(s.cols)));
            twin_q.push_back(rows.alloc<int8_t>(size_t(T) * s.cols)), twin_d.push_back(rows.alloc<float>(size_t(T) * s.cols / 32));
            q8_twin(packed.back(), size_t(T) * q8_1_bytes(s.cols), twin_q.back(), twin_d.back());
            // On the kernels' stream: a fill on the default one could still be running when they write.
            for (float* y : {want.back(), got.back()}) ck(cudaMemsetAsync(y, 0x5a, size_t(T) * stride.back() * 4, st));
        }
        const auto old = [&] {
            for (size_t i = 0; i < set.size(); ++i) {
                const auto& s = set[i];
                ds41::quantize_rows(f32[s.input] + s.at, all[s.input], s.cols, packed[i], twin_q[i], twin_d[i], T, st);
                for (int t = 0; t < T; t += 16)
                    q8s_gemv(w[i], s.rows, s.cols, packed[i] + size_t(t) * q8_1_bytes(s.cols), want[i] + size_t(t) * stride[i], stride[i], std::min(16, T - t), st);
            }
        };
        const auto launch = [&](int per_warp, bool halves, bool ask, bool once = false) {
            std::vector<ds41::DenseSeg> segs;
            for (size_t i = 0; i < set.size(); ++i) {
                const auto& s = set[i];
                segs.push_back({w[i], tq[s.input] + s.at, td[s.input] + s.at / 32, got[i], s.rows, s.cols, all[s.input], stride[i]});
            }
            ds41::dense_rows(segs.data(), int(segs.size()), T, st, per_warp, halves, ask, once);
        };
        const auto now = [&](int per_warp, bool halves = false, bool ask = false, bool once = false) {
            for (size_t k = 0; k < widths.size(); ++k) ds41::quantize_rows(f32[k], all[k], all[k], nullptr, tq[k], td[k], T, st);
            launch(per_warp, halves, ask, once);
        };
        // cudaMemcpy from pageable memory returns once the data is staged, and a non-blocking stream does not wait for the rest:
        // without this the first launch read the input's last 48 KB before they arrived.
        ck(cudaDeviceSynchronize());
        old();
        ck(cudaStreamSynchronize(st));
        for (const int way : {0, 1, 2, 3})   // (as it was; FNX_DS41_SUM_HALVES; _LOADS_FIRST; that with _WEIGHTS_ONCE)
        for (int per_warp : {0, 1, 2, 4}) {
            now(per_warp, way > 0, way > 1, way > 2);
            ck(cudaStreamSynchronize(st));
            for (size_t i = 0; i < set.size(); ++i) {
                std::vector<float> a(size_t(T) * stride[i]), b(a.size());
                ck(cudaMemcpy(a.data(), want[i], a.size() * 4, cudaMemcpyDeviceToHost));
                ck(cudaMemcpy(b.data(), got[i], b.size() * 4, cudaMemcpyDeviceToHost));
                ++checks;
                if (std::memcmp(a.data(), b.data(), a.size() * 4)) {
                    size_t at = 0, n = 0;
                    for (size_t j = a.size(); j-- > 0;)
                        if (std::memcmp(&a[j], &b[j], 4)) at = j, ++n;
                    // Which one is wrong: the row's sum on the host, from the rows the card quantized.
                    const auto& s = set[i];
                    const int t = int(at / stride[i]), row = int(at % stride[i]);
                    std::vector<int8_t> q(size_t(T) * all[s.input]);
                    std::vector<float> d(q.size() / 32);
                    ck(cudaMemcpy(q.data(), tq[s.input], q.size(), cudaMemcpyDeviceToHost));
                    ck(cudaMemcpy(d.data(), td[s.input], d.size() * 4, cudaMemcpyDeviceToHost));
                    double sum = 0;
                    for (int c = 0; row < s.rows && c < s.cols; ++c)
                        sum += double(host_q[i][size_t(row) * s.cols + c]) * q[size_t(t) * all[s.input] + s.at + c] *
                               __half2float(host_d[i][(size_t(row) * s.cols + c) / 32]) * d[(size_t(t) * all[s.input] + s.at + c) / 32];
                    throw std::runtime_error(std::string(name) + ": matrix " + std::to_string(i) + " at T=" + std::to_string(T) + ", " + std::to_string(per_warp) +
                                             " rows a warp, way " + std::to_string(way) + ": " + std::to_string(n) + " values differ, first t=" + std::to_string(t) + " row " + std::to_string(row) +
                                             ": apart " + std::to_string(a[at]) + ", one launch " + std::to_string(b[at]) + ", host " + std::to_string(sum));
                }
                ck(cudaMemsetAsync(got[i], 0x5a, b.size() * 4, st));
            }
        }
        if (T == 1 || T == 5 || T == 6 || T == 16 || T == 32) {
            const double a = graph_us(st, 60, old);
            std::printf("  %-22s T=%-2d apart %6.1f us (%3.0f GB/s); one launch", name, T, a, bytes / a / 1e3);
            {
                const double b = graph_us(st, 60, [&] { now(0, true); });
                std::printf(" sums by halves: %5.1f us (%3.0f GB/s)", b, bytes / b / 1e3);
            }
            for (int per_warp : {0, 1, 2, 4}) {
                const double b = graph_us(st, 60, [&] { now(per_warp); });
                std::printf(" %s%d: %5.1f us (%3.0f GB/s)", per_warp ? "" : "auto ", per_warp, b, bytes / b / 1e3);
            }
            std::printf("\n");
        }
        if (T <= 8 || T == 11) {
            std::string line;
            for (const bool ask : {false, true}) {
                line += ask ? "; loads first" : " now";
                char one[64];
                for (int per_warp : {0, 1, 2, 4}) {
                    std::snprintf(one, sizeof one, " %s%.1f", per_warp ? "" : "auto ", behind_us(st, other, [&] { launch(per_warp, true, ask); }));
                    line += one;
                }
                if (ask) std::snprintf(one, sizeof one, " (read once: auto %.1f)", behind_us(st, other, [&] { launch(0, true, ask, true); })), line += one;
            }
            std::printf("  %-22s T=%-2d behind other reads, us with 1, 2 and 4 rows a warp:%s\n", name, T, line.c_str());
        }
        for (auto* p : packed) q8_untwin(p);
    }
    cudaStreamDestroy(st);
}
// The drafter's matrices (ds41::dense) with a step's loads by turns with its sums and ahead of them (FNX_DS41_DRAFT_AHEAD): the same bits, and us behind other reads. A draft has five rows a stream
void drafts() {
    const struct { const char* name; int K, nout, groups; } of[] = {{"taps", 15360, 5120, 1}, {"queries, down", 5120, 1280, 1}, {"queries, up", 1280, 32768, 1}, {"keys and values", 5120, 512, 1},
                                                                    {"outputs, down", 4096, 1024, 8}, {"outputs, up", 8192, 5120, 1}, {"a quarter of the head", 5120, 32320, 1}, {"an odd end", 5120, 1001, 1}};
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    for (const auto& m : of) {
        Memory mem;
        auto* other = mem.alloc<int4>(OTHER / 16);
        ck(cudaMemset(other, 1, OTHER));
        const size_t cells = size_t(m.groups) * m.nout * m.K;
        std::vector<int8_t> q(cells);
        std::vector<__half> d(cells / 32);
        unsigned s = 17;
        const auto next = [&] { return s = s * 1664525u + 1013904223u; };
        for (auto& v : q) v = int8_t(int(next() >> 24) % 255 - 127);
        for (auto& v : d) v = __float2half((int(next() >> 16 & 1023) - 512) / 65536.f);
        constexpr int MOST = 30;
        const int ys = m.groups * m.nout;
        std::vector<float> x(size_t(MOST) * m.groups * m.K);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (i / 32 % 11 ? 1 : 0) * (int(next() >> 16 & 4095) - 2048) / 1024.f;
        auto *dq = mem.alloc<int8_t>(cells), *xq = mem.alloc<int8_t>(size_t(MOST) * q8_1_bytes(m.groups * m.K));
        auto* dd = mem.alloc<__half>(d.size());
        auto *dx = mem.alloc<float>(x.size()), *y0 = mem.alloc<float>(size_t(MOST) * ys), *y1 = mem.alloc<float>(size_t(MOST) * ys);
        ck(cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice)), ck(cudaMemcpy(dd, d.data(), d.size() * 2, cudaMemcpyHostToDevice)), ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaDeviceSynchronize());
        ds41::quantize_rows(dx, m.groups * m.K, m.groups * m.K, xq, nullptr, nullptr, MOST, st);
        const Q8S w{dq, reinterpret_cast<uint16_t*>(dd), nullptr};
        const auto go = [&](float* y, int T, bool ahead, bool once) { ds41::dense(w, m.K, m.nout, m.groups, xq, m.groups * m.K / 32, y, ys, T, st, ahead, once); };
        for (const int T : {1, 2, 3, 5, 7, 10, 15, 20, 25, 30}) for (const bool once : {false, true}) {
            ck(cudaMemsetAsync(y0, 0x5a, size_t(MOST) * ys * 4, st)), ck(cudaMemsetAsync(y1, 0x5a, size_t(MOST) * ys * 4, st));
            go(y0, T, false, false), go(y1, T, true, once);
            std::vector<float> a(size_t(MOST) * ys), b(a.size());
            ck(cudaStreamSynchronize(st)), ck(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost)), ck(cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost));
            ++checks;
            if (std::memcmp(a.data(), b.data(), a.size() * 4)) throw std::runtime_error(std::string("the drafter's ") + m.name + " at T=" + std::to_string(T) + (once ? ", read once" : "") + ": other bits");
        }
        for (const int T : {5, 10})
            std::printf("  the drafter's %-22s T=%-2d behind other reads, us: %.1f, loads ahead %.1f, read once %.1f\n", m.name, T, behind_us(st, other, [&] { go(y0, T, false, false); }),
                        behind_us(st, other, [&] { go(y1, T, true, false); }), behind_us(st, other, [&] { go(y1, T, true, true); }));
    }
    cudaStreamDestroy(st);
}
} // namespace
int main(int argc, char** argv) {   // drafts: the drafter's matrices alone
    try {
        if (argc > 1) {
            if (argc > 2 || std::string(argv[1]) != "drafts") throw std::runtime_error("ds41_dense_test [drafts]");
            drafts();
            std::printf("ds41_dense_test: PASS (%d checks)\n", checks);
            return 0;
        }
        // q_a / q_b, grouped o_a / o_b, compressor, Engram and output head
        // widths; a row tail exercises non-tile-aligned output slices.
        for (auto shape : {std::pair<int,int>{5120,1280}, {1280,8192}, {4096,1024}, {2048,5120}, {5120,512}, {6144,257}, {5120,32320}})
            for (int T : {1,6,16})
                for (bool twin : {false,true}) run(shape.first, shape.second, T, twin);
        fused("from the input", {{5120, 1280, 0, 0}, {5120, 512, 0, 0}}, {5120});
        fused("... an owner's", {{5120, 1280, 0, 0}, {5120, 512, 0, 0}, {5120, 512, 0, 0}, {5120, 512, 0, 0}, {5120, 32, 0, 0}}, {5120});
        for (int groups : {1, 2, 4}) {
            const std::string of = std::to_string(groups) + " groups";
            fused(("queries, " + of).c_str(), {{1280, groups * 4096, 0, 0}, {1280, 4096, 0, 0}}, {1280});
            if (groups == 2) fused("queries alone, 2 groups", {{1280, groups * 4096, 0, 0}}, {1280});   // (a layer without an index)
            std::vector<Shape> out;
            for (int g = 0; g < groups; ++g) out.push_back({4096, 1024, 0, g * 4096});
            fused(("outputs, " + of).c_str(), out, {groups * 4096});
            fused(("out again, " + of).c_str(), {{groups * 1024, 5120, 0, 0}}, {groups * 1024});
        }
        std::printf("ds41_dense_test: PASS (%d checks)\n", checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ds41_dense_test: %s\n", e.what());
        return 1;
    }
}
