// What the two programs for the kernels behind src/ds41_tries.hpp share: buffers, a comparison of bytes, and times by turns, today / new / new / today.
//
// A kernel over and over finds its code in the SM and its data in the L2, and looks up to twice as fast as in a window. So each is timed behind 96 KB of other code and 14 MB of other reads as
// well, and that is the number that counts; the loop of its own is printed beside it.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace tries {
inline void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
constexpr int SOIL = 0x5a;
inline bool soiled(float x) { unsigned b; std::memcpy(&b, &x, 4); return b == 0x5a5a5a5au; }   // 1.5e16: no kernel here comes to it
template <class T> struct Buf {
    T* p = nullptr;
    size_t n;
    explicit Buf(size_t count) : n(count) { ck(cudaMalloc(&p, n * sizeof(T))), ck(cudaMemset(p, 0, n * sizeof(T))), ck(cudaDeviceSynchronize()); }
    explicit Buf(const std::vector<T>& v) : Buf(v.size()) { put(v); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    void put(const std::vector<T>& v) {   // (on the card on return: a copy from pageable memory is only staged by then)
        if (v.size() > n) throw std::logic_error("upload past a buffer");
        ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)), ck(cudaDeviceSynchronize());
    }
    void soil() { ck(cudaMemset(p, SOIL, n * sizeof(T))), ck(cudaDeviceSynchronize()); }   // before a kernel writes there: what it leaves alone shows, and is no zero that a kernel could have written
    std::vector<T> get() const { std::vector<T> v(n); ck(cudaDeviceSynchronize()), ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
inline std::mt19937 rng(20261224);
inline std::vector<float> normals(size_t n, float scale = 1) {
    std::normal_distribution<float> d(0, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
template <class T> std::vector<T> any_bytes(size_t n) {
    std::vector<T> v(n);
    auto* b = reinterpret_cast<uint8_t*>(v.data());
    for (size_t i = 0; i < n * sizeof(T); i += 4) { const unsigned r = unsigned(rng()); std::memcpy(b + i, &r, std::min(size_t(4), n * sizeof(T) - i)); }
    return v;
}
inline int checks = 0;
template <class T> void same(const std::vector<T>& x, const std::vector<T>& y, const std::string& what) {
    ++checks;
    if (x.size() != y.size()) throw std::runtime_error(what + ": other sizes");
    if (!std::memcmp(x.data(), y.data(), x.size() * sizeof(T))) return;
    size_t at = 0, wrong = 0;
    for (size_t i = 0; i < x.size(); ++i) if (std::memcmp(&x[i], &y[i], sizeof(T))) at = wrong++ ? at : i;
    throw std::runtime_error(what + ": " + std::to_string(wrong) + " of " + std::to_string(x.size()) + " differ, the first at " + std::to_string(at));
}
template <class T> void same(const Buf<T>& a, const Buf<T>& b, const std::string& what) { same(a.get(), b.get(), what); }

template <int KB>
__global__ void k_code(float b, float c, float* out) {
    float a[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = float(threadIdx.x + k);
#pragma unroll
    for (int i = 0; i < KB * 8; ++i)
#pragma unroll
        for (int k = 0; k < 8; ++k) a[k] = __fmaf_rn(a[k], b, c);
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) s += a[k];
    if (s == 12345.f) *out = s;
}
static __global__ void k_reads(const int4* p, int n, float* out) {
    int s = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) { const int4 v = p[i]; s ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (s == 0x7fffff01) *out = 1.f;
}
struct Other {   // what lies between two launches of a kernel in a window
    static constexpr int WORDS = (14 << 20) / 16;
    Buf<int4> data{size_t(WORDS)};
    Buf<float> out{1};
    void operator()(cudaStream_t st) {
        k_code<96><<<160, 32, 0, st>>>(1.0001f, .001f, out.p);
        k_reads<<<640, 256, 0, st>>>(data.p, WORDS, out.p);
    }
};
struct Graph {
    cudaGraphExec_t x = nullptr;
    template <class F> Graph(cudaStream_t st, F body) {
        cudaGraph_t g;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        body();
        ck(cudaGetLastError()), ck(cudaStreamEndCapture(st, &g)), ck(cudaGraphInstantiate(&x, g, 0)), ck(cudaGraphDestroy(g));
        for (int i = 0; i < 2; ++i) ck(cudaGraphLaunch(x, st));   // (thrown away)
        ck(cudaStreamSynchronize(st));
    }
    ~Graph() { cudaGraphExecDestroy(x); }
    Graph(const Graph&) = delete;
    double us(cudaStream_t st, int reps) const {
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a)), ck(cudaEventCreate(&b)), ck(cudaEventRecord(a, st));
        for (int i = 0; i < reps; ++i) ck(cudaGraphLaunch(x, st));
        ck(cudaEventRecord(b, st)), ck(cudaEventSynchronize(b));
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, a, b));
        cudaEventDestroy(a), cudaEventDestroy(b);
        return 1000. * ms / reps;
    }
};
struct Turns4 { double today = 0, fresh = 0, apart = 0; };   // apart: the widest two of the same kernel's four times lie from each other
template <class A, class B> Turns4 by_turns(A today, B fresh) {
    std::vector<double> a, b;
    for (int i = 0; i < 2; ++i) a.push_back(today()), b.push_back(fresh()), b.push_back(fresh()), a.push_back(today());
    std::sort(a.begin(), a.end()), std::sort(b.begin(), b.end());
    return {(a[1] + a[2]) / 2, (b[1] + b[2]) / 2, std::max(a[3] - a[0], b[3] - b[0])};
}
// us of a kernel, today's and the new one's; and of all its launches in a check of T rows through the model's 40 layers, one behind the other
struct Pair {
    double was = 0, now = 0;
    void add(const Pair& p, double times) { was += times * p.was, now += times * p.now; }
};
inline void a_check(const char* name, int T, const Pair& p) {
    std::printf("CHECK %-14s T=%-2d %8.1f -> %8.1f us, %+6.1f us (%+5.1f%%)\n", name, T, p.was, p.now, p.now - p.was, 100 * (p.now - p.was) / p.was);
    std::fflush(stdout);
}
// us of a launch of `run(false)` and `run(true)`, behind other code and reads and in a loop of its own
template <int EACH = 12, int REPS = 8, class F> Pair compare(cudaStream_t st, Other& other, const std::string& name, int T, F run) {
    const Graph none(st, [&] { for (int i = 0; i < EACH; ++i) other(st); });
    const Graph a(st, [&] { for (int i = 0; i < EACH; ++i) other(st), run(false); }), b(st, [&] { for (int i = 0; i < EACH; ++i) other(st), run(true); });
    const Graph a1(st, [&] { for (int i = 0; i < EACH; ++i) run(false); }), b1(st, [&] { for (int i = 0; i < EACH; ++i) run(true); });
    const double base = none.us(st, REPS) / EACH;
    const auto behind = by_turns([&] { return a.us(st, REPS) / EACH; }, [&] { return b.us(st, REPS) / EACH; });
    const auto loop = by_turns([&] { return a1.us(st, REPS) / EACH; }, [&] { return b1.us(st, REPS) / EACH; });
    const double was = behind.today - base, now = behind.fresh - base;
    std::printf("  %-34s T=%-2d behind other code %7.2f -> %7.2f us (%+6.2f, %+5.1f%%, apart %.2f) | in a loop %7.2f -> %7.2f (%+5.1f%%)\n", name.c_str(), T, was, now, now - was,
                100 * (now - was) / was, behind.apart, loop.today, loop.fresh, 100 * (loop.fresh - loop.today) / loop.today);
    std::fflush(stdout);
    return {was, now};
}
// one part after another, each with a verdict of its own
struct Parts {
    bool failed = false;
    template <class F> void operator()(const char* name, F run) {
        const int before = checks;
        const auto t0 = std::chrono::steady_clock::now();
        const auto took = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        try {
            run();
            std::printf("%s: ok (%d checks, %.0f s)\n", name, checks - before, took());
        } catch (const std::exception& e) {
            std::printf("%s: FAILED: %s (%.0f s)\n", name, e.what(), took()), failed = true;
        }
        std::fflush(stdout);
    }
};
}  // namespace tries
