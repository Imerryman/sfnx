// ds41's first kernels (src/ds41_kernels.*) on one card against the CPU reference (src/ds41_ref.hpp), on random inputs at
// 1, 2, 7, 16 and 64 rows and at the FF slices of ds41::plan's cards for the build's count (4 cards: one stage, FF blocks
// 26/26/10/10; 6 cards: that stage and 36/36; 8 cards: the 4x32 + 4x16 example):
//   make FNX_MODEL=ds41 FNX_NCARD=4 bin/ds41_kern_test && bin/ds41_kern_test
// Every check states its bar where it is made, from the kernel's numerics: f32 sums in another order than the
// reference's, q8_1 activations into the quantized matrices, fast-math exp and rsqrt. The quantized paths are also held
// to an exact emulation of their int8 math (the GPU's own q8_1 rows, dequantized, in double), so a wrong index shows as
// a large error, not one inside the q8_1 bar. Beside the values: the same bits at every window size and grid (the walk),
// the CPU pool's request byte for byte, and every launcher inside a CUDA graph. Exit 0 when every check passes.
#include "../src/ds41_kernels.hpp"
#include "../src/ds41_model.hpp"
#pragma nv_diag_suppress 550   // ds41_ref.hpp's round_grid sets a code it never reads: its (void) quiets g++, not nvcc
#include "../src/ds41_ref.hpp"
#pragma nv_diag_default 550
#include "../src/gguf_layout.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

namespace K = fnx::ds41;
namespace R = fnx::ds41_ref;
constexpr int N = K::N, D = K::D, HC = K::HC, MIX = K::HC_MIX, NEXP = K::NEXP, TOPK = K::TOPK, FF = K::FF, FFB = K::FFB;
constexpr int QB = N / 32;                        // q8_1 blocks of a row of N
constexpr float EPS = 1e-20f, HC_EPS = 1e-6f, LIM = 10.0f, SCALE = 1.5f;
const int ROWS[] = {1, 2, 7, 16, 64};
constexpr int NS = 4;                             // distinct random experts (expert e runs NS's e % NS)
constexpr int CHECK_PICKS = 24;                   // picks held to the CPU math a case (all when fewer)

struct Q81 {   // ggml's block_q8_1
    uint16_t d, s;
    int8_t q[32];
};
struct Q80 {   // ggml's block_q8_0: the GGUF's Q8_0
    uint16_t d;
    int8_t q[32];
};
static_assert(sizeof(Q81) == 36 && sizeof(Q80) == 34, "ggml's blocks");

int fails = 0, checks = 0;
bool check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++fails;
        std::printf("FAIL: %s\n", what.c_str());
    }
    return ok;
}
void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
uint16_t h16(float f) {
    const __half h = __float2half(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
float q81_val(const Q81& b, int i) { return R::f16(b.d) * (float) b.q[i]; }

// an error against its bar, worst over many values: the line says how close to the bar the worst came
struct Bar {
    std::string name;
    double ratio = 0, err = 0;
    long n = 0;
    bool bad = false;
    explicit Bar(std::string s) : name(std::move(s)) {}
    void see(double e, double bound) {
        ++n;
        if (!std::isfinite(e) || !std::isfinite(bound)) {
            bad = true;
            return;
        }
        const double r = bound > 0 ? e / bound : (e > 0 ? INFINITY : 0.0);
        ratio = std::max(ratio, r);
        err = std::max(err, e);
    }
    bool done() {
        const bool ok = !bad && n > 0 && ratio <= 1.0;
        std::printf("  %-4s %-58s %7ld values, worst %.3g (%.2f of its bar)\n", ok ? "ok" : "FAIL", name.c_str(), n, err, ratio);
        check(ok, name);
        return ok;
    }
};

struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t s) : g(s) {}
    float normal(float sd = 1.0f) { return std::normal_distribution<float>(0.0f, sd)(g); }
    float uni(float a, float b) { return std::uniform_real_distribution<float>(a, b)(g); }
    int below(int n) { return (int) (g() % (uint64_t) n); }
    uint8_t byte() { return (uint8_t) g(); }
};

template <class T> struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t m = 0) { alloc(m); }
    void alloc(size_t m) {
        release();
        n = m;
        if (n) {
            cu(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
            cu(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset");
        }
    }
    void release() {
        if (p) cudaFree(p);
        p = nullptr;
        n = 0;
    }
    ~Dev() { release(); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void put(const T* h, size_t m) {
        if (m > n) throw std::runtime_error("Dev::put past the buffer");
        cu(cudaMemcpy(p, h, m * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    void put(const std::vector<T>& v) { put(v.data(), v.size()); }
    std::vector<T> get(size_t m) const {
        std::vector<T> v(m);
        cu(cudaMemcpy(v.data(), p, m * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return v;
    }
    std::vector<T> get() const { return get(n); }
};
template <class T> Dev<T>* up(const std::vector<T>& v) {
    auto* d = new Dev<T>(v.size());
    d->put(v);
    return d;
}
template <class T> bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

// a valid mix state a row: what a boundary leaves (pre, post, comb doubly stochastic), from random mixing numbers
std::vector<float> rand_mix(int T, Rng& g) {
    std::vector<float> mix((size_t) T * MIX);
    for (int t = 0; t < T; ++t) {
        float m[MIX], sc[3] = {g.uni(0.5f, 2.0f), g.uni(0.5f, 2.0f), g.uni(0.5f, 2.0f)}, base[MIX];
        for (int i = 0; i < MIX; ++i) m[i] = g.normal(), base[i] = g.normal(0.5f);
        const R::HCMix a = R::hc_split_sinkhorn(m, sc, base);
        for (int k = 0; k < HC; ++k) mix[(size_t) t * MIX + K::MIX_PRE + k] = a.pre[k], mix[(size_t) t * MIX + K::MIX_POST + k] = a.post[k];
        for (int i = 0; i < 16; ++i) mix[(size_t) t * MIX + K::MIX_COMB + i] = a.comb[i];
    }
    return mix;
}
R::HCMix mix_of(const float* m) {
    R::HCMix a;
    for (int k = 0; k < HC; ++k) a.pre[k] = m[K::MIX_PRE + k], a.post[k] = m[K::MIX_POST + k];
    for (int i = 0; i < 16; ++i) a.comb[i] = m[K::MIX_COMB + i];
    return a;
}
R::Vec row_of(const std::vector<float>& v, int t, int w) { return R::Vec(v.begin() + (size_t) t * w, v.begin() + (size_t) (t + 1) * w); }

// ---------------------------------------------------------------- q8_1 rows (the helpers, and every q8_1 the kernels write)
// a q8_1 block against the f32 values it stands for: the rounding (half a step), the step's f16 rounding (2^-11 of the
// block's largest value), and `rel` of each value for how far the values the kernel quantized are from x
void see_q81(Bar& b, const Q81& q, const float* x, double rel) {
    double amax = 0;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, (double) std::fabs(x[i]));
    const double d = R::f16(q.d);
    for (int i = 0; i < 32; ++i) b.see(std::fabs(q81_val(q, i) - (double) x[i]), 0.505 * d + 6e-4 * amax + rel * std::fabs(x[i]) + 1e-30);
}

void test_q8(Rng& g) {
    std::printf("q8_1 rows (quantize_rows, q81_f16)\n");
    for (int T : ROWS) {
        const int n = 1024 + 32 * g.below(64), xs = n + 64;
        std::vector<float> x((size_t) T * xs);
        for (float& v : x) v = g.normal(g.uni(0.01f, 4.0f));
        for (int i = 0; i < 32; ++i) x[i] = 0.0f;   // an all-zero block: d = 0, q = 0
        Dev<float> dx(x.size());
        dx.put(x);
        Dev<Q81> dq((size_t) T * n / 32);
        Dev<int8_t> dtq((size_t) T * n);
        Dev<float> dtd((size_t) T * n / 32);
        Dev<uint16_t> dh((size_t) T * n);
        K::quantize_rows(dx.p, xs, n, dq.p, dtq.p, dtd.p, T, 0);
        K::q81_f16(dq.p, n, T, dh.p, 0);
        cu(cudaDeviceSynchronize(), "q8");
        const auto q = dq.get();
        const auto tq = dtq.get();
        const auto td = dtd.get();
        const auto h = dh.get();
        Bar b("quantize_rows T=" + std::to_string(T) + " n=" + std::to_string(n) + ": values");
        Bar s("quantize_rows T=" + std::to_string(T) + ": block sums (f16 of the f32 sum)");
        bool twin = true, f16ok = true;
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < n / 32; ++k) {
                const Q81& qb = q[(size_t) t * (n / 32) + k];
                const float* xb = &x[(size_t) t * xs + 32 * k];
                see_q81(b, qb, xb, 1e-6);
                double sum = 0, asum = 0;
                for (int i = 0; i < 32; ++i) sum += xb[i], asum += std::fabs(xb[i]);
                // f16 of an f32 sum: 2^-11 relative, half f16's subnormal step near 0, the f32 sum's own rounding
                s.see(std::fabs(R::f16(qb.s) - sum), std::ldexp(std::fabs(sum), -10) + 3e-8 + 1e-6 * asum);
                for (int i = 0; i < 32; ++i) {
                    twin &= tq[(size_t) t * n + 32 * k + i] == qb.q[i];
                    f16ok &= h[(size_t) t * n + 32 * k + i] == h16(R::f16(qb.d) * (float) qb.q[i]);
                }
                twin &= td[(size_t) t * (n / 32) + k] == R::f16(qb.d);
            }
        b.done();
        s.done();
        check(twin, "quantize_rows T=" + std::to_string(T) + ": the split twin is the q8_1 rows' values and f16 scales");
        check(f16ok, "q81_f16 T=" + std::to_string(T) + ": f16 of d * q, every value");
    }
}

// ---------------------------------------------------------------- the hyper-connections
struct HcIn {
    int T;
    std::vector<float> R, mix, y, fn, scale, base, norm;
};
HcIn hc_inputs(int T, Rng& g) {
    HcIn in{T, {}, {}, {}, {}, {}, {}, {}};
    in.R.resize((size_t) T * D);
    const float ssd[HC] = {1.0f, 0.5f, 2.0f, 1.5f};   // streams of unequal size
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < HC; ++k)
            for (int e = 0; e < N; ++e) in.R[(size_t) t * D + k * N + e] = g.normal(ssd[k]);
    in.mix = rand_mix(T, g);
    in.y.resize((size_t) T * N);
    for (float& v : in.y) v = g.normal(1.5f);
    in.fn.resize((size_t) MIX * D);
    for (float& v : in.fn) v = g.normal(1.5f / std::sqrt((float) D));
    in.scale = {g.uni(0.5f, 2.0f), g.uni(0.5f, 2.0f), g.uni(0.5f, 2.0f)};
    in.base.resize(MIX);
    for (float& v : in.base) v = g.normal();
    in.norm.resize(N);
    for (float& v : in.norm) v = g.uni(0.5f, 1.5f);
    return in;
}
struct HcOut {
    std::vector<float> R, mix, x, tap;
    std::vector<Q81> xq;
    std::vector<int8_t> tq;
    std::vector<float> td;
    unsigned err = 0;
};
// one boundary on the card: write (y), mix (fn), read (norm) and tap as asked; rows [r0, r0 + T) of the inputs
HcOut hc_run(const HcIn& in, int r0, int T, bool write, bool mix, bool read, bool tap, float* scratch, const float* norm = nullptr) {
    Dev<float> R((size_t) T * D), M((size_t) T * MIX), Y((size_t) T * N), F(in.fn.size()), S(3), B(MIX), Nm(N), X((size_t) T * N), Tp((size_t) T * N);
    Dev<Q81> Q((size_t) T * QB);
    Dev<int8_t> TQ((size_t) T * N);
    Dev<float> TD((size_t) T * QB);
    Dev<unsigned> E(1);
    R.put(in.R.data() + (size_t) r0 * D, (size_t) T * D);
    M.put(in.mix.data() + (size_t) r0 * MIX, (size_t) T * MIX);
    Y.put(in.y.data() + (size_t) r0 * N, (size_t) T * N);
    F.put(in.fn);
    S.put(in.scale);
    B.put(in.base);
    Nm.put(norm ? std::vector<float>(norm, norm + N) : in.norm);
    K::HcWrite w;
    if (write) w.y = Y.p;
    K::HcMix m;
    if (mix) m = K::HcMix{F.p, S.p, B.p};
    K::HcRead r;
    if (read) r = K::HcRead{Nm.p, X.p, Q.p, TQ.p, TD.p};
    K::hc_boundary(R.p, M.p, w, m, r, tap ? Tp.p : nullptr, scratch, E.p, T, EPS, HC_EPS, 0);
    cu(cudaDeviceSynchronize(), "hc_boundary");
    HcOut o;
    o.R = R.get();
    o.mix = M.get();
    o.x = X.get();
    o.tap = Tp.get();
    o.xq = Q.get();
    o.tq = TQ.get();
    o.td = TD.get();
    o.err = E.get()[0];
    return o;
}

// the boundary's outputs against the reference, rows [r0, r0 + T) of the inputs
void hc_against_ref(const std::string& tag, const HcIn& in, int r0, int T, const HcOut& o, bool write, bool mix, bool read, bool tap,
                    const float* norm) {
    Bar bR(tag + ": R' (the write folded in)"), bT(tag + ": tap (the streams' mean)"), bM(tag + ": pre / post / comb"),
        bS(tag + ": comb's columns sum to 1"), bX(tag + ": x (rmsnorm of the lagged read)"), bQ(tag + ": xq against x");
    bool untouched = true, twin = true;
    for (int t = 0; t < T; ++t) {
        const int ti = r0 + t;
        const R::Vec X = row_of(in.R, ti, D);
        const R::HCMix prev = mix_of(&in.mix[(size_t) ti * MIX]);
        const R::Vec Xn = write ? R::hc_post(row_of(in.y, ti, N), X, prev) : X;
        for (int k = 0; k < HC; ++k)
            for (int e = 0; e < N; ++e) {
                // five f32 products and sums in the reference's order; the card fuses them (FMA): at most one rounding
                // each apart, 5 * 2^-24 of their magnitudes
                double mag = std::fabs((double) Xn[k * N + e]);
                if (write) {
                    mag = std::fabs(prev.post[k] * in.y[(size_t) ti * N + e]);
                    for (int j = 0; j < HC; ++j) mag += std::fabs(prev.comb[4 * j + k] * X[j * N + e]);
                }
                bR.see(std::fabs(o.R[(size_t) t * D + k * N + e] - Xn[k * N + e]), 1e-6 * mag + 1e-30);
            }
        if (tap)
            for (int e = 0; e < N; ++e) {
                double s = 0, a = 0;
                for (int k = 0; k < HC; ++k) s += Xn[k * N + e], a += std::fabs(Xn[k * N + e]);
                bT.see(std::fabs(o.tap[(size_t) t * N + e] - s / 4), 1e-6 * a + 1e-30);
            }
        if (mix) {
            // the 24 mixes are f32 sums of 20480 products (rounding ~sqrt(20480) 2^-24 of their partial sums, ~1e-5 of
            // a mix of size ~1-3, in either order), through sigmoid / softmax (slope <= |scale| <= 2) and Sinkhorn's
            // normalizations (contractive): 1e-4
            const R::HCMix a = R::hc_mixes(Xn, in.fn.data(), in.scale.data(), in.base.data());
            const float* g = &o.mix[(size_t) t * MIX];
            for (int k = 0; k < HC; ++k) {
                bM.see(std::fabs(g[K::MIX_PRE + k] - a.pre[k]), 1e-4);
                bM.see(std::fabs(g[K::MIX_POST + k] - a.post[k]), 1e-4);
            }
            for (int i = 0; i < 16; ++i) bM.see(std::fabs(g[K::MIX_COMB + i] - a.comb[i]), 1e-4);
            for (int k = 0; k < HC; ++k) {
                double s = 0;
                for (int j = 0; j < HC; ++j) s += g[K::MIX_COMB + 4 * j + k];
                bS.see(std::fabs(s - 1.0), 1e-4);   // 1 / (1 + 4e-6) and roundings: the reference's own eps
            }
        } else {
            untouched &= std::memcmp(&o.mix[(size_t) t * MIX], &in.mix[(size_t) ti * MIX], MIX * sizeof(float)) == 0;
        }
        if (read) {
            R::Vec x = R::hc_pre(Xn, prev.pre);
            double zz = 0;
            for (int e = 0; e < N; ++e) zz += (double) x[e] * x[e];
            const double rs = 1.0 / std::sqrt(zz / N + EPS);
            R::rmsnorm(x.data(), norm, N);
            for (int e = 0; e < N; ++e) {
                // x = z rs norm: rs is an f32 sum of 5120 squares in another order (~1e-6) and a fast-math rsqrt (2 ulp),
                // 1e-5 of x; z is 4 products in the reference's order, fused on the card: up to 4 roundings of their
                // magnitudes apart, which cancellation can make large against z itself
                double mag = 0;
                for (int k = 0; k < HC; ++k) mag += std::fabs(prev.pre[k] * Xn[k * N + e]);
                bX.see(std::fabs(o.x[(size_t) t * N + e] - x[e]), 1e-5 * std::fabs(x[e]) + 1e-6 * mag * rs * std::fabs(norm[e]) + 1e-30);
            }
            for (int k = 0; k < QB; ++k) {
                see_q81(bQ, o.xq[(size_t) t * QB + k], &x[32 * k], 1e-5);
                for (int i = 0; i < 32; ++i) twin &= o.tq[(size_t) t * N + 32 * k + i] == o.xq[(size_t) t * QB + k].q[i];
                twin &= o.td[(size_t) t * QB + k] == R::f16(o.xq[(size_t) t * QB + k].d);
            }
        }
    }
    bR.done();
    if (tap) bT.done();
    if (mix) {
        bM.done();
        bS.done();
    } else {
        check(untouched, tag + ": the mix state left as it was (no mixes asked)");
    }
    if (read) {
        bX.done();
        bQ.done();
        check(twin, tag + ": xq's split twin");
    }
    check(o.err == 0, tag + ": no barrier timeout (err " + std::to_string(o.err) + ")");
}

void test_hc(Rng& g, float* scratch, float* scratch_walk, float* scratch_apart) {
    std::printf("hyper-connections (hc_init, hc_boundary, head_collapse)\n");
    for (int T : ROWS) {
        const HcIn in = hc_inputs(T, g);
        const std::string tT = "T=" + std::to_string(T);
        // the whole boundary: write, tap, mixes, read
        const HcOut full = hc_run(in, 0, T, true, true, true, true, scratch);
        hc_against_ref("boundary " + tT, in, 0, T, full, true, true, true, true, in.norm.data());
        // the same with the shares walked by 37 blocks: the same bits
        const HcOut walk = hc_run(in, 0, T, true, true, true, true, scratch_walk);
        check(same_bytes(full.R, walk.R) && same_bytes(full.mix, walk.mix) && same_bytes(full.x, walk.x) && same_bytes(full.xq, walk.xq) &&
                  same_bytes(full.tap, walk.tap),
              "boundary " + tT + ": 37 blocks walking the 80 shares give the same bits as 80");
        // and in two launches without a barrier, whatever it is asked for
        for (int what = 0; what < 4; ++what) {
            const bool write = what != 1, mix = what < 2, read = what != 3, tap = what == 0 || what == 3;
            const HcOut one = hc_run(in, 0, T, write, mix, read, tap, scratch), two = hc_run(in, 0, T, write, mix, read, tap, scratch_apart);
            check(same_bytes(one.R, two.R) && same_bytes(one.mix, two.mix) && (!read || (same_bytes(one.x, two.x) && same_bytes(one.xq, two.xq) && same_bytes(one.tq, two.tq))) &&
                      (!tap || same_bytes(one.tap, two.tap)) && !two.err,
                  "boundary " + tT + " in two launches, " + (write ? "write " : "") + (mix ? "mix " : "") + (read ? "read" : "") + ": the same bits as in one");
        }
        // a row alone gives the bits it gets in the window
        if (T > 1) {
            bool same = true;
            for (int r : {0, T / 2, T - 1}) {
                const HcOut one = hc_run(in, r, 1, true, true, true, true, scratch);
                same &= std::memcmp(one.R.data(), full.R.data() + (size_t) r * D, D * 4) == 0 &&
                        std::memcmp(one.mix.data(), full.mix.data() + (size_t) r * MIX, MIX * 4) == 0 &&
                        std::memcmp(one.x.data(), full.x.data() + (size_t) r * N, N * 4) == 0 &&
                        std::memcmp(one.xq.data(), full.xq.data() + (size_t) r * QB, QB * sizeof(Q81)) == 0;
            }
            check(same, "boundary " + tT + ": rows 0, T/2, T-1 alone give the bits they get in the window");
        }
        // the first boundary (nothing pending), the head's collapse (no mixes, output_norm), a write alone (the hand-off)
        hc_against_ref("first boundary " + tT, in, 0, T, hc_run(in, 0, T, false, true, true, false, scratch), false, true, true, false,
                       in.norm.data());
        std::vector<float> onorm(N);
        for (float& v : onorm) v = g.uni(0.2f, 3.0f);
        {
            Dev<float> R((size_t) T * D), M((size_t) T * MIX), Y((size_t) T * N), Nm(N), X((size_t) T * N);
            Dev<Q81> Q((size_t) T * QB);
            Dev<unsigned> E(1);
            R.put(in.R);
            M.put(in.mix);
            Y.put(in.y);
            Nm.put(onorm);
            K::head_collapse(R.p, M.p, K::HcWrite{Y.p, N}, K::HcRead{Nm.p, X.p, Q.p, nullptr, nullptr}, scratch, E.p, T, EPS, 0);
            cu(cudaDeviceSynchronize(), "head_collapse");
            HcOut o;
            o.R = R.get();
            o.mix = M.get();
            o.x = X.get();
            o.xq = Q.get();
            o.tq.assign((size_t) T * N, 0);
            o.td.assign((size_t) T * QB, 0);
            for (int t = 0; t < T; ++t)
                for (int k = 0; k < QB; ++k) {
                    for (int i = 0; i < 32; ++i) o.tq[(size_t) t * N + 32 * k + i] = o.xq[(size_t) t * QB + k].q[i];
                    o.td[(size_t) t * QB + k] = R::f16(o.xq[(size_t) t * QB + k].d);
                }
            o.err = E.get()[0];
            hc_against_ref("head collapse " + tT, in, 0, T, o, true, false, true, false, onorm.data());
        }
        hc_against_ref("write alone " + tT, in, 0, T, hc_run(in, 0, T, true, false, false, true, scratch), true, false, false, true, nullptr);
        // the window's start
        {
            std::vector<float> emb((size_t) T * N);
            for (float& v : emb) v = g.normal();
            Dev<float> E(emb.size()), R((size_t) T * D), M((size_t) T * MIX);
            E.put(emb);
            K::hc_init(E.p, R.p, M.p, T, 0);
            cu(cudaDeviceSynchronize(), "hc_init");
            const auto r = R.get();
            const auto m = M.get();
            bool ok = true;
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < HC; ++k) ok &= std::memcmp(&r[(size_t) t * D + k * N], &emb[(size_t) t * N], N * 4) == 0;
                for (int i = 0; i < MIX; ++i) ok &= m[(size_t) t * MIX + i] == (i == K::MIX_PRE ? 1.0f : 0.0f);
            }
            check(ok, "hc_init " + tT + ": four copies of the embedding, pre (1, 0, 0, 0)");
        }
    }
}

// ---------------------------------------------------------------- Engram's gate
void test_engram(Rng& g) {
    std::printf("Engram gate (engram_gate)\n");
    for (int T : ROWS)
        for (bool write : {true, false}) {
            const HcIn in = hc_inputs(T, g);
            const int kvs = (HC + 1) * N + 32;
            std::vector<float> kv((size_t) T * kvs), gw((size_t) HC * N);
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < (HC + 1) * N; ++i) kv[(size_t) t * kvs + i] = g.normal(i < HC * N ? 1.0f : 0.7f);
            for (float& v : gw) v = g.uni(0.5f, 1.5f);
            Dev<float> R((size_t) T * D), M((size_t) T * MIX), Y((size_t) T * N), KV(kv.size()), GW(gw.size());
            R.put(in.R);
            M.put(in.mix);
            Y.put(in.y);
            KV.put(kv);
            GW.put(gw);
            K::engram_gate(R.p, M.p, write ? K::HcWrite{Y.p, N} : K::HcWrite{}, KV.p, kvs, GW.p, T, EPS, 0);
            cu(cudaDeviceSynchronize(), "engram_gate");
            const auto out = R.get();
            Bar b("engram T=" + std::to_string(T) + (write ? " (with the write)" : " (nothing pending)") + ": R''");
            for (int t = 0; t < T; ++t) {
                const R::Vec X0 = row_of(in.R, t, D);
                const R::HCMix prev = mix_of(&in.mix[(size_t) t * MIX]);
                R::Vec X = write ? R::hc_post(row_of(in.y, t, N), X0, prev) : X0;
                const R::Vec Xf = X;
                const float* key = &kv[(size_t) t * kvs];
                const float* val = key + HC * N;
                R::engram_gate(X, key, val, gw.data());
                for (int k = 0; k < HC; ++k) {
                    // the normalized dot (in double, for the bar): f32 sums of 5120 products in two orders, each a random
                    // walk of roundings of partial sums of size <= ~1 (~4e-6 typical, 2e-5 allowed); through
                    // sign * sqrt(max(|v|, 1e-6)) (slope 1 / (2 sqrt|v|)) and the sigmoid (slope <= 1/4)
                    double dt = 0, hh = 0, kk = 0;
                    for (int e = 0; e < N; ++e) {
                        dt += (double) Xf[k * N + e] * gw[k * N + e] * key[k * N + e];
                        hh += (double) Xf[k * N + e] * Xf[k * N + e];
                        kk += (double) key[k * N + e] * key[k * N + e];
                    }
                    const double v = dt / (std::sqrt(hh / N) * std::sqrt(kk / N) * std::sqrt((double) N));
                    const double dgate = 0.25 * 2e-5 / (2 * std::sqrt(std::max(std::fabs(v), 1e-6))) + 1e-6;
                    for (int e = 0; e < N; ++e) {
                        double mag = std::fabs((double) Xf[k * N + e]);
                        if (write) {
                            mag = std::fabs(prev.post[k] * in.y[(size_t) t * N + e]);
                            for (int j = 0; j < HC; ++j) mag += std::fabs(prev.comb[4 * j + k] * X0[j * N + e]);
                        }
                        b.see(std::fabs(out[(size_t) t * D + k * N + e] - X[k * N + e]), 1e-6 * mag + dgate * std::fabs(val[e]) + 1e-30);
                    }
                }
            }
            b.done();
        }
}

// ---------------------------------------------------------------- the router and the request
struct RouterW {
    std::vector<float> W, bias;
};
RouterW router_w(Rng& g) {
    RouterW r;
    r.W.resize((size_t) NEXP * N);
    for (float& v : r.W) v = g.normal(2.0f / std::sqrt((float) N));
    r.bias.resize(NEXP);
    for (float& v : r.bias) v = g.normal(0.3f);
    return r;
}
// a window's jobs and entries as the router must make them: one job per JOB_ROWS of a VRAM expert's picks, numbered by
// their first pick, rows in pick order; one entry per cold expert at its first pick
struct CpuRoute {
    std::vector<fnx::Job> jobs;
    std::vector<unsigned> gmask;
    std::vector<std::vector<int>> ents;   // each: the expert, then its picks
};
CpuRoute cpu_jobs(const std::vector<int>& topi, int T, const std::vector<int>* slot_of) {
    CpuRoute c;
    c.gmask.assign(T, 0u);
    std::map<int, int> count, cur, ent;
    for (int p = 0; p < T * TOPK; ++p) {
        const int e = topi[p], t = p / TOPK, r = count[e]++;
        if (!slot_of || (*slot_of)[e] >= 0) {
            if (r % K::JOB_ROWS == 0) {
                cur[e] = (int) c.jobs.size();
                fnx::Job j{};
                j.w = e;
                c.jobs.push_back(j);
            }
            fnx::Job& j = c.jobs[cur[e]];
            j.y[j.n] = t;
            j.out[j.n] = p;
            ++j.n;
            c.gmask[t] |= 1u << (p % TOPK);
        } else {
            if (r == 0) {
                ent[e] = (int) c.ents.size();
                c.ents.push_back({e});
            }
            c.ents[ent[e]].push_back(p);
        }
    }
    return c;
}
bool same_job(const fnx::Job& a, const fnx::Job& b) {
    if (a.w != b.w || a.n != b.n) return false;
    for (int s = 0; s < a.n; ++s)
        if (a.y[s] != b.y[s] || a.out[s] != b.out[s]) return false;
    return true;
}

struct RouteRun {
    std::vector<float> logits, topw;
    std::vector<int> topi;
    std::vector<fnx::Job> jobs;
    int njobs = 0, ncpu = 0;
    std::vector<unsigned> gmask;
    unsigned counter = 0;
};
void route_check(const std::string& tag, const RouterW& rw, const std::vector<float>& x, int T, const std::vector<int>* slot_of, const RouteRun& o,
                 CpuRoute* expect = nullptr) {
    Bar bl(tag + ": logits (double dot as the bar's reference)"), bw(tag + ": weights (reference router on the card's logits)");
    int near_ties = 0;
    bool ids_ok = true;
    for (int t = 0; t < T; ++t) {
        // an f32 dot of 5120 products: a lane's chain of 80 FMAs, a warp's tree of 5 sums and the two halves' sum is at
        // most 86 roundings of 2^-24 of the products' magnitudes away from the exact dot
        for (int e = 0; e < NEXP; ++e) {
            double s = 0, a = 0;
            for (int i = 0; i < N; ++i) {
                const double p = (double) rw.W[(size_t) e * N + i] * x[(size_t) t * N + i];
                s += p;
                a += std::fabs(p);
            }
            bl.see(std::fabs(o.logits[(size_t) t * NEXP + e] - s), 6e-6 * a + 1e-30);
        }
        const R::Routing ref = R::router(row_of(o.logits, t, NEXP), rw.bias.data(), TOPK, SCALE);
        for (int k = 0; k < TOPK; ++k) {
            const int gi = o.topi[(size_t) t * TOPK + k], ri = ref.ids[k];
            if (gi != ri) {
                // a near tie of biased scores (the card's exp is fast-math): allowed, counted
                auto sc = [&](int e) {
                    const double l = o.logits[(size_t) t * NEXP + e];
                    return std::sqrt(l > 20 ? l : std::log1p(std::exp(l))) + rw.bias[e];
                };
                if (std::fabs(sc(gi) - sc(ri)) <= 1e-5 * (1 + std::fabs(sc(ri)))) ++near_ties;
                else ids_ok = false;
                continue;
            }
            // sqrt(softplus) with fast-math exp (~1e-6 relative), the sum of six and a division: 1e-5 relative
            bw.see(std::fabs(o.topw[(size_t) t * TOPK + k] - ref.weights[k]), 1e-5 * ref.weights[k] + 1e-30);
        }
    }
    bl.done();
    bw.done();
    check(ids_ok, tag + ": the top 6 by biased score, the lower expert on a tie (" + std::to_string(near_ties) + " near ties)");
    const CpuRoute c = cpu_jobs(o.topi, T, slot_of);
    bool jobs_ok = o.njobs == (int) c.jobs.size();
    for (int j = 0; jobs_ok && j < o.njobs; ++j) jobs_ok = same_job(o.jobs[j], c.jobs[j]);
    check(jobs_ok, tag + ": " + std::to_string(c.jobs.size()) + " jobs, one per " + std::to_string(K::JOB_ROWS) +
                       " picks of an expert in VRAM, by first pick, rows in pick order");
    check(o.gmask == c.gmask, tag + ": gmask (the picks the cards compute)");
    check(o.ncpu == (int) c.ents.size(), tag + ": " + std::to_string(c.ents.size()) + " cold experts for the CPU pool");
    check(o.counter == 0, tag + ": the block counter back at zero");
    if (expect) *expect = c;
}

struct Mailbox {
    fnx::cpu::MbLayout L;
    void* base = nullptr;
    explicit Mailbox(int slots, int rows = 16) {
        L.k_in = N;
        L.n_out = N;
        L.parts = 2;
        L.max_ent = rows * TOPK;
        L.slots = slots;
        cu(cudaHostAlloc(&base, L.bytes(), cudaHostAllocPortable | cudaHostAllocMapped), "cudaHostAlloc (mapped)");
        std::memset(base, 0, L.bytes());
        void* dp = nullptr;
        cu(cudaHostGetDevicePointer(&dp, base, 0), "mapped pointer");
        if (dp != base) throw std::runtime_error("mapped memory has another address on the card");
    }
    ~Mailbox() { cudaFreeHost(base); }
};

// the request the lead card left for call seq against what the router decided
void request_check(const std::string& tag, const Mailbox& mb, uint32_t seq, int layer, int T, const std::vector<Q81>& xq, const RouteRun& o,
                   const CpuRoute& c) {
    using namespace fnx::cpu;
    const MbReqHead* r = mb.L.req(mb.base, mb.L.slot_of(seq));
    const MbRespHead* a = mb.L.resp(mb.base, mb.L.slot_of(seq));
    const bool rows = std::memcmp(mb.L.q8((MbReqHead*) r), xq.data(), (size_t) T * mb.L.q8_row()) == 0;
    check(rows, tag + ": the request's q8_1 rows are the window's, byte for byte");
    check(a->seq == 0, tag + ": no answer written (the wait and its self-answer are WP6's)");
    if (c.ents.empty()) {
        check(r->seq == 0, tag + ": nothing cold: the request not published (seq " + std::to_string(r->seq) + ")");
        return;
    }
    bool ok = r->seq == seq && r->layer == layer && r->nrows == T && r->nent == (int) c.ents.size() && r->flags == 0;
    check(ok, tag + ": the request's head: seq " + std::to_string(r->seq) + " (want " + std::to_string(seq) + "), layer, " + std::to_string(r->nrows) +
                  " rows, " + std::to_string(r->nent) + " entries");
    const MbEnt* en = mb.L.ent((MbReqHead*) r);
    bool ents = true;
    for (size_t i = 0; i < c.ents.size() && i < (size_t) r->nent; ++i) {
        const int n = (int) c.ents[i].size() - 1;
        ents &= en[i].expert == c.ents[i][0] && en[i].n == n;
        for (int s = 0; s < n && s < MB_ENT_ROWS; ++s) {
            const int p = c.ents[i][1 + s];
            ents &= en[i].row[s] == p / TOPK && std::memcmp(&en[i].w[s], &o.topw[p], 4) == 0;
        }
    }
    check(ents, tag + ": the entries: each cold expert, its rows in pick order and their weights");
}

RouteRun route_run(const RouterW& rw, const std::vector<float>& x, int T, const std::vector<int>* slot_of, Mailbox* mb, unsigned tag, int call,
                   int layer, std::vector<Q81>* xq_out = nullptr, bool narrow = false, bool compact = false, unsigned flag = 0) {   // flag: what the card has flagged before
    Dev<float> W(rw.W.size()), B(NEXP), X(x.size()), L((size_t) T * NEXP), TW((size_t) T * TOPK);
    Dev<int> TI((size_t) T * TOPK), NJ(1), NC(1), SL(NEXP);
    Dev<fnx::Job> J(K::route_jobs_cap(T));
    Dev<unsigned> GM(T), CT(1), TG(1);
    Dev<Q81> XQ((size_t) T * QB);
    W.put(rw.W);
    B.put(rw.bias);
    X.put(x);
    if (slot_of) SL.put(*slot_of);
    TG.put(&tag, 1);
    K::quantize_rows(X.p, N, N, XQ.p, nullptr, nullptr, T, 0);
    K::RouteW w{W.p, B.p, SCALE, slot_of ? SL.p : nullptr};
    Dev<uint16_t> W16(narrow ? rw.W.size() : 1);
    if (narrow) {
        Dev<unsigned> lost(1);
        K::narrow_router(W.p, rw.W.size(), W16.p, lost.p, 0);
        if (lost.get()[0]) throw std::runtime_error("route_run: weights that are not BF16");
        w.W16 = W16.p, w.W = nullptr, w.once = compact && T % 2;   // (RouteW::once, at odd numbers of rows)
    }
    K::RouteOut o{L.p, TI.p, TW.p, J.p, NJ.p, GM.p, NC.p, CT.p};
    Dev<float> soft(compact ? L.n : 0);
    o.soft = soft.p;
    K::Publish pub;
    Dev<unsigned> err(1);
    err.put(&flag, 1);
    if (mb) {
        pub.err = err.p;
        pub.base = mb->base;
        pub.L = mb->L;
        pub.xq = XQ.p;
        pub.tag = TG.p;
        pub.call = call;
        pub.layer = layer;
    }
    K::route(w, X.p, o, mb ? &pub : nullptr, T, 0);
    cu(cudaDeviceSynchronize(), "route");
    RouteRun r;
    r.logits = L.get();
    r.topi = TI.get();
    r.topw = TW.get();
    r.njobs = NJ.get()[0];
    r.ncpu = NC.get()[0];
    r.jobs = J.get();
    r.gmask = GM.get();
    r.counter = CT.get()[0];
    if (xq_out) *xq_out = XQ.get();
    return r;
}

// The next layer's router over these rows (route_hint) against the same in double: the cold experts by how far their picks stand
// above each row's first one not taken, the most first. Rows near a tie in the double sums are drawn again.
void test_hint(Rng& g, const RouterW& rw) {
    std::printf("a guess at the next layer's cold experts (route_hint)\n");
    void* mem = nullptr;
    cu(cudaHostAlloc(&mem, sizeof(K::Hint), cudaHostAllocPortable | cudaHostAllocMapped), "cudaHostAlloc (mapped)");
    auto* out = static_cast<volatile K::Hint*>(mem);
    std::memset(mem, 0, sizeof(K::Hint));
    Dev<float> W(rw.W.size()), B(NEXP), Q(N), L((size_t) K::TMAX * NEXP);
    Dev<int> SL(NEXP);
    Dev<unsigned> CT(1), TG(1);
    W.put(rw.W), B.put(rw.bias);
    std::vector<int> slot(NEXP);
    std::vector<float> ratio(N);
    unsigned tag = 7;
    bool same = true, head = true, clear = true;
    int cold = 0;
    for (int T : {1, 3, 5, 16, 32})
        for (int scaled = 0; scaled < 2; ++scaled) {
            for (int& v : slot) v = g.below(4) ? 1 : -1;
            for (float& v : ratio) v = scaled ? g.uni(0.5f, 1.5f) : 1.f;
            Dev<float> X((size_t) T * N);
            std::vector<float> x((size_t) T * N);
            for (float& v : x) v = g.normal();
            X.put(x), Q.put(ratio), SL.put(slot), TG.put(&++tag, 1);
            K::route_hint({W.p, B.p, SCALE, SL.p}, scaled ? Q.p : nullptr, X.p, L.p, CT.p, TG.p, static_cast<K::Hint*>(mem), 11, T, 0);
            cu(cudaDeviceSynchronize(), "route_hint");
            std::map<int, double> sure;
            for (int t = 0; t < T; ++t) {
                std::vector<std::pair<double, int>> v;
                for (int e = 0; e < NEXP; ++e) {
                    double s = 0;
                    for (int i = 0; i < N; ++i) s += (double) rw.W[(size_t) e * N + i] * x[(size_t) t * N + i] * ratio[i];
                    v.push_back({-(std::sqrt(s > 20 ? s : std::log1p(std::exp(s))) + rw.bias[e]), e});
                }
                std::partial_sort(v.begin(), v.begin() + TOPK + 1, v.end());
                for (int k = 0; k < TOPK; ++k)
                    if (slot[v[k].second] < 0) sure[v[k].second] += v[TOPK].first - v[k].first;
            }
            std::vector<std::pair<double, int>> best;
            for (const auto& [e, m] : sure) best.push_back({-m, e});
            std::sort(best.begin(), best.end());
            const int n = std::min<int>((int) best.size(), K::Hint::MOST);
            head &= out->seq == tag * 64 + 11 && out->layer == 11 && out->n == n;
            for (int i = 0; i < n && i < out->n; ++i) {
                const int e = out->expert[i];
                same &= e == best[i].second || (sure.count(e) && std::fabs(sure[e] + best[i].first) < 1e-4);   // (or level with it)
            }
            clear &= CT.get()[0] == 0;
            cold += n;
        }
    check(head, "hints: sequence, layer and count");
    check(same && cold > 0, "hints: " + std::to_string(cold) + " cold experts in the order of the double sums");
    check(clear, "hints: the block counter back at zero");
    cudaFreeHost(mem);
}

// Requests as fast as the card makes them, each with other rows, taken by a host thread the moment its number shows: every byte of it has to be there. The
// thread checks a slot, wipes it and lets the card go on. Up to a prompt window's 32 rows. Then how long from a launch to the number, one request at a time
__global__ void k_next_rows(unsigned* rows, int n, unsigned* tag) {
    const unsigned t = *tag + 1u;   // the number this launch's request will have
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) rows[i] = t * 2654435761u + unsigned(i) * 40503u;
}
__global__ void k_next_tag(unsigned* tag) { if (!threadIdx.x) ++*tag; }
// A card that has flagged anything, whatever it was, leaves the mailbox alone: no rows, no entries, no head, no number. And one that has not asks
void test_flagged(Rng& g, const RouterW& rw) {
    std::vector<int> cold(NEXP, -1);
    for (const int T : {1, 6, 16})
        for (const int form : {0, 1, 2, 3})
            for (const unsigned flag : {0u, 1u, 4096u}) {
                std::vector<float> x((size_t) T * N);
                for (float& v : x) v = g.normal();
                Mailbox mb(64);
                std::memset(mb.base, 0xa5, mb.L.bytes());
                const uint32_t seq = 77u * 64u + 9u;
                const RouteRun o = route_run(rw, x, T, &cold, &mb, 77u, 9, 4, nullptr, form & 1, form & 2, flag);
                const auto* at = static_cast<const unsigned char*>(mb.base);
                size_t touched = 0;
                for (size_t i = 0; i < mb.L.bytes(); ++i) touched += at[i] != 0xa5;
                const bool asked = mb.L.req(mb.base, mb.L.slot_of(seq))->seq == seq;
                const std::string what = "T=" + std::to_string(T) + (form & 1 ? ", BF16" : "") + (form & 2 ? ", compact" : "") + ", a card with error bits " + std::to_string(flag);
                check(flag ? !touched && !asked : asked && touched > (size_t) T * mb.L.q8_row() / 2, what + ": " + std::to_string(touched) + " bytes of the mailbox written" + (asked ? ", with the number" : ""));
                check(o.ncpu > 0 && !o.counter, what + ": its cold experts, and the counter back at zero");
            }
}

// FNX_DS41_STORE's experts in a window's router: a job on every card of the stage and no work for the CPU, like one that has a slot; the pick's bit in gmask only on a card that has the slices
void test_store_route(Rng& g, const RouterW& rw) {
    for (const int T : {1, 6, 16})
        for (const int form : {0, 1, 2, 3}) {
            std::vector<int> slot(NEXP), here, elsewhere;
            std::vector<char> extra(NEXP);
            for (int e = 0; e < NEXP; ++e) { const float u = g.uni(0, 1); slot[e] = u < .3f ? K::SLOT_CPU : e, extra[e] = u > .6f; }
            here = elsewhere = slot;
            for (int e = 0; e < NEXP; ++e) if (extra[e]) here[e] = K::SLOT_STORE, elsewhere[e] = K::SLOT_ELSEWHERE;
            std::vector<float> x((size_t) T * N);
            for (float& v : x) v = g.normal();
            RouteRun o[3];
            Mailbox ma(64), mb(64), mc(64);
            Mailbox* box[3] = {&ma, &mb, &mc};
            const std::vector<int>* slots[3] = {&slot, &here, &elsewhere};
            for (int i = 0; i < 3; ++i) o[i] = route_run(rw, x, T, slots[i], box[i], 5u, 9, 4, nullptr, form & 1, form & 2);
            int picks = 0;
            for (int i = 1; i < 3; ++i) {
                const std::string what = "T=" + std::to_string(T) + (form & 1 ? ", BF16" : "") + (form & 2 ? ", compact" : "") + (i == 1 ? ", the store's experts here" : ", the store's experts elsewhere");
                bool jobs = o[i].njobs == o[0].njobs && o[i].ncpu == o[0].ncpu;
                for (int j = 0; jobs && j < o[0].njobs; ++j) {
                    const fnx::Job &a = o[0].jobs[(size_t) j], &b = o[i].jobs[(size_t) j];
                    jobs = a.w == b.w && a.n == b.n;
                    for (int k = 0; jobs && k < a.n; ++k) jobs = a.y[k] == b.y[k] && a.out[k] == b.out[k];
                }
                check(jobs && o[i].topi == o[0].topi && o[i].topw == o[0].topw, what + ": other picks or jobs than with slots");
                check(!std::memcmp(box[i]->base, box[0]->base, box[0]->L.bytes()), what + ": another request to the CPU");
                bool mask = true;
                for (int t = 0; t < T; ++t) {
                    unsigned want = o[0].gmask[(size_t) t];
                    for (int k = 0; k < TOPK; ++k)
                        if (extra[(size_t) o[0].topi[(size_t) t * TOPK + k]]) {
                            ++picks;
                            if (i == 2) want &= ~(1u << k);
                        }
                    mask = mask && o[i].gmask[(size_t) t] == want;
                }
                check(mask, what + ": the picks that have their parts on this card");
            }
            check(picks > 0, "T=" + std::to_string(T) + ": no pick of the store's");
        }
}

// form 0: the router without any of the window's settings; 1: as it is served (short, BF16); 2: that with FNX_DS41_ONE_FENCE
void test_request_order(Rng& g, const RouterW& rw, int form) {
    using namespace fnx::cpu;
    constexpr int CALL = 7, LAYER = 3, MANY = 20000, ONE = 400;
    cudaStream_t st;
    cu(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    std::vector<int> slot(NEXP);
    for (int e = 0; e < NEXP; ++e) slot[e] = g.uni(0, 1) < 0.4f ? -1 : e;
    for (int T : {1, 6, 16, 32}) {
        std::vector<float> x((size_t) T * N);
        for (float& v : x) v = g.normal();
        double us = 0;
        long wrong = 0;
        {
            Mailbox mb(16, T);
            Dev<float> W(rw.W.size()), B(NEXP), X(x.size()), L((size_t) T * NEXP), TW((size_t) T * TOPK);
            Dev<int> TI((size_t) T * TOPK), NJ(1), NC(1), SL(NEXP);
            Dev<fnx::Job> J(K::route_jobs_cap(T));
            Dev<unsigned> GM(T), CT(1), TG(1), ER(1);
            const int words = T * (int) (mb.L.q8_row() / 4);
            Dev<unsigned> XQ(words);
            W.put(rw.W), B.put(rw.bias), X.put(x), SL.put(slot);
            const unsigned zero = 0;
            TG.put(&zero, 1), CT.put(&zero, 1), ER.put(&zero, 1);
            K::Publish pub{mb.base, mb.L, XQ.p, TG.p, CALL, LAYER, ER.p};
            Dev<float> SF((size_t) T * NEXP);
            Dev<uint16_t> W16(rw.W.size());
            std::vector<uint16_t> high(rw.W.size());
            for (size_t i = 0; i < high.size(); ++i) { uint32_t bits; std::memcpy(&bits, &rw.W[i], 4); high[i] = uint16_t(bits >> 16); }
            W16.put(high);
            cu(cudaDeviceSynchronize(), "uploads");   // (a copy from pageable memory may be on its way still when cudaMemcpy comes back, and st waits for no other stream)
            pub.one_fence = form == 2;
            const K::RouteOut ro{L.p, TI.p, TW.p, J.p, NJ.p, GM.p, NC.p, CT.p, form ? SF.p : nullptr};
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            cu(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
            k_next_rows<<<16, 256, 0, st>>>(XQ.p, words, TG.p);
            k_next_tag<<<1, 32, 0, st>>>(TG.p);
            K::route(K::RouteW{W.p, B.p, SCALE, SL.p, form ? W16.p : nullptr, form != 0}, X.p, ro, &pub, T, st);
            cu(cudaStreamEndCapture(st, &graph), "capture"), cu(cudaGraphInstantiate(&exec, graph, 0), "graph");
            std::vector<MbEnt> want, seen;   // the same picks every time: as they lie there once the card is through with the first request, and as its number showed them
            std::atomic<int> taken{0};
            std::atomic<bool> known{false};
            std::vector<double> at(MANY + ONE + 1);
            const auto now = [] { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
            std::thread host([&] {
                for (int i = 1; i <= MANY + ONE; ++i) {
                    const uint32_t seq = (uint32_t) i * 64u + CALL;
                    MbReqHead* r = mb.L.req(mb.base, mb.L.slot_of(seq));
                    const double t0 = now();
                    while (__atomic_load_n(&r->seq, __ATOMIC_ACQUIRE) != seq)
                        if (now() - t0 > 5e6) { wrong += 1000000, taken = MANY + ONE; return; }
                    at[(size_t) i] = now();
                    const unsigned* q = (const unsigned*) mb.L.q8(r);
                    bool ok = r->layer == LAYER && r->nrows == T && r->nent > 0 && r->flags == 0;
                    for (int w = 0; w < words; ++w) ok &= q[w] == (unsigned) i * 2654435761u + (unsigned) w * 40503u;
                    const MbEnt* en = mb.L.ent(r);
                    if (i == 1) {
                        seen.assign(en, en + r->nent);
                        taken.store(1, std::memory_order_release);
                        while (!known.load(std::memory_order_acquire)) std::this_thread::yield();
                    }
                    ok &= (size_t) r->nent == want.size() && !std::memcmp(i == 1 ? seen.data() : en, want.data(), want.size() * sizeof(MbEnt));
                    wrong += !ok;
                    std::memset((void*) mb.L.q8(r), 0, (size_t) words * 4), std::memset((void*) en, 0, want.size() * sizeof(MbEnt));
                    r->layer = 0, r->nrows = 0, r->nent = 0;
                    taken.store(i, std::memory_order_release);
                }
            });
            std::vector<double> waits;
            for (int i = 1; i <= MANY + ONE; ++i) {
                while (i - taken.load(std::memory_order_acquire) > 1) std::this_thread::yield();   // (all of them have one call number, so one slot: the next waits for the host)
                const double t0 = now();
                cu(cudaGraphLaunch(exec, st), "launch");
                if (i == 1) {
                    while (taken.load(std::memory_order_acquire) < 1) std::this_thread::yield();
                    cu(cudaStreamSynchronize(st), "the first request");
                    MbReqHead* r = mb.L.req(mb.base, mb.L.slot_of(64u + CALL));
                    want.assign(mb.L.ent(r), mb.L.ent(r) + r->nent);
                    known.store(true, std::memory_order_release);
                }
                if (i > MANY + 1) {
                    while (taken.load(std::memory_order_acquire) < i) std::this_thread::yield();
                    waits.push_back(at[(size_t) i] - t0);
                }
            }
            host.join();
            cu(cudaStreamSynchronize(st), "requests");
            std::sort(waits.begin(), waits.end());
            us = waits[waits.size() / 2];
            check(!wrong, std::string(form == 2 ? "one fence, " : form ? "short form, " : "") + "T=" + std::to_string(T) + ": requests: " + std::to_string(wrong) + " of " + std::to_string(MANY + ONE) + " were not whole when their number showed");
            cudaGraphExecDestroy(exec), cudaGraphDestroy(graph);
        }
        std::printf("  T=%-2d %-38s %d requests taken as their number showed; %.1f us from a launch to its number\n", T, form == 2 ? "short form, one fence" : form ? "short form (as served)" : "without the window's settings", MANY + ONE, us);
    }
    cudaStreamDestroy(st);
}

// First requests: of a graph, in a mailbox that no card has written to before. Two in each: read as its number shows, and again when the card is through. That tells apart two things that look the same afterwards:
// a request that came in parts ("late": the two readings differ), and one that was whole but worked out before the router's weights had arrived ("early": it differs from the second request, read twice alike).
// waits: the uploads are over before the first launch. busy: two streams that copy to and from the same card all the time
void test_first_requests(Rng& g, const RouterW& rw, double seconds) {
    using namespace fnx::cpu;
    constexpr int CALL = 7, LAYER = 3;
    cudaStream_t st, down, up;
    for (cudaStream_t* s : {&st, &down, &up}) cu(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking), "stream");
    std::vector<int> slot(NEXP);
    for (int e = 0; e < NEXP; ++e) slot[e] = e >= NEXP - 2 || g.uni(0, 1) < 0.4f ? -1 : e;
    std::vector<float> bias = rw.bias;
    bias[NEXP - 1] = bias[NEXP - 2] = 6;   // the experts whose weights are uploaded last: in every request, with a share that hangs on them
    std::vector<uint16_t> high(rw.W.size());
    for (size_t i = 0; i < high.size(); ++i) { uint32_t bits; std::memcpy(&bits, &rw.W[i], 4); high[i] = uint16_t(bits >> 16); }
    Dev<float> W(rw.W.size()), B(NEXP);
    Dev<int> SL(NEXP);
    W.put(rw.W), B.put(bias), SL.put(slot);
    constexpr size_t LOAD = 32u << 20;
    void *from = nullptr, *to = nullptr;
    cu(cudaHostAlloc(&from, LOAD, 0), "pinned"), cu(cudaHostAlloc(&to, LOAD, 0), "pinned");
    std::memset(from, 1, LOAD), std::memset(to, 1, LOAD);
    Dev<char> there(LOAD), here(LOAD);
    int dev = 0;
    cu(cudaGetDevice(&dev), "device");
    for (const bool busy : {false, true}) for (const bool waits : {false, true}) for (const int form : {1, 2}) for (const int T : {1, 6}) {
        std::atomic<bool> stop{false};
        std::thread load([&] {
            if (!busy) return;
            cu(cudaSetDevice(dev), "device");
            while (!stop) {
                for (int k = 0; k < 2; ++k)
                    cu(cudaMemcpyAsync(there.p, from, LOAD, cudaMemcpyHostToDevice, down), "load"), cu(cudaMemcpyAsync(to, here.p, LOAD, cudaMemcpyDeviceToHost, up), "load");
                cu(cudaStreamSynchronize(down), "load"), cu(cudaStreamSynchronize(up), "load");
            }
        });
        long rounds = 0, late = 0, early = 0, rows = 0, lost = 0;
        const auto t0 = std::chrono::steady_clock::now();
        const auto since = [](auto t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); };
        while (since(t0) < seconds && !lost) {
            Mailbox mb(16, T);
            const int words = T * (int) (mb.L.q8_row() / 4);
            std::vector<float> x((size_t) T * N);
            for (float& v : x) v = g.normal();
            Dev<float> X(x.size()), L((size_t) T * NEXP), TW((size_t) T * TOPK), SF((size_t) T * NEXP);
            Dev<int> TI((size_t) T * TOPK), NJ(1), NC(1);
            Dev<fnx::Job> J(K::route_jobs_cap(T));
            Dev<unsigned> GM(T), CT(1), TG(1), ER(1), XQ(words);
            Dev<uint16_t> W16(high.size());
            X.put(x);
            cu(cudaDeviceSynchronize(), "uploads");
            K::Publish pub{mb.base, mb.L, XQ.p, TG.p, CALL, LAYER, ER.p};
            pub.one_fence = form == 2;
            const K::RouteOut ro{L.p, TI.p, TW.p, J.p, NJ.p, GM.p, NC.p, CT.p, SF.p};
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            cu(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
            k_next_rows<<<16, 256, 0, st>>>(XQ.p, words, TG.p);
            k_next_tag<<<1, 32, 0, st>>>(TG.p);
            K::route(K::RouteW{W.p, B.p, SCALE, SL.p, W16.p, true}, X.p, ro, &pub, T, st);
            cu(cudaStreamEndCapture(st, &graph), "capture"), cu(cudaGraphInstantiate(&exec, graph, 0), "graph");
            W16.put(high);   // (behind the graph, so that nothing but the launch is between them)
            if (waits) cu(cudaDeviceSynchronize(), "uploads");
            struct Seen { MbReqHead head; std::vector<MbEnt> ents; std::vector<unsigned> q; } r[2][2];
            for (int i = 0; i < 2 && !lost; ++i) {
                const uint32_t seq = (uint32_t) (i + 1) * 64u + CALL;
                MbReqHead* m = mb.L.req(mb.base, mb.L.slot_of(seq));
                const auto read = [&](Seen& s) {
                    s.head = *m;
                    const MbEnt* en = mb.L.ent(m);
                    s.ents.assign(en, en + std::min<int>(m->nent, T * TOPK));
                    const unsigned* q = (const unsigned*) mb.L.q8(m);
                    s.q.assign(q, q + words);
                };
                cu(cudaGraphLaunch(exec, st), "launch");
                const auto t1 = std::chrono::steady_clock::now();
                while (__atomic_load_n(&m->seq, __ATOMIC_ACQUIRE) != seq)
                    if (since(t1) > 5) { ++lost; break; }
                read(r[i][0]);
                cu(cudaStreamSynchronize(st), "a request");
                read(r[i][1]);
                std::memset((void*) mb.L.q8(m), 0, (size_t) words * 4), std::memset((void*) mb.L.ent(m), 0, (size_t) T * TOPK * sizeof(MbEnt));
                m->layer = 0, m->nrows = 0, m->nent = 0;
            }
            const auto same = [](const std::vector<MbEnt>& a, const std::vector<MbEnt>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(MbEnt)); };
            for (int i = 0; i < 2 && !lost; ++i) {
                bool q = true;
                for (int w = 0; w < words; ++w) q &= r[i][0].q[(size_t) w] == (unsigned) (i + 1) * 2654435761u + (unsigned) w * 40503u;
                rows += !q;
                late += !same(r[i][0].ents, r[i][1].ents) || r[i][0].head.layer != LAYER || r[i][0].head.nrows != T || r[i][0].head.nent != r[i][1].head.nent;
            }
            early += !same(r[0][1].ents, r[1][1].ents);
            ++rounds;
            cudaGraphExecDestroy(exec), cudaGraphDestroy(graph);
        }
        stop = true;
        load.join();
        const std::string what = std::string(form == 2 ? "one fence" : "as served") + ", T=" + std::to_string(T) + (busy ? ", copies beside it" : "") + (waits ? "" : ", launched without waiting for the uploads");
        check(!late && !rows && !lost, "first requests, " + what + ": " + std::to_string(late) + " came in parts, " + std::to_string(rows) + " without all their rows, " + std::to_string(lost) + " never");
        if (waits) check(!early, "first requests, " + what + ": " + std::to_string(early) + " differ from the second");
        std::printf("  first requests: %-76s %6ld of new mailboxes; in parts %ld, other than the second %ld\n", what.c_str(), rounds, late + rows, early);
        std::fflush(stdout);
    }
    cudaFreeHost(from), cudaFreeHost(to);
    for (cudaStream_t s : {st, down, up}) cudaStreamDestroy(s);
}

void test_route(Rng& g) {
    std::printf("router (route) and the CPU pool's request\n");
    const RouterW rw = router_w(g);
    RouterW half = rw;
    for (float& v : half.W) {
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        bits &= 0xffff0000u;
        std::memcpy(&v, &bits, 4);
    }
    test_hint(g, rw);
    test_flagged(g, half);
    test_store_route(g, half);
    Mailbox mb(64);
    for (int T : ROWS) {
        std::vector<float> x((size_t) T * N);
        for (float& v : x) v = g.normal();
        std::vector<int> slot(NEXP);
        for (int e = 0; e < NEXP; ++e) slot[e] = g.uni(0, 1) < 0.25f ? -1 : e;   // a quarter cold
        const std::string tT = "route T=" + std::to_string(T);
        // every expert in VRAM
        route_check(tT + " all in VRAM", rw, x, T, nullptr, route_run(rw, x, T, nullptr, nullptr, 0, 0, 0));
        if (T <= fnx::cpu::MB_ROWS) {
            // a quarter cold, published: two windows on the same call (the second's tag follows the first's)
            const int call = 7, layer = 9;
            for (unsigned tag : {101u, 102u}) {
                std::vector<Q81> xq;
                const RouteRun o = route_run(rw, x, T, &slot, &mb, tag, call, layer, &xq);
                CpuRoute c;
                route_check(tT + " cold, published (tag " + std::to_string(tag) + ")", rw, x, T, &slot, o, &c);
                request_check(tT + " tag " + std::to_string(tag), mb, tag * 64u + call, layer, T, xq, o, c);
            }
            // a window with no cold pick: nothing published (a fresh slot stays unwritten)
            std::vector<int> hot(NEXP);
            for (int e = 0; e < NEXP; ++e) hot[e] = e;
            Mailbox fresh(64);
            std::vector<Q81> xq;
            const RouteRun o = route_run(rw, x, T, &hot, &fresh, 5u, 3, 3, &xq);
            CpuRoute c;
            route_check(tT + " nothing cold, mailbox given", rw, x, T, &hot, o, &c);
            request_check(tT + " nothing cold", fresh, 5u * 64u + 3u, 3, T, xq, o, c);
        } else {
            // past a request's rows: cold experts left out of the jobs, nothing published
            route_check(tT + " cold, not published", rw, x, T, &slot, route_run(rw, x, T, &slot, nullptr, 0, 0, 0));
        }
        // the same values by their high halves
        const RouteRun f = route_run(half, x, T, &slot, nullptr, 0, 0, 0), h = route_run(half, x, T, &slot, nullptr, 0, 0, 0, nullptr, true);
        const auto alike = [&](const RouteRun& o) {
            bool same = same_bytes(f.logits, o.logits) && same_bytes(f.topw, o.topw) && f.topi == o.topi && f.njobs == o.njobs && f.ncpu == o.ncpu && f.gmask == o.gmask && o.counter == 0;
            for (int j = 0; same && j < f.njobs; ++j) same = same_job(f.jobs[(size_t) j], o.jobs[(size_t) j]);
            return same;
        };
        check(alike(h), tT + ": BF16 weights read as such give the bits they give as F32");
        // the compact form (RouteOut::soft)
        for (const bool narrow : {false, true}) {
            const std::string what = tT + (narrow ? " compact, BF16" : " compact");
            check(alike(route_run(half, x, T, &slot, nullptr, 0, 0, 0, nullptr, narrow, true)), what + ": the bits of the other");
            if (T > fnx::cpu::MB_ROWS) continue;
            const unsigned tag = narrow ? 104u : 103u;
            std::vector<Q81> xq;
            const RouteRun o = route_run(half, x, T, &slot, &mb, tag, 7, 9, &xq, narrow, true);
            CpuRoute c;
            route_check(what + ", published", half, x, T, &slot, o, &c);
            request_check(what + ", its request", mb, tag * 64u + 7u, 9, T, xq, o, c);
        }
    }
}

// ---------------------------------------------------------------- random experts and their card slices
struct Expert {   // the GGUF's layout: gate and up [FF][N / 32] MXFP4 blocks, down [N][FF / 32]
    std::vector<uint8_t> gate, up, down;
    std::vector<float> fg, fu, fd;   // dequantized: [FF][N], [FF][N], [N][FF]
};
constexpr size_t MXB = 17;
void rand_mx_rows(std::vector<uint8_t>& v, size_t rows, int ncols, Rng& g, bool big_rows) {
    const size_t rb = (size_t) ncols / 32 * MXB;
    v.resize(rows * rb);
    for (size_t r = 0; r < rows; ++r)
        for (int b = 0; b < ncols / 32; ++b) {
            uint8_t* p = &v[r * rb + b * MXB];
            // 2^(e - 127) * {0 .. 6}: weights up to ~0.4; every third row four times as large, to push h past the clamp
            p[0] = (uint8_t) (118 + g.below(6) + (big_rows && r % 3 == 0 ? 2 : 0));
            for (int i = 1; i < 17; ++i) p[i] = g.byte();
        }
}
std::vector<float> deq_rows(const std::vector<uint8_t>& v, size_t rows, int ncols, int type) {
    std::vector<float> f(rows * ncols);
    const size_t rb = type == 39 ? (size_t) ncols / 32 * MXB : (size_t) ncols / 32 * 34;
    for (size_t r = 0; r < rows; ++r) R::dequant(type, &v[r * rb], &f[r * ncols], ncols);
    return f;
}
Expert rand_expert(Rng& g) {
    Expert x;
    rand_mx_rows(x.gate, FF, N, g, true);
    rand_mx_rows(x.up, FF, N, g, true);
    rand_mx_rows(x.down, N, FF, g, false);
    x.fg = deq_rows(x.gate, FF, N, 39);
    x.fu = deq_rows(x.up, FF, N, 39);
    x.fd = deq_rows(x.down, N, FF, 39);
    return x;
}
// a card's slice [fb0, fb1) as the loader stacks it: gate rows then up rows of the slice; down's blocks of the slice a row
struct MxSlice {
    std::vector<uint8_t> gu, dn;
};
MxSlice mx_slice(const Expert& x, int fb0, int fb1) {
    const size_t rb = (size_t) N / 32 * MXB, nb = fb1 - fb0;
    MxSlice s;
    s.gu.insert(s.gu.end(), x.gate.begin() + 32 * fb0 * rb, x.gate.begin() + 32 * fb1 * rb);
    s.gu.insert(s.gu.end(), x.up.begin() + 32 * fb0 * rb, x.up.begin() + 32 * fb1 * rb);
    s.dn.resize((size_t) N * nb * MXB);
    for (int o = 0; o < N; ++o)
        std::memcpy(&s.dn[(size_t) o * nb * MXB], &x.down[((size_t) o * FFB + fb0) * MXB], nb * MXB);
    return s;
}

// the shared expert: Q8_0 GGUF blocks, and a card's slice in the split layout
struct Shared {
    std::vector<uint8_t> gate, up, down;   // [FF][N/32], [FF][N/32], [N][FF/32] blocks of 34 bytes
    std::vector<float> fg, fu, fd;
};
void rand_q80_rows(std::vector<uint8_t>& v, size_t rows, int ncols, Rng& g, bool big_rows) {
    v.resize(rows * (ncols / 32) * 34);
    for (size_t r = 0; r < rows; ++r)
        for (int b = 0; b < ncols / 32; ++b) {
            Q80 q;
            q.d = h16(g.uni(1e-4f, 3e-4f) * (big_rows && r % 3 == 0 ? 4.0f : 1.0f));
            for (int i = 0; i < 32; ++i) q.q[i] = (int8_t) (g.below(255) - 127);
            std::memcpy(&v[(r * (ncols / 32) + b) * 34], &q, 34);
        }
}
Shared rand_shared(Rng& g) {
    Shared s;
    rand_q80_rows(s.gate, FF, N, g, true);
    rand_q80_rows(s.up, FF, N, g, true);
    rand_q80_rows(s.down, N, FF, g, false);
    s.fg = deq_rows(s.gate, FF, N, 8);
    s.fu = deq_rows(s.up, FF, N, 8);
    s.fd = deq_rows(s.down, N, FF, 8);
    return s;
}
struct Q8Split {   // fnx::Q8S's host side: int8 [rows][cols], f16 scales [rows][cols / 32]
    std::vector<int8_t> q;
    std::vector<uint16_t> d;
};
void q80_to_split(const uint8_t* rowblocks, int nblk, Q8Split& s) {
    for (int b = 0; b < nblk; ++b) {
        Q80 q;
        std::memcpy(&q, rowblocks + (size_t) b * 34, 34);
        s.q.insert(s.q.end(), q.q, q.q + 32);
        s.d.push_back(q.d);
    }
}
struct ShSlice {
    Q8Split gu, dn;
};
ShSlice sh_slice(const Shared& x, int fb0, int fb1) {
    ShSlice s;
    const size_t rb = (size_t) N / 32 * 34;
    for (int f = 32 * fb0; f < 32 * fb1; ++f) q80_to_split(&x.gate[f * rb], N / 32, s.gu);
    for (int f = 32 * fb0; f < 32 * fb1; ++f) q80_to_split(&x.up[f * rb], N / 32, s.gu);
    for (int o = 0; o < N; ++o) q80_to_split(&x.down[((size_t) o * FFB + fb0) * 34], fb1 - fb0, s.dn);
    return s;
}

// ---------------------------------------------------------------- the CPU math of one pick on a card's slice
// exact: the card's int8 math on its own q8_1 rows (x's, and h's for down), in double. f32: the reference's (R::swiglu,
// R::dot) on x itself
double silu_clamp(double g, double u, double w) {
    g = std::min(g, (double) LIM);
    u = std::min(std::max(u, (double) -LIM), (double) LIM);
    return g / (1.0 + std::exp(-g)) * u * w;
}
// fg / fu / fd: the whole expert's dequantized matrices ([FF][N], [FF][N], [N][FF]); the slice's FF values [f0, f0 + ffs)
std::vector<double> exact_h(const float* fg, const float* fu, int f0, int ffs, const std::vector<float>& xdeq, double w) {
    std::vector<double> h(ffs);
    for (int f = 0; f < ffs; ++f) {
        double g = 0, u = 0;
        const float* a = fg + (size_t) (f0 + f) * N;
        const float* b = fu + (size_t) (f0 + f) * N;
        for (int i = 0; i < N; ++i) g += (double) a[i] * xdeq[i], u += (double) b[i] * xdeq[i];
        h[f] = silu_clamp(g, u, w);
    }
    return h;
}
std::vector<float> deq_q81_row(const Q81* q, int nblk) {
    std::vector<float> v((size_t) nblk * 32);
    for (int b = 0; b < nblk; ++b)
        for (int i = 0; i < 32; ++i) v[(size_t) b * 32 + i] = q81_val(q[b], i);
    return v;
}
// the reference's f32 expert on the slice: x (f32) through gate / up rows [f0, f0 + ffs), swiglu, down's columns
R::Vec ref_slice(const float* fg, const float* fu, const float* fd, int f0, int ffs, const R::Vec& x, float w) {
    R::Vec a(ffs), b(ffs);
    for (int f = 0; f < ffs; ++f) a[f] = R::dot(x.data(), fg + (size_t) (f0 + f) * N, N), b[f] = R::dot(x.data(), fu + (size_t) (f0 + f) * N, N);
    R::swiglu(a.data(), b.data(), ffs, w, LIM);
    R::Vec o(N);
    for (int r = 0; r < N; ++r) {
        float s = 0;
        for (int f = 0; f < ffs; ++f) s += fd[(size_t) r * FF + f0 + f] * a[f];
        o[r] = s;
    }
    return o;
}
double rel_l2(const float* got, const R::Vec& ref) {
    double e = 0, n = 0;
    for (size_t i = 0; i < ref.size(); ++i) e += ((double) got[i] - ref[i]) * ((double) got[i] - ref[i]), n += (double) ref[i] * ref[i];
    return std::sqrt(e / std::max(n, 1e-300));
}
// picks a case holds to the CPU math: all of them when few, else CHECK_PICKS spread over them (the first and last too)
std::vector<int> picks_to_check(int P) {
    std::vector<int> v;
    if (P <= CHECK_PICKS) {
        for (int p = 0; p < P; ++p) v.push_back(p);
        return v;
    }
    for (int i = 0; i < CHECK_PICKS; ++i) v.push_back((int) ((long long) i * (P - 1) / (CHECK_PICKS - 1)));
    return v;
}

// one pick's card output against the CPU: h (exact int8 math on the card's xq), down (exact, on the card's own h), the
// whole (the reference's f32 math on x)
struct PickBars {
    Bar h, dn, e2e;
    explicit PickBars(const std::string& t)
        : h(t + ": h q8_1 (exact int8 math of the card's x)"), dn(t + ": down (exact int8 math of the card's h)"),
          e2e(t + ": against the f32 reference, relative L2 a pick") {}
    void done() {
        h.done();
        dn.done();
        e2e.done();
    }
};
void pick_check(PickBars& pb, const float* fg, const float* fu, const float* fd, int f0, int ffs, const Q81* xq_row, const R::Vec& x, double w,
                const Q81* hq_row, const float* out_row) {
    const std::vector<float> xdeq = deq_q81_row(xq_row, QB);
    const std::vector<double> h = exact_h(fg, fu, f0, ffs, xdeq, w);
    // h: the q8_1 rounding of the card's h (half a step, the step's f16 rounding), the card's g / u being f32 sums
    // of exact block products (~1e-6) through fast-math exp: 1e-5 of h
    for (int b = 0; b < ffs / 32; ++b) {
        double amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(h[32 * b + i]));
        const double d = R::f16(hq_row[b].d);
        for (int i = 0; i < 32; ++i)
            pb.h.see(std::fabs(q81_val(hq_row[b], i) - h[32 * b + i]), 0.505 * d + 6e-4 * amax + 1e-5 * std::fabs(h[32 * b + i]) + 1e-30);
    }
    // down: each block's product exact up to one rounding, f32 sums over at most 72 blocks in a fixed tree: 1e-5 of
    // the products' magnitudes
    const std::vector<float> hd = deq_q81_row(hq_row, ffs / 32);
    for (int r = 0; r < N; ++r) {
        double s = 0, a = 0;
        for (int f = 0; f < ffs; ++f) {
            const double p = (double) fd[(size_t) r * FF + f0 + f] * hd[f];
            s += p;
            a += std::fabs(p);
        }
        pb.dn.see(std::fabs(out_row[r] - s), 1e-5 * a + 1e-30);
    }
    // the whole pick against f32 math: x and h rounded to q8_1 cost ~0.5-1.2% (WP3's CPU pool measured 1.1-1.2% for the
    // same two roundings); bar 3%
    pb.e2e.see(rel_l2(out_row, ref_slice(fg, fu, fd, f0, ffs, x, (float) w)), 0.03);
}

// ---------------------------------------------------------------- the routed experts on a card's slice
struct Card {
    int stage, fb0, fb1;
};
std::vector<Card> plan_cards() {
    const std::string dir = std::string(FNX_DIR) + "/data/ds41-layout/";
    const fnx::Layout us = fnx::read_layout(dir + "unsloth-UD-Q4_K_XL.txt");
    const fnx::Layout me = fnx::read_layout(dir + "maya-engram-Q6_K.txt");
    const fnx::Layout ds = fnx::read_layout(dir + "dspark-BF16.txt");
    const K::Plan p = K::plan(us, &me, &ds, K::stages_for(fnx::NCARD, K::L0_DEFAULT),
                              fnx::NCARD == 8 ? K::example_eight_cards() : std::vector<K::Card>{});
    std::vector<Card> c;
    for (const K::CardPlan& k : p.cards) c.push_back({k.stage, k.fb0, k.fb1});
    return c;
}

// experts e of the window at the slice's MXFP4 rows: the stride form (NSTR slabs, expert e at slab e) or a table of
// NEXP pointers (expert e at slab e % NS)
constexpr int NSTR = 8;
struct CardExperts {
    Dev<uint8_t> gu, dn;
    Dev<const char*> ep_gu, ep_dn;
    size_t gu_stride = 0, dn_stride = 0;
    CardExperts(const std::vector<Expert>& xs, int fb0, int fb1) {
        std::vector<MxSlice> sl;
        for (const Expert& x : xs) sl.push_back(mx_slice(x, fb0, fb1));
        gu_stride = sl[0].gu.size();
        dn_stride = sl[0].dn.size();
        gu.alloc(gu_stride * NSTR);
        dn.alloc(dn_stride * NSTR);
        for (int s = 0; s < NSTR; ++s) {
            cu(cudaMemcpy(gu.p + s * gu_stride, sl[s % NS].gu.data(), gu_stride, cudaMemcpyHostToDevice), "slab");
            cu(cudaMemcpy(dn.p + s * dn_stride, sl[s % NS].dn.data(), dn_stride, cudaMemcpyHostToDevice), "slab");
        }
        std::vector<const char*> pg(NEXP), pd(NEXP);
        for (int e = 0; e < NEXP; ++e) pg[e] = (const char*) gu.p + (e % NS) * gu_stride, pd[e] = (const char*) dn.p + (e % NS) * dn_stride;
        ep_gu.alloc(NEXP);
        ep_dn.alloc(NEXP);
        ep_gu.put(pg);
        ep_dn.put(pd);
    }
};

void test_experts(Rng& g, const std::vector<Expert>& xs, const std::vector<int>& shapes_fb, const std::vector<Card>& cards) {
    std::printf("routed experts (experts_gu, experts_down) on the plan's FF slices\n");
    for (int ci : shapes_fb) {
        const Card& cd = cards[ci];
        const int ffs = 32 * (cd.fb1 - cd.fb0), nb = ffs / 32;
        CardExperts ce(xs, cd.fb0, cd.fb1);
        for (int T : ROWS)
            for (bool table : {false, true}) {
                // picks: the stride form from 8 experts (an expert picked by most rows: several jobs at 64 rows), the
                // table form from all 384 with a hot ten
                std::vector<int> topi((size_t) T * TOPK);
                std::vector<float> topw((size_t) T * TOPK);
                for (int t = 0; t < T; ++t)
                    for (int k = 0; k < TOPK; ++k) {
                        int e;
                        bool dup;
                        do {
                            e = table ? (g.below(2) ? g.below(10) * 37 % NEXP : g.below(NEXP)) : g.below(NSTR);
                            dup = false;
                            for (int j = 0; j < k; ++j) dup |= topi[(size_t) t * TOPK + j] == e;
                        } while (dup);
                        topi[(size_t) t * TOPK + k] = e;
                        topw[(size_t) t * TOPK + k] = g.uni(0.05f, 0.6f);
                    }
                const CpuRoute cr = cpu_jobs(topi, T, nullptr);
                std::vector<float> x((size_t) T * N);
                for (float& v : x) v = g.normal();
                Dev<float> X(x.size()), TW(topw.size()), P((size_t) T * TOPK * N);
                Dev<Q81> XQ((size_t) T * QB), HQ((size_t) T * TOPK * nb);
                Dev<float> GU((size_t) T * TOPK * 2 * ffs);
                Dev<fnx::Job> J(K::route_jobs_cap(T));
                Dev<int> NJ(1);
                X.put(x);
                TW.put(topw);
                J.put(cr.jobs);
                const int nj = (int) cr.jobs.size();
                NJ.put(&nj, 1);
                K::quantize_rows(X.p, N, N, XQ.p, nullptr, nullptr, T, 0);
                const K::MxExperts mg = table ? K::MxExperts{nullptr, 0, ce.ep_gu.p} : K::MxExperts{ce.gu.p, ce.gu_stride, nullptr};
                const K::MxExperts md = table ? K::MxExperts{nullptr, 0, ce.ep_dn.p} : K::MxExperts{ce.dn.p, ce.dn_stride, nullptr};
                K::experts_gu(mg, ffs, J.p, NJ.p, K::route_jobs_cap(T), XQ.p, TW.p, LIM, GU.p, HQ.p, T, 0);
                K::experts_down(md, ffs, J.p, NJ.p, K::route_jobs_cap(T), HQ.p, P.p, N, T, 0);
                cu(cudaDeviceSynchronize(), "experts");
                const auto xq = XQ.get();
                const auto hq = HQ.get();
                const auto part = P.get();
                if (T > 2) {
                    const auto gu = GU.get();
                    for (int tile : {2, 4}) {
                        cu(cudaMemset(GU.p, 0xff, GU.n * sizeof(float)), "poison GU");
                        cu(cudaMemset(HQ.p, 0xff, HQ.n * sizeof(Q81)), "poison HQ");
                        cu(cudaMemset(P.p, 0xff, P.n * sizeof(float)), "poison down");
                        K::experts_gu(mg, ffs, J.p, NJ.p, K::route_jobs_cap(T), XQ.p, TW.p, LIM, GU.p, HQ.p, T, 0, tile);
                        K::experts_down(md, ffs, J.p, NJ.p, K::route_jobs_cap(T), HQ.p, P.p, N, T, 0, tile);
                        cu(cudaDeviceSynchronize(), "tiled experts");
                        check(same_bytes(gu, GU.get()) && same_bytes(hq, HQ.get()) && same_bytes(part, P.get()),
                              "routed expert tile=" + std::to_string(tile) + " T=" + std::to_string(T));
                    }
                }
                PickBars pb("experts ffs=" + std::to_string(ffs) + " T=" + std::to_string(T) + (table ? " table" : " stride") + " (" +
                            std::to_string(nj) + " jobs)");
                for (int p : picks_to_check(T * TOPK)) {
                    const int t = p / TOPK, e = topi[p] % NS;
                    pick_check(pb, xs[e].fg.data(), xs[e].fu.data(), xs[e].fd.data(), 32 * cd.fb0, ffs, &xq[(size_t) t * QB], row_of(x, t, N), topw[p],
                               &hq[(size_t) p * nb], &part[(size_t) p * N]);
                }
                pb.done();
            }
    }
}

// ---------------------------------------------------------------- the shared expert
struct CardShared {
    Dev<int8_t> gq, dq;
    Dev<uint16_t> gd, dd;
    fnx::Q8S gu, dn;
    CardShared(const Shared& s, int fb0, int fb1) {
        const ShSlice sl = sh_slice(s, fb0, fb1);
        gq.alloc(sl.gu.q.size());
        gq.put(sl.gu.q);
        gd.alloc(sl.gu.d.size());
        gd.put(sl.gu.d);
        dq.alloc(sl.dn.q.size());
        dq.put(sl.dn.q);
        dd.alloc(sl.dn.d.size());
        dd.put(sl.dn.d);
        gu.q = gq.p, gu.d = gd.p;
        dn.q = dq.p, dn.d = dd.p;
    }
};

struct LoadedSharedGu {
    Dev<uint8_t> arena;
    fnx::Q8S gu;
    LoadedSharedGu(const Shared& sh, int fb0, int fb1) {
        const int rows = 32 * (fb1 - fb0);
        const size_t bytes = size_t(rows) * QB * sizeof(Q80);
        arena.alloc(2 * bytes);
        size_t used = 0;
        auto tensor = [](const char* name, const std::vector<uint8_t>& data) {
            fnx::Tensor t;
            t.name = name;
            t.type = fnx::T_Q8_0;
            t.ne[0] = N;
            t.ne[1] = FF;
            t.n_dims = 2;
            t.data = data.data();
            t.nbytes = data.size();
            return t;
        };
        const auto gate = tensor("blk.0.ffn_gate_shexp.weight", sh.gate);
        const auto up = tensor("blk.0.ffn_up_shexp.weight", sh.up);
        const K::Slice gs{gate.name, 0, -1, 32 * fb0, rows, 0, N, bytes, true};
        const K::Slice us{up.name, 0, -1, 32 * fb0, rows, 0, N, bytes};
        const auto views = K::load_shared_q8(gate, gs, up, us, [&](size_t n) {
            if (n > arena.n - used) throw std::runtime_error("shared stack exceeded the old weight budget");
            used += n;
            return arena.p + used - n;
        }, [](void* dst, const void* src, size_t n) {
            cu(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice), "upload shared stack");
        });
        gu = {static_cast<int8_t*>(views[0].q), static_cast<uint16_t*>(views[0].d)};
    }
};

void test_shared(Rng& g, const Shared& sh, const std::vector<int>& shapes_fb, const std::vector<Card>& cards) {
    std::printf("shared expert (shared_expert) on the plan's FF slices\n");
    for (int ci : shapes_fb) {
        const Card& cd = cards[ci];
        const int ffs = 32 * (cd.fb1 - cd.fb0), nb = ffs / 32;
        CardShared cs(sh, cd.fb0, cd.fb1);
        LoadedSharedGu loaded(sh, cd.fb0, cd.fb1);
        const size_t codes = size_t(ffs) * N, scales = codes / 32;
        Dev<int8_t> old_q(2 * codes);
        Dev<uint16_t> old_d(2 * scales);
        for (int T : ROWS) {
            std::vector<float> x((size_t) T * N);
            for (float& v : x) v = g.normal();
            const int os = N + 64;
            Dev<float> X(x.size()), O((size_t) T * os);
            Dev<Q81> XQ((size_t) T * QB), HQ((size_t) T * nb);
            Dev<float> GU((size_t) T * 2 * ffs);
            X.put(x);
            K::quantize_rows(X.p, N, N, XQ.p, nullptr, nullptr, T, 0);
            // Reproduce the old window's four copies from the independently split gate and up slices.
            for (size_t m = 0; m < 2; ++m) {
                cu(cudaMemcpyAsync(old_q.p + m * codes, cs.gu.q + m * codes, codes, cudaMemcpyDeviceToDevice, 0), "old shared codes");
                cu(cudaMemcpyAsync(old_d.p + m * scales, cs.gu.d + m * scales, scales * sizeof(uint16_t), cudaMemcpyDeviceToDevice, 0),
                   "old shared scales");
            }
            K::shared_expert({old_q.p, old_d.p}, cs.dn, ffs, XQ.p, LIM, GU.p, HQ.p, O.p, os, T, 0);
            cu(cudaDeviceSynchronize(), "old shared expert");
            const auto old_gu = GU.get();
            const auto old_hq = HQ.get();
            const auto old_out = O.get();
            cu(cudaMemset(GU.p, 0xa5, GU.n * sizeof(float)), "reset shared intermediates");
            cu(cudaMemset(HQ.p, 0xa5, HQ.n * sizeof(Q81)), "reset shared activations");
            cu(cudaMemset(O.p, 0, O.n * sizeof(float)), "reset shared outputs");
            K::shared_expert(loaded.gu, cs.dn, ffs, XQ.p, LIM, GU.p, HQ.p, O.p, os, T, 0);
            cu(cudaDeviceSynchronize(), "loaded shared expert");
            const auto xq = XQ.get();
            const auto hq = HQ.get();
            const auto out = O.get();
            check(same_bytes(old_gu, GU.get()) && same_bytes(old_hq, hq) && same_bytes(old_out, out),
                  "loaded shared expert matches the old restack bitwise, ffs=" + std::to_string(ffs) + " T=" + std::to_string(T));
            PickBars pb("shared ffs=" + std::to_string(ffs) + " T=" + std::to_string(T));
            for (int t : picks_to_check(T))
                pick_check(pb, sh.fg.data(), sh.fu.data(), sh.fd.data(), 32 * cd.fb0, ffs, &xq[(size_t) t * QB], row_of(x, t, N), 1.0,
                           &hq[(size_t) t * nb], &out[(size_t) t * os]);
            pb.done();
        }
    }
}

// ---------------------------------------------------------------- one FFN sublayer across a stage's cards
// The router (a quarter of the experts cold; published at windows of up to 16 rows), each card's VRAM experts on its
// slice, its shared slice and moe_combine; the stage's cards' sums against the reference's whole MoE of the VRAM
// picks (the cold ones are the CPU pool's)
void test_moe(Rng& g, const std::vector<Expert>& xs, const Shared& sh, const std::vector<Card>& cards) {
    std::printf("one FFN sublayer (route, experts, shared, moe_combine) summed over each stage's cards\n");
    const RouterW rw = router_w(g);
    Mailbox mb(64);
    std::vector<std::unique_ptr<CardExperts>> ce;
    std::vector<std::unique_ptr<CardShared>> cs;
    for (const Card& c : cards) {
        ce.emplace_back(new CardExperts(xs, c.fb0, c.fb1));
        cs.emplace_back(new CardShared(sh, c.fb0, c.fb1));
    }
    int nstage = 0;
    for (const Card& c : cards) nstage = std::max(nstage, c.stage + 1);
    for (int T : ROWS) {
        std::vector<float> x((size_t) T * N);
        for (float& v : x) v = g.normal();
        std::vector<int> slot(NEXP);
        for (int e = 0; e < NEXP; ++e) slot[e] = g.uni(0, 1) < 0.25f ? -1 : e;
        const bool publish = T <= fnx::cpu::MB_ROWS;
        // the router's outputs stay on the card for the experts
        Dev<float> W(rw.W.size()), B(NEXP), X(x.size()), L((size_t) T * NEXP), TW((size_t) T * TOPK);
        Dev<int> TI((size_t) T * TOPK), NJ(1), NC(1), SL(NEXP);
        Dev<fnx::Job> J(K::route_jobs_cap(T));
        Dev<unsigned> GM(T), CT(1), TG(1);
        Dev<Q81> XQ((size_t) T * QB);
        W.put(rw.W);
        B.put(rw.bias);
        X.put(x);
        SL.put(slot);
        const unsigned tag = 777;
        TG.put(&tag, 1);
        K::quantize_rows(X.p, N, N, XQ.p, nullptr, nullptr, T, 0);
        K::Publish pub;
        pub.base = mb.base, pub.L = mb.L, pub.xq = XQ.p, pub.tag = TG.p, pub.call = 11, pub.layer = 11;
        K::route(K::RouteW{W.p, B.p, SCALE, SL.p}, X.p, K::RouteOut{L.p, TI.p, TW.p, J.p, NJ.p, GM.p, NC.p, CT.p}, publish ? &pub : nullptr, T, 0);
        cu(cudaDeviceSynchronize(), "route");
        const auto topi = TI.get();
        const auto topw = TW.get();
        const auto gmask = GM.get();
        std::vector<std::vector<float>> stage_sum(nstage, std::vector<float>((size_t) T * N, 0.0f));
        for (size_t c = 0; c < cards.size(); ++c) {
            const int ffs = 32 * (cards[c].fb1 - cards[c].fb0), nb = ffs / 32;
            Dev<Q81> HQ((size_t) T * TOPK * nb), SHQ((size_t) T * nb);
            Dev<float> GU((size_t) T * TOPK * 2 * ffs);
            Dev<float> P((size_t) T * TOPK * N), S((size_t) T * N), O((size_t) T * N);
            // the shared expert, then the routed, then the sum (in the engine the shared runs on the second stream)
            K::shared_expert(cs[c]->gu, cs[c]->dn, ffs, XQ.p, LIM, GU.p, SHQ.p, S.p, N, T, 0);
            K::experts_gu(K::MxExperts{nullptr, 0, ce[c]->ep_gu.p}, ffs, J.p, NJ.p, K::route_jobs_cap(T), XQ.p, TW.p, LIM, GU.p, HQ.p, T, 0);
            K::experts_down(K::MxExperts{nullptr, 0, ce[c]->ep_dn.p}, ffs, J.p, NJ.p, K::route_jobs_cap(T), HQ.p, P.p, N, T, 0);
            K::moe_combine(P.p, N, GM.p, S.p, N, O.p, N, T, 0);
            cu(cudaDeviceSynchronize(), "card's FFN");
            const auto o = O.get();
            for (size_t i = 0; i < o.size(); ++i) stage_sum[cards[c].stage][i] += o[i];
        }
        std::vector<Bar> bars;
        for (int s = 0; s < nstage; ++s)
            bars.emplace_back("FFN T=" + std::to_string(T) + " stage " + std::to_string(s) + (publish ? " (published)" : "") +
                              ": cards' sum against the reference, relative L2 a row");
        for (int t : picks_to_check(T)) {
            const R::Vec xt = row_of(x, t, N);
            std::vector<R::Vec> routed;
            for (int k = 0; k < TOPK; ++k)
                if (gmask[t] >> k & 1u) {
                    const Expert& e = xs[topi[(size_t) t * TOPK + k] % NS];
                    routed.push_back(R::expert(xt, e.fg.data(), e.fu.data(), e.fd.data(), FF, topw[(size_t) t * TOPK + k]));
                }
            const R::Vec ref = R::moe_sum(R::expert(xt, sh.fg.data(), sh.fu.data(), sh.fd.data(), FF, 1.0f), routed);
            // the shared expert and up to six routed, each within the q8_1 bar of the experts' checks: 3%
            for (int s = 0; s < nstage; ++s) bars[s].see(rel_l2(&stage_sum[s][(size_t) t * N], ref), 0.03);
        }
        for (Bar& b : bars) b.done();
        // the cold picks are exactly the ones gmask leaves out
        bool cold_ok = true;
        for (int p = 0; p < T * TOPK; ++p) cold_ok &= ((gmask[p / TOPK] >> (p % TOPK)) & 1u) == (unsigned) (slot[topi[p]] >= 0);
        check(cold_ok, "FFN T=" + std::to_string(T) + ": gmask leaves out exactly the cold picks");
    }
}

// ---------------------------------------------------------------- inside a CUDA graph
// A boundary, the router with its request, the experts, the shared expert and the sum captured once and replayed with
// two tags: the same bits as run directly, and each replay's request numbered by its own tag. Then 300 boundaries by
// replays: the grid barrier's counter across generations, no timeout
void test_graph(Rng& g, const std::vector<Expert>& xs, const Shared& sh, const std::vector<Card>& cards, float* scratch) {
    std::printf("in a CUDA graph\n");
    const int T = 5, ffs = 32 * (cards[0].fb1 - cards[0].fb0), nb = ffs / 32;
    const HcIn in = hc_inputs(T, g);
    const RouterW rw = router_w(g);
    CardExperts ce(xs, cards[0].fb0, cards[0].fb1);
    CardShared cs(sh, cards[0].fb0, cards[0].fb1);
    LoadedSharedGu loaded(sh, cards[0].fb0, cards[0].fb1);
    Mailbox mb(64);
    std::vector<int> slot(NEXP);
    for (int e = 0; e < NEXP; ++e) slot[e] = g.uni(0, 1) < 0.3f ? -1 : e;
    Dev<float> R((size_t) T * D), M((size_t) T * MIX), Y((size_t) T * N), F(in.fn.size()), S(3), Bs(MIX), Nm(N), X((size_t) T * N);
    Dev<Q81> XQ((size_t) T * QB), HQ((size_t) T * TOPK * nb), SHQ((size_t) T * nb);
    Dev<float> GU((size_t) T * TOPK * 2 * ffs);
    Dev<unsigned> E(1), GM(T), CT(1), TG(1);
    Dev<float> W(rw.W.size()), B(NEXP), L((size_t) T * NEXP), TW((size_t) T * TOPK), P((size_t) T * TOPK * N), SO((size_t) T * N), O((size_t) T * N);
    Dev<int> TI((size_t) T * TOPK), NJ(1), NC(1), SL(NEXP);
    Dev<fnx::Job> J(K::route_jobs_cap(T));
    F.put(in.fn);
    S.put(in.scale);
    Bs.put(in.base);
    Nm.put(in.norm);
    W.put(rw.W);
    B.put(rw.bias);
    SL.put(slot);
    cudaStream_t st;
    cu(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    auto reset = [&](unsigned tag) {
        R.put(in.R);
        M.put(in.mix);
        Y.put(in.y);
        TG.put(&tag, 1);
    };
    auto enqueue = [&](cudaStream_t s) {
        K::hc_boundary(R.p, M.p, K::HcWrite{Y.p, N}, K::HcMix{F.p, S.p, Bs.p}, K::HcRead{Nm.p, X.p, XQ.p, nullptr, nullptr}, nullptr, scratch, E.p, T,
                       EPS, HC_EPS, s);
        K::Publish pub;
        pub.base = mb.base, pub.L = mb.L, pub.xq = XQ.p, pub.tag = TG.p, pub.call = 2, pub.layer = 2;
        K::route(K::RouteW{W.p, B.p, SCALE, SL.p}, X.p, K::RouteOut{L.p, TI.p, TW.p, J.p, NJ.p, GM.p, NC.p, CT.p}, &pub, T, s);
        K::shared_expert(loaded.gu, cs.dn, ffs, XQ.p, LIM, GU.p, SHQ.p, SO.p, N, T, s);
        K::experts_gu(K::MxExperts{nullptr, 0, ce.ep_gu.p}, ffs, J.p, NJ.p, K::route_jobs_cap(T), XQ.p, TW.p, LIM, GU.p, HQ.p, T, s);
        K::experts_down(K::MxExperts{nullptr, 0, ce.ep_dn.p}, ffs, J.p, NJ.p, K::route_jobs_cap(T), HQ.p, P.p, N, T, s);
        K::moe_combine(P.p, N, GM.p, SO.p, N, O.p, N, T, s);
    };
    auto outputs = [&]() {
        std::vector<float> v = O.get();
        const auto r = R.get();
        const auto m = M.get();
        v.insert(v.end(), r.begin(), r.end());
        v.insert(v.end(), m.begin(), m.end());
        return v;
    };
    reset(40);
    enqueue(st);
    cu(cudaStreamSynchronize(st), "direct run");
    const std::vector<float> direct = outputs();
    const int ncold = NC.get()[0];
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cu(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
    enqueue(st);
    cu(cudaStreamEndCapture(st, &graph), "end capture");
    cu(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    bool same = true, seqs = true;
    for (unsigned tag : {41u, 42u}) {
        reset(tag);
        cu(cudaGraphLaunch(exec, st), "replay");
        cu(cudaStreamSynchronize(st), "replay");
        same &= same_bytes(outputs(), direct);
        const fnx::cpu::MbReqHead* r = mb.L.req(mb.base, mb.L.slot_of(tag * 64u + 2u));
        seqs &= ncold == 0 || r->seq == tag * 64u + 2u;
    }
    check(same, "graph: two replays give the direct run's bits (R, mix, the FFN's sum)");
    check(seqs, "graph: each replay's request numbered by its own tag (" + std::to_string(ncold) + " cold experts)");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    // 100 boundaries a graph, three replays
    cu(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
    for (int i = 0; i < 100; ++i)
        K::hc_boundary(R.p, M.p, K::HcWrite{Y.p, N}, K::HcMix{F.p, S.p, Bs.p}, K::HcRead{Nm.p, X.p, XQ.p, nullptr, nullptr}, nullptr, scratch, E.p, T,
                       EPS, HC_EPS, st);
    cu(cudaStreamEndCapture(st, &graph), "end capture");
    cu(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 3; ++i) cu(cudaGraphLaunch(exec, st), "replay");
    cu(cudaStreamSynchronize(st), "replays");
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 300;
    check(E.get()[0] == 0, "graph: 300 boundaries (the barrier's counter through its generations), no timeout");
    std::printf("  (a boundary of %d rows: %.1f us in a graph)\n", T, us);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(st);
}

// ---------------------------------------------------------------- speed (printed, not checked)
// the mean time of the launches `body` enqueues, over `reps` replays of their graph
template <class F> double graph_us(cudaStream_t st, int reps, F body) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cu(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
    body(st);
    cu(cudaStreamEndCapture(st, &graph), "end capture");
    cu(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    cu(cudaGraphLaunch(exec, st), "warm replay");
    cudaEvent_t a, b;
    cu(cudaEventCreate(&a), "event");
    cu(cudaEventCreate(&b), "event");
    cu(cudaEventRecord(a, st), "record");
    for (int i = 0; i < reps; ++i) cu(cudaGraphLaunch(exec, st), "replay");
    cu(cudaEventRecord(b, st), "record");
    cu(cudaEventSynchronize(b), "sync");
    float ms = 0;
    cu(cudaEventElapsedTime(&ms, a, b), "elapsed");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    return 1000.0 * ms / reps;
}

// The launchers one at a time in graphs, at 1 and 16 rows, on the build's widest FF slice: what WP9 starts from. The
// experts' weights: NS distinct experts behind the 384 ids, each larger than L2, so a job's read comes from DRAM
void test_speed(Rng& g, const std::vector<Expert>& xs, const Shared& sh, const std::vector<Card>& cards, float* scratch, float* scratch_apart, float* scratch_one) {
    std::printf("speed (V100, one launch at a time in a graph; printed, not checked)\n");
    int wide = 0;
    for (size_t c = 0; c < cards.size(); ++c)
        if (cards[c].fb1 - cards[c].fb0 > cards[wide].fb1 - cards[wide].fb0) wide = (int) c;
    const int ffs = 32 * (cards[wide].fb1 - cards[wide].fb0), nb = ffs / 32;
    const RouterW rw = router_w(g);
    CardExperts ce(xs, cards[wide].fb0, cards[wide].fb1);
    CardShared cs(sh, cards[wide].fb0, cards[wide].fb1);
    Mailbox mb(64);
    cudaStream_t st;
    cu(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    for (int T : {1, 6, 12, 16}) {
        const HcIn in = hc_inputs(T, g);
        std::vector<float> x((size_t) T * N);
        for (float& v : x) v = g.normal();
        std::vector<int> slot(NEXP);
        for (int e = 0; e < NEXP; ++e) slot[e] = g.uni(0, 1) < 0.25f ? -1 : e;
        Dev<float> R((size_t) T * D), M((size_t) T * MIX), Y((size_t) T * N), F(in.fn.size()), S(3), Bs(MIX), Nm(N), X(x.size());
        Dev<Q81> XQ((size_t) T * QB), HQ((size_t) T * TOPK * nb), SHQ((size_t) T * nb);
        Dev<float> GU((size_t) T * TOPK * 2 * ffs);
        Dev<unsigned> E(1), GM(T), CT(1), TG(1);
        Dev<float> W(rw.W.size()), B(NEXP), L((size_t) T * NEXP), TW((size_t) T * TOPK), P((size_t) T * TOPK * N), SO((size_t) T * N);
        Dev<int> TI((size_t) T * TOPK), NJ(1), NC(1), SL(NEXP);
        Dev<fnx::Job> J(K::route_jobs_cap(T));
        R.put(in.R);
        M.put(in.mix);
        Y.put(in.y);
        F.put(in.fn);
        S.put(in.scale);
        Bs.put(in.base);
        Nm.put(in.norm);
        X.put(x);
        W.put(rw.W);
        B.put(rw.bias);
        SL.put(slot);
        const unsigned tag = 9;
        TG.put(&tag, 1);
        K::quantize_rows(X.p, N, N, XQ.p, nullptr, nullptr, T, st);
        const auto boundary_us = [&](float* with) {
            return graph_us(st, 200, [&](cudaStream_t s) {
                K::hc_boundary(R.p, M.p, K::HcWrite{Y.p, N}, K::HcMix{F.p, S.p, Bs.p}, K::HcRead{Nm.p, X.p, XQ.p, nullptr, nullptr}, nullptr, with,
                               E.p, T, EPS, HC_EPS, s);
            });
        };
        const double hc = boundary_us(scratch), hc_apart = boundary_us(scratch_apart), hc_one = boundary_us(scratch_one);
        // the boundary above rewrote x: the router's input is its read, as in a layer
        K::Publish pub;
        pub.base = mb.base, pub.L = mb.L, pub.xq = XQ.p, pub.tag = TG.p, pub.call = 1, pub.layer = 1;
        const K::RouteOut ro{L.p, TI.p, TW.p, J.p, NJ.p, GM.p, NC.p, CT.p};
        const double rt = graph_us(st, 200, [&](cudaStream_t s) { K::route(K::RouteW{W.p, B.p, SCALE, nullptr}, X.p, ro, nullptr, T, s); });
        const double rtp = graph_us(st, 200, [&](cudaStream_t s) { K::route(K::RouteW{W.p, B.p, SCALE, SL.p}, X.p, ro, &pub, T, s); });
        Dev<uint16_t> W16(rw.W.size());
        Dev<unsigned> lost(1);
        K::narrow_router(W.p, rw.W.size(), W16.p, lost.p, st);   // (random weights lose their low halves: another router, as fast)
        const double rth = graph_us(st, 200, [&](cudaStream_t s) { K::route(K::RouteW{nullptr, B.p, SCALE, nullptr, W16.p}, X.p, ro, nullptr, T, s); });
        const double rthp = graph_us(st, 200, [&](cudaStream_t s) { K::route(K::RouteW{nullptr, B.p, SCALE, SL.p, W16.p}, X.p, ro, &pub, T, s); });
        Dev<float> soft((size_t) T * NEXP);
        K::RouteOut rs = ro;
        rs.soft = soft.p;
        const double rtc = graph_us(st, 200, [&](cudaStream_t s) { K::route(K::RouteW{nullptr, B.p, SCALE, nullptr, W16.p}, X.p, rs, nullptr, T, s); });
        const double rtcp = graph_us(st, 200, [&](cudaStream_t s) { K::route(K::RouteW{nullptr, B.p, SCALE, SL.p, W16.p}, X.p, rs, &pub, T, s); });
        // the experts on the jobs of a window with every expert in VRAM
        K::route(K::RouteW{W.p, B.p, SCALE, nullptr}, X.p, ro, nullptr, T, st);
        cu(cudaStreamSynchronize(st), "route");
        const int nj = NJ.get()[0];
        const double ex = graph_us(st, 50, [&](cudaStream_t s) {
            K::experts_gu(K::MxExperts{nullptr, 0, ce.ep_gu.p}, ffs, J.p, NJ.p, K::route_jobs_cap(T), XQ.p, TW.p, LIM, GU.p, HQ.p, T, s);
            K::experts_down(K::MxExperts{nullptr, 0, ce.ep_dn.p}, ffs, J.p, NJ.p, K::route_jobs_cap(T), HQ.p, P.p, N, T, s);
        });
        const double shx = graph_us(st, 100, [&](cudaStream_t s) { K::shared_expert(cs.gu, cs.dn, ffs, XQ.p, LIM, GU.p, SHQ.p, SO.p, N, T, s); });
        const double ebytes = (double) nj * (2.0 * ffs * (N / 32 * 17) + (double) N * nb * 17);
        const double sbytes = 3.0 * ffs * N * 34.0 / 32;
        std::printf("  T=%-2d boundary %.1f us (in two launches %.1f, one block walking %.1f); route %.1f us (%.1f us with a quarter cold and the request), as BF16 %.1f (%.1f), compact too %.1f (%.1f); FF slice %d: %d experts "
                    "%.1f us (%.0f GB/s of weights), shared %.1f us (%.0f GB/s)\n",
                    T, hc, hc_apart, hc_one, rt, rtp, rth, rthp, rtc, rtcp, ffs, nj, ex, ebytes / ex / 1e3, shx, sbytes / shx / 1e3);
        check(E.get()[0] == 0, "speed T=" + std::to_string(T) + ": no barrier timeout");
    }
    cudaStreamDestroy(st);
}

}  // namespace

// ds41_kern_test          every kernel against the reference, and their times
// ds41_kern_test order    requests to the CPU pool, taken the moment their number shows
// ds41_kern_test first S  the first ones of many mailboxes, S seconds for each of 16 cases
int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "first") {
            Rng g(0xf1257ull + (unsigned) getpid());
            RouterW rw = router_w(g);
            for (float& v : rw.W) { uint32_t bits; std::memcpy(&bits, &v, 4), bits &= 0xffff0000u, std::memcpy(&v, &bits, 4); }
            test_first_requests(g, rw, std::atof(argv[2]));
            std::printf("ds41_kern_test: %d checks, %d failed\n", checks, fails);
            return fails ? 1 : 0;
        }
        if (argc == 2 && std::string(argv[1]) == "order") {
            Rng g(0xd5417ull);
            RouterW rw = router_w(g);
            for (float& v : rw.W) { uint32_t bits; std::memcpy(&bits, &v, 4), bits &= 0xffff0000u, std::memcpy(&v, &bits, 4); }   // (exact as BF16)
            for (const int form : {0, 1, 2}) test_request_order(g, rw, form);
            {   // without the card's error word there is no such request (docs/ds41-one-fence.md)
                Mailbox mb(16, 1);
                Dev<float> f(NEXP * 2);
                Dev<int> i(NEXP);
                Dev<unsigned> u(8);
                Dev<fnx::Job> J(K::route_jobs_cap(1));
                K::Publish pub{mb.base, mb.L, mb.base, u.p, 1, 1};
                pub.one_fence = true;
                bool refused = false;
                try { K::route(K::RouteW{f.p, f.p, SCALE, i.p}, f.p, {f.p, i.p, f.p, J.p, i.p, u.p, i.p, u.p}, &pub, 1, 0); }
                catch (const std::runtime_error& e) { refused = std::string(e.what()).find("error word") != std::string::npos; }
                check(refused, "one fence without the card's error word is refused");
            }
            std::printf("ds41_kern_test: %d checks, %d failed\n", checks, fails);
            return fails ? 1 : 0;
        }
        int dev = 0;
        cudaDeviceProp prop{};
        cu(cudaGetDevice(&dev), "device");
        cu(cudaGetDeviceProperties(&prop, dev), "device properties");
        std::printf("ds41_kern_test: %s (sm_%d%d, %d SMs), FNX_NCARD=%d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount, fnx::NCARD);
        const std::vector<Card> cards = plan_cards();
        // one card of each distinct slice width
        std::vector<int> shapes;
        for (size_t c = 0; c < cards.size(); ++c) {
            bool seen = false;
            for (int s : shapes) seen |= cards[s].fb1 - cards[s].fb0 == cards[c].fb1 - cards[c].fb0;
            if (!seen) shapes.push_back((int) c);
        }
        std::printf("plan: %zu cards, FF blocks", cards.size());
        for (const Card& c : cards) std::printf(" %d-%d (stage %d)", c.fb0, c.fb1 - 1, c.stage);
        std::printf("\n");
        Rng g(0xd5417ull);
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<Expert> xs;
        for (int i = 0; i < NS; ++i) xs.push_back(rand_expert(g));
        const Shared sh = rand_shared(g);
        Dev<float> scratch(K::hc_scratch_floats(K::TMAX)), scratch_walk(K::hc_scratch_floats(K::TMAX)), scratch_apart(K::hc_scratch_floats(K::TMAX));
        K::hc_prepare(scratch.p);
        K::hc_prepare(scratch_walk.p, 37);
        K::hc_prepare(scratch_apart.p, K::HC_APART);
        Dev<float> scratch_one(K::hc_scratch_floats(K::TMAX));
        K::hc_prepare(scratch_one.p, 1);
        test_q8(g);
        test_hc(g, scratch.p, scratch_walk.p, scratch_apart.p);
        test_engram(g);
        test_route(g);
        test_experts(g, xs, shapes, cards);
        test_shared(g, sh, shapes, cards);
        test_moe(g, xs, sh, cards);
        test_graph(g, xs, sh, cards, scratch.p);
        test_speed(g, xs, sh, cards, scratch.p, scratch_apart.p, scratch_one.p);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("ds41_kern_test: %d checks, %d failed (%.0f s)\n", checks, fails, s);
        if (fails) {
            std::printf("ds41_kern_test: FAILED\n");
            return 1;
        }
        std::printf("ds41_kern_test: ok\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("ds41_kern_test: error: %s\n", e.what());
        return 2;
    }
}
