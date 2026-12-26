// experts_iq (src/ds41_iq.hpp) on one card, no model file: UD-Q2_K_XL's seven pairs of kinds.
//   bin/ds41_iq_test check   the tables against ggml's; g and u, h and down of every pair bit for bit against the host's sums (iq_units.hpp's
//                            terms, added in ds41_iq.cuh's order), on slices that begin at each place of a D-block, at 1 to 16 rows of a window, jobs
//                            of many rows, a cold expert (its rows stay as they were); MXFP4's three launchers against experts_split
//   bin/ds41_iq_test time    us a launch of experts_split as it is, of the kernels agent's lean version (tools/ds41_lean_lab.cuh) and of
//                            experts_iq, in turn in one graph, each behind other code and 16 MB of other reads; the slices of six and eight cards, windows of 1 to 8
//                            rows with the jobs that recorded windows of that size have; then their ratios, and a stage's mean by its layers (eight
//                            cards cut at layer 20, six at 27)
//   bin/ds41_iq_test tables  the tables alone, without a card
// check and time without an argument.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <pmmintrin.h>
#include <xmmintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/ds41_iq.hpp"
#include "../src/ds41_iq_tables.hpp"
#include "ds41_lean_lab.cuh"

#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

namespace {
using namespace fnx::ds41;
namespace iq = fnx::iq;
using iq::Kind;
constexpr int KU = N / 32;
constexpr float LIM = 10.f;
struct Pair {
    Kind gu, dn;
    int from, to;   // the file's layers of it
};
constexpr Pair PAIRS[7] = {{Kind::IQ2_XS, Kind::MXFP4, 0, 2},  {Kind::IQ2_XXS, Kind::IQ2_XXS, 2, 5}, {Kind::IQ2_XXS, Kind::IQ3_XXS, 5, 15}, {Kind::IQ2_S, Kind::MXFP4, 15, 20},
                           {Kind::IQ2_S, Kind::IQ3_S, 20, 25}, {Kind::IQ3_XXS, Kind::IQ3_S, 25, 30}, {Kind::IQ3_XXS, Kind::IQ3_XXS, 30, 40}};
std::string name(const Pair& p) { return std::string(iq::name(p.gu)) + " / " + iq::name(p.dn); }

int checks = 0, fails = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++fails <= 40) std::printf("  FAIL %s\n", what.c_str());
}
void cu(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t n_, int fill = 0xff) : n(n_) { cu(cudaMalloc(&p, n * sizeof(T))); cu(cudaMemset(p, fill, n * sizeof(T))); cu(cudaDeviceSynchronize()); }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { put(v); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    void put(const std::vector<T>& v) { cu(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); cu(cudaDeviceSynchronize()); }
    std::vector<T> get() const { std::vector<T> v(n); cu(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
struct Rng {
    unsigned s = 0x9e3779b9u;
    unsigned next() { return s = s * 1664525u + 1013904223u; }
    unsigned bits() { const unsigned a = next(); return a ^ next() >> 15; }
    int below(int n) { return int((unsigned long long) (next() >> 4) * n >> 28); }
    float uni(float a, float b) { return a + (b - a) * float(next() >> 8) / 16777216.f; }
};
const iq::Tabs& tabs() {
    static const iq::Tabs t{iq2xxs_grid, iq2xs_grid, iq2s_grid, iq3xxs_grid, iq3s_grid, ksigns_iq2xs};
    return t;
}
struct Picks {
    std::vector<fnx::Job> jobs;
    std::vector<float> w;
    int distinct = 0;
};
// T rows of 6 distinct experts of n, a few of them hot; a job an expert and 16 of its rows, as the router makes them (ds41_mxs_test's)
Picks picks(int T, int n, int hot, Rng& g) {
    Picks p;
    std::map<int, std::vector<std::pair<int, int>>> by;
    std::vector<int> order;
    for (int t = 0; t < T; ++t) {
        std::vector<int> row;
        while ((int) row.size() < TOPK) {
            const int e = hot && g.below(3) == 0 ? g.below(hot) : g.below(n);
            if (std::find(row.begin(), row.end(), e) != row.end()) continue;
            if (!by.count(e)) order.push_back(e);
            by[e].push_back({t, t * TOPK + (int) row.size()});
            row.push_back(e);
        }
    }
    for (int i = 0; i < T * TOPK; ++i) p.w.push_back(g.uni(.05f, .6f));
    p.distinct = (int) order.size();
    for (int e : order)
        for (size_t at = 0; at < by[e].size(); at += JOB_ROWS) {
            fnx::Job j{};
            j.w = e;
            j.n = (int) std::min<size_t>(JOB_ROWS, by[e].size() - at);
            for (int s = 0; s < j.n; ++s) j.y[s] = by[e][at + s].first, j.out[s] = by[e][at + s].second;
            p.jobs.push_back(j);
        }
    return p;
}

// The rows a job has in a layer of a decode window: for each number of rows, the recorded layer whose jobs lie nearest the mean of all of its kind
// (8,000 windows of an agent at Polyglot exercises, served on 2026-12-23). An expert's rows are the ones that still want the most experts, so that
// every row has its six
Picks recorded_picks(int T, int n, Rng& g) {
    static const std::map<int, std::vector<int>> LAYERS{
        {1, {1, 1, 1, 1, 1, 1}},
        {2, {2, 2, 1, 1, 1, 1, 1, 1, 1, 1}},
        {3, {3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}},
        {4, {3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}},
        {6, {5, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}},
        {8, {5, 4, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}}};
    const auto& sizes = LAYERS.at(T);
    std::vector<int> want(T, TOPK), at(T, 0), ids(n), rows(T);
    for (int i = 0; i < n; ++i) ids[i] = i;
    for (int i = n - 1; i > 0; --i) std::swap(ids[i], ids[g.below(i + 1)]);
    Picks p;
    for (size_t i = 0; i < sizes.size(); ++i) {
        for (int t = 0; t < T; ++t) rows[t] = t;
        std::stable_sort(rows.begin(), rows.end(), [&](int a, int b) { return want[a] > want[b]; });
        fnx::Job j{};
        j.w = ids[i], j.n = sizes[i];
        for (int s = 0; s < j.n; ++s) {
            const int t = rows[s];
            if (want[t]-- <= 0) throw std::logic_error("a recorded layer's jobs do not fill its rows");
            j.y[s] = t, j.out[s] = t * TOPK + at[t]++;
        }
        p.jobs.push_back(j);
    }
    for (int i = 0; i < T * TOPK; ++i) p.w.push_back(g.uni(.05f, .6f));
    p.distinct = (int) sizes.size();
    return p;
}

// ---- the tables
void tables() {
    const auto two = [](uint64_t g, int j) { const int v = int(g >> 8 * j & 255); return v == 8 ? 0 : v == 25 ? 1 : v == 43 ? 2 : 99; };
    const auto grid = [&](const uint32_t* mine, const uint64_t* ggml, int n, const char* what) {
        bool ok = true;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < 8; ++j) ok &= int(mine[i] >> 4 * j & 15) == 2 * two(ggml[i], j);
        check(ok, std::string("table ") + what);
    };
    grid(IQ_E_XXS, iq2xxs_grid, 256, "IQ2_XXS"), grid(IQ_E_XS, iq2xs_grid, 512, "IQ2_XS"), grid(IQ_E_S, iq2s_grid, 1024, "IQ2_S");
    check(!std::memcmp(IQ_G3_XXS, iq3xxs_grid, sizeof iq3xxs_grid), "table IQ3_XXS");
    bool ok = true;
    for (int i = 0; i < 512; ++i)
        for (int j = 0; j < 4; ++j) ok &= 2 * (int(IQ_K3_S[i] >> 4 * j & 15) - 8) + 1 == int(iq3s_grid[i] >> 8 * j & 255);
    check(ok, "table IQ3_S");
}

#include "ds41_iq_host.hpp"
template <class T> bool same(const T* a, const T* b, size_t n) { return !std::memcmp(a, b, n * sizeof(T)); }

void check_pair(const Pair& p, int fb0, int ffs, Rng& g, cudaStream_t st, const std::vector<int>& windows = {1, 2, 3, 4, 6, 8, 11, 16}) {
    const int nb = ffs / 32;
    std::vector<Expert> ex;
    for (int e = 0; e < EXPERTS; ++e) ex.push_back(expert(p, fb0, nb, g));
    std::vector<std::unique_ptr<Host>> host(EXPERTS);
#pragma omp parallel for schedule(dynamic)
    for (int e = 0; e < EXPERTS; ++e)
        if (e != COLD) host[e] = std::make_unique<Host>(p, ex[e], fb0, nb);
    const size_t step = (ex[0].s.bytes + 255) / 256 * 256;
    Dev<uint8_t> slab(step * EXPERTS);
    std::vector<const char*> gp, dp;
    for (int e = 0; e < EXPERTS; ++e) {
        cu(cudaMemcpy(slab.p + e * step, ex[e].bytes.data(), ex[e].bytes.size(), cudaMemcpyHostToDevice));
        gp.push_back(e == COLD ? nullptr : (const char*) slab.p + e * step), dp.push_back(e == COLD ? nullptr : gp.back() + ex[e].s.down);
    }
    Dev<const char*> GP(gp), DP(dp);
    for (int T : windows) {
        // rows of one job: up to 16 of 9 experts at 16 rows of a window (hot ones), and every size below
        const Picks pk = picks(T, EXPERTS, T % 2 ? 3 : 0, g);
        const int cap = route_jobs_cap(T), np = T * TOPK;
        std::vector<fnx::Job> jobs(size_t(cap), fnx::Job{});
        std::copy(pk.jobs.begin(), pk.jobs.end(), jobs.begin());
        std::vector<float> x(size_t(T) * N);
        for (float& v : x) v = g.uni(-1, 1) * g.uni(0, 3);
        for (int i = 0; i < 64; ++i) x[size_t(g.below(T)) * N + i] = 0.f;   // zero blocks too
        Dev<float> X(x), W(pk.w), D(size_t(T) * KU), GU(size_t(np) * 2 * ffs), P(size_t(np) * N);
        Dev<int8_t> Q(size_t(T) * N), H(size_t(np) * fnx::q8_1_bytes(ffs)), H2(H.n), Q81(size_t(T) * fnx::q8_1_bytes(N));
        Dev<fnx::Job> J(jobs);
        Dev<int> NJ(std::vector<int>{(int) pk.jobs.size()});
        quantize_rows(X.p, N, N, Q81.p, Q.p, D.p, T, st);
        const MxExperts mg{nullptr, 0, GP.p}, md{nullptr, 0, DP.p};
        experts_iq({p.gu, p.dn}, mg, md, fb0, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU.p, H.p, P.p, N, T, st, true);   // (g and u kept, to be seen)
        // h again by the kernel it comes from (in the lab's copy, which is held to it), from these g and u
        lean::MxsArgs la{nullptr, 0, GP.p, ffs, J.p, NJ.p, nullptr, nullptr, GU.p, W.p, LIM, H2.p, reinterpret_cast<float*>(H2.p + size_t(np) * ffs), nullptr, N};
        lean::k_mxs_h<false><<<dim3(lean::MXS_H_BLOCKS, cap), 256, 0, st>>>(la);
        cu(cudaStreamSynchronize(st));
        const auto q = Q.get(), h = H.get(), h2 = H2.get();
        const auto xd = D.get(), gu = GU.get(), part = P.get();
        const std::string tag = name(p) + " fb0 " + std::to_string(fb0) + " ffs " + std::to_string(ffs) + " T=" + std::to_string(T);
        check(same(h.data(), h2.data(), size_t(np) * ffs) && same(h.data() + size_t(np) * ffs, h2.data() + size_t(np) * ffs, size_t(np) * nb * 4), tag + ": h");
        std::vector<fnx::Job> rows;   // a job a row
        for (const auto& j : pk.jobs)
            for (int s = 0; s < j.n; ++s) { fnx::Job one{}; one.w = j.w, one.y[0] = j.y[s], one.out[0] = j.out[s]; rows.push_back(one); }
        int bad_gu = 0, bad_dn = 0, bad_cold = 0;
        const std::vector<uint8_t> blank(size_t(std::max(2 * ffs, N)) * 4, 0xff);
#pragma omp parallel
        {
            _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON), _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
            std::vector<float> want(size_t(std::max(2 * ffs, N)));
#pragma omp for schedule(dynamic) reduction(+ : bad_gu, bad_dn, bad_cold)
            for (size_t i = 0; i < rows.size(); ++i) {
                const int e = rows[i].w, t = rows[i].y[0], o = rows[i].out[0];
                const float *g_at = &gu[size_t(o) * 2 * ffs], *p_at = &part[size_t(o) * N];
                if (e == COLD) { bad_cold += std::memcmp(g_at, blank.data(), size_t(2 * ffs) * 4) || std::memcmp(p_at, blank.data(), size_t(N) * 4); continue; }
                host[e]->gate_up(&q[size_t(t) * N], &xd[size_t(t) * KU], want.data());
                bad_gu += !same(g_at, want.data(), size_t(2 * ffs));
                if (p.dn == Kind::MXFP4) continue;
                host[e]->down(&h[size_t(o) * ffs], reinterpret_cast<const float*>(&h[size_t(np) * ffs]) + size_t(o) * nb, want.data());
                bad_dn += !same(p_at, want.data(), size_t(N));
            }
        }
        {   // as the engine calls it: the same h and down, and g and u left alone
            Dev<float> GU3(GU.n), P3(P.n);
            Dev<int8_t> H3(H.n);
            experts_iq({p.gu, p.dn}, mg, md, fb0, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU3.p, H3.p, P3.p, N, T, st);
            cu(cudaStreamSynchronize(st));
            const auto gu3 = GU3.get(), part3 = P3.get();
            const auto h3 = H3.get();
            bool left = true;
            for (const float& v : gu3) left &= !std::memcmp(&v, blank.data(), 4);
            check(left && same(h3.data(), h.data(), h.size()) && same(part3.data(), part.data(), part.size()), tag + ": without g and u kept");
        }
        if (T <= 8) {
            // The bulk launcher has more picks than a decode window, and
            // its input row offsets need not fit its per-expert width.
            const int repeat = T == 8 ? 9 : 1;
            std::vector<fnx::Job> compact;
            std::vector<float> packed_w;
            for (int k = 0; k < repeat; ++k) {
                for (auto j : pk.jobs) {
                    for (int r = 0; r < j.n; ++r) j.out[r] += k * np;
                    compact.push_back(j);
                }
                packed_w.insert(packed_w.end(), pk.w.begin(), pk.w.end());
            }
            Dev<fnx::Job> bj(compact);
            Dev<int> bn(std::vector<int>{int(compact.size())});
            Dev<float> bw(packed_w), bp(size_t(repeat) * P.n);
            Dev<int8_t> bh(size_t(repeat) * H.n);
            experts_iq({p.gu, p.dn}, mg, md, fb0, ffs, bj.p, bn.p, int(compact.size()), repeat * np, Q.p, D.p, bw.p, LIM,
                       GU.p, bh.p, bp.p, N, T, st, false, true);
            cu(cudaStreamSynchronize(st));
            const auto got = bp.get();
            bool match = true;
            for (int k = 0; k < repeat; ++k) match &= same(got.data() + size_t(k) * P.n, part.data(), P.n);
            check(match, tag + ": compact bulk jobs against the window launcher");
        }
        check(!bad_gu, tag + ": gate and up, " + std::to_string(bad_gu) + " of " + std::to_string(rows.size()) + " rows");
        check(!bad_cold, tag + ": a cold expert's rows were written");
        if (p.dn != Kind::MXFP4) check(!bad_dn, tag + ": down, " + std::to_string(bad_dn) + " of " + std::to_string(rows.size()) + " rows");
        else {   // MXFP4's down by itself, on the slot's planes: the lean one's bits (which are experts_split's)
            Dev<float> P2(P.n);
            lean::MxsArgs ld{nullptr, 0, DP.p, ffs, J.p, NJ.p, nullptr, nullptr, nullptr, nullptr, 0.f, H.p, reinterpret_cast<float*>(H.p + size_t(np) * ffs), P2.p, N};
            const int gs = nb <= 8 ? 8 : nb <= 16 ? 16 : 32;
            lean::k_mxs_down_lean<4><<<dim3(N / 128, cap), lean::DN_THREADS, lean::mxs_down_smem(std::min(T, JOB_ROWS), nb), st>>>(ld, gs, 128);
            cu(cudaStreamSynchronize(st));
            const auto part2 = P2.get();
            check(same(part.data(), part2.data(), part.size()), tag + ": MXFP4's down");
        }
    }
}
// MXFP4's three launchers against experts_split
void check_launchers(int ffs, Rng& g, cudaStream_t st) {
    const int nb = ffs / 32;
    const size_t gb = size_t(2 * ffs) * KU, db = size_t(N) * nb;
    Dev<uint8_t> m(EXPERTS * (gb + db) * 17);
    std::vector<uint8_t> h(m.n);
    for (auto& v : h) v = uint8_t(g.next() >> 9);
    std::vector<const char*> gp, dp;
    for (int e = 0; e < EXPERTS; ++e) {
        uint8_t* at = &h[e * (gb + db) * 17];
        for (size_t i = 0; i < gb; ++i) at[gb * 16 + i] = uint8_t(118 + g.below(6));
        for (size_t i = 0; i < db; ++i) at[gb * 17 + db * 16 + i] = uint8_t(118 + g.below(6));
        gp.push_back(e == COLD ? nullptr : (const char*) m.p + e * (gb + db) * 17), dp.push_back(e == COLD ? nullptr : gp.back() + gb * 17);
    }
    m.put(h);
    Dev<const char*> GP(gp), DP(dp);
    for (int T : {1, 2, 4, 6}) {
        const Picks pk = picks(T, EXPERTS, 3, g);
        const int cap = route_jobs_cap(T), np = T * TOPK;
        std::vector<fnx::Job> jobs(size_t(cap), fnx::Job{});
        std::copy(pk.jobs.begin(), pk.jobs.end(), jobs.begin());
        std::vector<float> x(size_t(T) * N);
        for (float& v : x) v = g.uni(-1, 1);
        Dev<float> X(x), W(pk.w), D(size_t(T) * KU), GU(size_t(np) * 2 * ffs), GU2(GU.n), P(size_t(np) * N), P2(P.n);
        Dev<int8_t> Q(size_t(T) * N), H(size_t(np) * fnx::q8_1_bytes(ffs)), H2(H.n), Q81(size_t(T) * fnx::q8_1_bytes(N));
        Dev<fnx::Job> J(jobs);
        Dev<int> NJ(std::vector<int>{(int) pk.jobs.size()});
        quantize_rows(X.p, N, N, Q81.p, Q.p, D.p, T, st);
        const MxExperts mg{nullptr, 0, GP.p}, md{nullptr, 0, DP.p};
        experts_split(mg, md, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU.p, H.p, P.p, N, T, st);
        experts_split_gu(mg, ffs, J.p, NJ.p, cap, Q.p, D.p, GU2.p, T, st);
        experts_split_h(mg, ffs, J.p, NJ.p, cap, np, W.p, LIM, GU2.p, H2.p, st);
        experts_split_down(md, ffs, J.p, NJ.p, cap, np, H2.p, P2.p, N, T, st);
        cu(cudaStreamSynchronize(st));
        const auto a = P.get(), b = P2.get(), ga = GU.get(), gb = GU2.get();
        const auto ha = H.get(), hb = H2.get();
        check(same(ga.data(), gb.data(), ga.size()) && same(ha.data(), hb.data(), ha.size()) && same(a.data(), b.data(), a.size()), "MXFP4's launchers against experts_split, ffs " + std::to_string(ffs) + " T=" + std::to_string(T));
    }
}

// ---- timing
__global__ void k_fill(unsigned* p, size_t words, unsigned seed) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += size_t(gridDim.x) * blockDim.x) {
        unsigned x = unsigned(i) * 0x9e3779b1u ^ unsigned(i >> 32) * 0x7f4a7c15u ^ seed;
        x ^= x >> 15, x *= 0x85ebca6bu, x ^= x >> 13, x *= 0xc2b2ae35u, x ^= x >> 16;
        p[i] = x;
    }
}
__global__ void k_flush(const uint4* p, size_t n, unsigned* sink) {   // reads n x 16 bytes: the L2 (6 MB) holds nothing else after it
    unsigned s = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint4 v = p[i];
        s ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (s == 0x5a17e0ddu) *sink = s;   // (never, as the bits are: but the compiler does not know)
}
// some 190 KB of code: the SMs' instruction caches (128 KB) hold nothing else after it, so that no arm finds an earlier one's kernels there
__global__ void k_code(unsigned* sink) {
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x + 1;
#pragma unroll
    for (int i = 0; i < 2048; ++i) x ^= x << 13, x ^= x >> 17, x ^= x << 5;
    if (x == 0x5a17e0ddu) *sink = x;
}
// each arm's time from its events, us: the mean of the middle half (the events tick once a microsecond: a median would be no finer)
std::vector<double> middles(const std::vector<cudaEvent_t>& ev, int A, int reps) {
    std::vector<double> out;
    for (int a = 0; a < A; ++a) {
        std::vector<double> us;
        for (int i = a; i < reps * A; i += A) {
            float ms;
            cu(cudaEventElapsedTime(&ms, ev[2 * i], ev[2 * i + 1]));
            us.push_back(1000. * ms);
        }
        std::sort(us.begin(), us.end());
        const size_t cut = us.size() / 4;
        double sum = 0;
        for (size_t i = cut; i < us.size() - cut; ++i) sum += us[i];
        out.push_back(sum / double(us.size() - 2 * cut));
    }
    return out;
}
// us of each arm in turn, reps times in one graph, `between` before each
std::vector<double> in_graph(cudaStream_t st, int reps, const std::vector<std::function<void()>>& arms, const std::function<void()>& between, const std::vector<cudaEvent_t>& ev) {
    const int A = (int) arms.size(), n = reps * A;
    cudaGraph_t g;
    cudaGraphExec_t x;
    cu(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    const auto mark = [&](cudaEvent_t e) {   // (cudaEventRecord would capture the event, not record it: a node of the graph does)
        cudaStreamCaptureStatus s;
        cudaGraph_t into;
        const cudaGraphNode_t* after;
        size_t count;
        cu(cudaStreamGetCaptureInfo(st, &s, nullptr, &into, &after, &count));
        cudaGraphNode_t node;
        cu(cudaGraphAddEventRecordNode(&node, into, after, count, e));
        cu(cudaStreamUpdateCaptureDependencies(st, &node, 1, cudaStreamSetCaptureDependencies));
    };
    for (int i = 0; i < n; ++i) {
        between();
        mark(ev[2 * i]);
        arms[i % A]();
        mark(ev[2 * i + 1]);
    }
    cu(cudaStreamEndCapture(st, &g));
    cu(cudaGraphInstantiate(&x, g, 0));
    cu(cudaGraphLaunch(x, st));   // (the first launch of a graph also loads code)
    cu(cudaGraphLaunch(x, st));
    cu(cudaStreamSynchronize(st));
    const auto out = middles(ev, A, reps);
    cudaGraphExecDestroy(x), cudaGraphDestroy(g);
    return out;
}
// the same without a graph, launch by launch: a launch's gaps are longer than in the engine's graphs
std::vector<double> launched(cudaStream_t st, int reps, const std::vector<std::function<void()>>& arms, const std::function<void()>& between, const std::vector<cudaEvent_t>& ev) {
    const int A = (int) arms.size();
    for (int i = 0; i < reps * A; ++i) {
        between();
        cu(cudaEventRecord(ev[2 * i], st));
        arms[i % A]();
        cu(cudaEventRecord(ev[2 * i + 1], st));
    }
    cu(cudaStreamSynchronize(st));
    return middles(ev, A, reps);
}
std::vector<double> alternate(cudaStream_t st, int reps, const std::vector<std::function<void()>>& arms, const std::function<void()>& between) {
    static bool graphs = true;
    std::vector<cudaEvent_t> ev(2 * size_t(reps) * arms.size());
    for (auto& e : ev) cu(cudaEventCreate(&e));
    std::vector<double> out;
    if (graphs)
        try {
            out = in_graph(st, reps, arms, between, ev);
        } catch (const std::exception& e) {
            cudaGraph_t left;
            cudaStreamEndCapture(st, &left), cudaGetLastError();
            graphs = false;
            std::printf("  (not as graphs: %s; from here launch by launch)\n", e.what());
        }
    if (out.empty()) out = launched(st, reps, arms, between, ev);
    for (auto& e : ev) cudaEventDestroy(e);
    return out;
}
// What an instruction of a warp costs an SM, all its 64 warps at it: four independent chains a thread, each step's operand from the step before.
// Lookups in shared memory: 4 bytes of 1,024 words at random (the grids) or of 4,096 (IQ3_XXS's), 2 bytes of 64 words (the compact signs), every
// lane a bank of its own, one word for all lanes; 16 bytes of x from the L1; and arithmetic
constexpr const char* COST[] = {"lookup, 1,024 words", "lookup, 4,096 words", "lookup, 2 of 64 words", "lookup, a bank a lane", "lookup, one word", "16 bytes of x (L1)", "multiply-add", "dot product of 4", "int to float"};
template <int M>
__global__ void __launch_bounds__(256, 8) k_cost(const uint4* small, int reps, unsigned* sink) {
    extern __shared__ unsigned cost_tab[];
    constexpr unsigned WORDS = M == 0 ? 1024 : M == 1 ? 4096 : M == 2 ? 64 : 32;
    const auto mix = [](unsigned v) { v *= 0x9e3779b1u; v ^= v >> 15; v *= 0x85ebca6bu; return v ^ v >> 13; };
    if constexpr (M <= 4)
        for (unsigned i = threadIdx.x; i < WORDS; i += 256) cost_tab[i] = M >= 3 ? (i + 1) % WORDS : mix(i + 77);
    __syncthreads();
    const unsigned lane = threadIdx.x & 31, id = threadIdx.x + 256 * blockIdx.x;
    unsigned x[4], salt[4], rest = 0;
#pragma unroll
    for (int c = 0; c < 4; ++c) x[c] = M == 3 ? (lane + c) % WORDS : M == 4 ? c : M == 5 ? c * 40 : mix(4 * id + c), salt[c] = mix(4 * id + c + 12345) | 1u;
#pragma unroll 1
    for (int r = 0; r < reps; ++r)
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if constexpr (M == 0 || M == 1) x[c] = cost_tab[(x[c] + salt[c]) & (WORDS - 1)];
                else if constexpr (M == 2) x[c] = reinterpret_cast<unsigned short*>(cost_tab)[(x[c] + salt[c]) & (2 * WORDS - 1)];
                else if constexpr (M == 3 || M == 4) x[c] = cost_tab[x[c]];
                else if constexpr (M == 5) { const uint4 v = small[x[c] + (lane & 7)]; x[c] = v.x, rest ^= v.y ^ v.z ^ v.w; }   // (an entry's x: the next group's first, one for all eight)
                else if constexpr (M == 6) x[c] = x[c] * salt[c] + 0x3c6ef372u;
                else if constexpr (M == 7) x[c] = __dp4a(int(x[c]), int(salt[c]), int(x[c]));
                else x[c] = __float_as_uint(float(int(x[c])));
            }
    if ((x[0] ^ x[1] ^ x[2] ^ x[3] ^ rest) == 0x5a17e0ddu) *sink = x[0];
}
template <int M> double cost(cudaStream_t st, const uint4* small, unsigned* sink) {
    constexpr int BLOCKS = 80 * 8, PER = 4 * 4;   // eight blocks an SM; instructions a turn
    const size_t sm = M <= 4 ? 4 * (M == 1 ? 4096 : M == 0 ? 1024 : 64) : 0;
    int reps = 50;
    cudaEvent_t a, b;
    cu(cudaEventCreate(&a)), cu(cudaEventCreate(&b));
    float ms = 0;
    for (int turn = 0; turn < 3; ++turn) {   // the second and third long enough to time
        cu(cudaEventRecord(a, st));
        k_cost<M><<<BLOCKS, 256, sm, st>>>(small, reps, sink);
        cu(cudaEventRecord(b, st)), cu(cudaEventSynchronize(b)), cu(cudaEventElapsedTime(&ms, a, b));
        if (turn < 2 && ms < 2.f) reps = std::max(reps, int(reps * 3.f / std::max(ms, 0.01f)));
    }
    cudaEventDestroy(a), cudaEventDestroy(b);
    return ms * 1e-3 * 1.38e9 / (double(BLOCKS) / 80 * 8 * PER * reps);   // cycles at 1,380 MHz, a warp instruction and SM
}
void costs(cudaStream_t st) {
    std::vector<uint4> s(256);
    Rng g;
    for (size_t i = 0; i < s.size(); ++i) s[i] = {unsigned(i / 8 * 5 % 32 * 8), g.bits(), g.bits(), g.bits()};
    Dev<uint4> small(s);
    Dev<unsigned> sink(1);
    const double c[] = {cost<0>(st, small.p, sink.p), cost<1>(st, small.p, sink.p), cost<2>(st, small.p, sink.p), cost<3>(st, small.p, sink.p), cost<4>(st, small.p, sink.p),
                        cost<5>(st, small.p, sink.p), cost<6>(st, small.p, sink.p), cost<7>(st, small.p, sink.p), cost<8>(st, small.p, sink.p)};
    std::printf("\ncycles an instruction of a warp keeps an SM (at 1,380 MHz; a lookup's address, a mask and an add are in it):\n");
    for (int i = 0; i < 9; ++i) std::printf("  %-24s %6.2f\n", COST[i], c[i]);
    std::fflush(stdout);
}
void timing(int reps, cudaStream_t st) {
    constexpr int POOL = 48, BIG = 1152;
    constexpr int SLICES[] = {608, 928, 384, 1152, 832, 320};
    constexpr int ROWS[] = {1, 2, 3, 4, 6, 8};
    size_t most = 0;
    for (const Pair& p : PAIRS) most = std::max(most, (iq::slot(p.gu, p.dn, 0, BIG / 32, N, N).bytes + 255) / 256 * 256);
    const size_t mx_gu = size_t(2 * BIG) * KU * 17, mx_dn = size_t(N) * BIG / 32 * 17, mx_step = (mx_gu + mx_dn + 255) / 256 * 256;
    Dev<unsigned> weights(size_t(POOL) * std::max(most, mx_step) / 4), sink(1);
    Dev<uint4> other(1 << 20);   // 16 MB
    k_fill<<<1280, 256, 0, st>>>(weights.p, weights.n, 1u);
    k_fill<<<1280, 256, 0, st>>>((unsigned*) other.p, other.n * 4, 2u);
    Rng g;
    std::vector<int8_t> q(size_t(8) * N);
    for (auto& v : q) v = int8_t(g.below(255) - 127);
    std::vector<float> qd(size_t(8) * KU);
    for (auto& v : qd) v = g.uni(.001f, .02f);
    Dev<int8_t> Q(q), H(size_t(8) * TOPK * fnx::q8_1_bytes(BIG));
    Dev<float> D(qd), GU(size_t(8) * TOPK * 2 * BIG), P(size_t(8) * TOPK * N);
    const auto between = [&] { k_code<<<160, 32, 0, st>>>(sink.p), k_flush<<<320, 256, 0, st>>>(other.p, other.n, sink.p); };
    std::map<std::pair<int, int>, std::vector<std::array<double, 2>>> all;   // (slice, rows): each pair's ratios, to today and to lean
    std::printf("\nus of gate and up, h and down of a window's experts (a recorded layer's jobs), in turn (%d times, the mean of the middle half), "
                "behind 190 KB of other code and 16 MB of other reads\n", reps);
    std::printf("%-19s %5s %4s %4s %4s |", "gate and up / down", "slice", "rows", "jobs", "exp.");
    for (const char* arm : {"today", "lean", "iq", "lean once"}) std::printf(" %9s", arm);
    std::printf(" | %6s %6s   iq over\n", "today", "lean");
    for (int ffs : SLICES)
        for (int T : ROWS) {
            Rng gp;   // the same picks for every pair
            gp.s += unsigned(T);
            const Picks pk = recorded_picks(T, POOL, gp);
            const int cap = route_jobs_cap(T), np = T * TOPK, nb = ffs / 32;
            std::vector<fnx::Job> jobs(size_t(cap), fnx::Job{});
            std::copy(pk.jobs.begin(), pk.jobs.end(), jobs.begin());
            Dev<fnx::Job> J(jobs);
            Dev<int> NJ(std::vector<int>{(int) pk.jobs.size()});
            Dev<float> W(pk.w);
            const size_t mg = size_t(2 * ffs) * KU * 17, ms = (mg + size_t(N) * nb * 17 + 255) / 256 * 256;
            std::vector<const char*> a, b;
            for (int e = 0; e < POOL; ++e) a.push_back((const char*) weights.p + e * ms), b.push_back(a.back() + mg);
            Dev<const char*> A(a), B(b);
            const MxExperts mxg{nullptr, 0, A.p}, mxd{nullptr, 0, B.p};
            for (const Pair& p : PAIRS) {
                const iq::Slot s = iq::slot(p.gu, p.dn, 0, nb, N, N);
                const size_t step = (s.bytes + 255) / 256 * 256;
                std::vector<const char*> c, d;
                for (int e = 0; e < POOL; ++e) c.push_back((const char*) weights.p + e * step), d.push_back(c.back() + s.down);
                Dev<const char*> C(c), DD(d);
                const MxExperts ig{nullptr, 0, C.p}, id{nullptr, 0, DD.p};
                const auto us = alternate(st, reps, {[&] { experts_split(mxg, mxd, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU.p, H.p, P.p, N, T, st); },
                                                     [&] { lean::experts(mxg, mxd, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU.p, H.p, P.p, N, T, st); },
                                                     [&] { experts_iq({p.gu, p.dn}, ig, id, 0, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU.p, H.p, P.p, N, T, st); },
                                                     [&] { lean::experts(mxg, mxd, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU.p, H.p, P.p, N, T, st, true); }}, between);
                all[{ffs, T}].push_back({us[2] / us[0], us[2] / us[1]});
                std::printf("%-19s %5d %4d %4zu %4d |", name(p).c_str(), ffs, T, pk.jobs.size(), pk.distinct);
                for (double u : us) std::printf(" %9.1f", u);
                std::printf(" | %6.3f %6.3f\n", us[2] / us[0], us[2] / us[1]);
                std::fflush(stdout);
            }
        }
    // the means over the layers that a stage has of this file, on its cards' slices (a stage waits for its widest)
    struct Stage {
        const char* cards;
        int from, to;
        std::vector<int> slices;
    };
    const std::vector<Stage> stages{{"eight", 0, 20, {832, 320}}, {"eight", 20, 40, {832, 320}}, {"six", 0, 27, {928, 608, 384}}, {"six", 27, 40, {1152}}};
    std::printf("\nexperts_iq over MXFP4's time: means over each stage's layers\n%-5s %-6s %5s %-5s |", "cards", "layers", "slice", "over");
    for (int T : ROWS) std::printf(" %d row%s", T, T > 1 ? "s" : " ");
    std::printf("\n");
    std::map<std::string, double> worst;
    for (const Stage& s : stages)
        for (int ffs : s.slices)
            for (int way = 0; way < 2; ++way) {
                std::printf("%-5s %2d-%-3d %5d %-5s |", s.cards, s.from, s.to - 1, ffs, way ? "lean" : "today");
                for (int T : ROWS) {
                    double sum = 0, layers = 0;
                    for (int i = 0; i < 7; ++i) {
                        const int l = std::max(0, std::min(PAIRS[i].to, s.to) - std::max(PAIRS[i].from, s.from));
                        sum += l * all[{ffs, T}][i][way], layers += l;
                    }
                    std::printf(" %6.2f", sum / layers);
                    if (!way) worst[s.cards] = std::max(worst[s.cards], sum / layers);
                }
                std::printf("\n");
            }
    const auto side = [](double x) { return x > 0.85 ? "OVER" : "under"; };
    std::printf("\nover today's, the largest of these means: eight cards %.3f (%s 0.85), six cards %.3f (%s 0.85)\n", worst["eight"], side(worst["eight"]), worst["six"], side(worst["six"]));
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string what = argc > 1 ? argv[1] : "both";
        const int reps = argc > 2 ? std::max(1, std::atoi(argv[2])) : 40;
        if (what == "tables") {
            tables();
            std::printf("ds41_iq_test tables: %d checks, %d failed\n", checks, fails);
            return fails ? 1 : 0;
        }
        cudaStream_t st;
        cu(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        if (what == "check" || what == "both") {
            Rng g;
            tables();
            for (int ffs : {64, 384, 608}) check_launchers(ffs, g, st);
            for (const Pair& p : PAIRS) {
                check_pair(p, 0, 608, g, st);
                check_pair(p, 19, 384, g, st);   // the second card of a stage: its slice begins inside a D-block
                check_pair(p, 5, 64, g, st, {1, 2, 3, 4, 6, 8, 11, 16, 40, 64});   // parts without a unit; more rows than a window has (a short prompt's)
                for (int ffs : {320, 832}) check_pair(p, 0, ffs, g, st, {1, 2, 3, 4, 5, 6, 7, 8});
                for (int fb0 : {1, 2, 4, 6, 7}) check_pair(p, fb0, 160, g, st, {2, 5});   // a slice from every place in a D-block
                check_pair(p, 36, 1152, g, st, {8, 16});   // half of all columns: jobs whose rows of h take a block more than one trip
                std::printf("  %s checked: %d checks, %d failed\n", name(p).c_str(), checks, fails);
                std::fflush(stdout);
            }
            std::printf("ds41_iq_test: %d checks, %d failed\n", checks, fails);
            if (fails) return 1;
        }
        if (what == "time" || what == "both") costs(st), timing(reps, st);
        cu(cudaStreamDestroy(st));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ds41_iq_test: %s\n", e.what());
        return 2;
    }
}
