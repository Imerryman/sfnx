// The CPU expert tier's kernels on a card (src/tier_kernels.cuh) against the real pool and service (src/cpu_pool.hpp)
// through a mapped mailbox, no model file needed: Nano's expert shape (768 -> 4096 -> 768, relu(16 tanh(x/16))^2), three
// layers of 24 cold experts on two arena parts, random weights, windows of random picks (some cold, some "VRAM").
//   - each call publishes (or answers itself), the card waits and adds the CPU's part onto its rows: the rows come back
//     bit for bit (its own rows + part 0) + part 1, the parts from the scalar reference (src/cpu_mx_ref.hpp) of the plain
//     grouping of the window's picks; rows without a cold pick and self-answered calls untouched;
//   - a captured graph of a window's calls replayed over later windows with only ctl[1] (the tag) and the inputs
//     changed: the call numbers come from device memory, so every replay is served afresh;
//   - the counters (calls, published, picks, cold picks, entries);
//   - the timeout (the service held: ERR_TIMEOUT, the rows untouched), a refusal (an expert the arena lacks:
//     ERR_ABORT, MB_ERR_COLD), and calls served again after each;
//   - timing: a call's round trip with one cold expert of one row, a self-answered call, and a 16-row window's call
//     with its cold experts (a card's view of the pool's cost; the box shares its cores).
// Exits 1 after reporting every failure.
//   bin/tier_kern_test
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/cpu_mx_ref.hpp"
#include "../src/cpu_pool.hpp"
#include "../src/numa_arena.hpp"
#include "../src/tier_kernels.cuh"

using namespace fnx;
using namespace fnx::cpu;

namespace {

int fails = 0;
void fail(const std::string& m) {
    std::printf("FAIL: %s\n", m.c_str());
    ++fails;
}
void ok(const std::string& m) { std::printf("ok: %s\n", m.c_str()); }
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull) {}
    uint32_t u32() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t) (s >> 32);
    }
    float uni() { return (float) (u32() >> 8) * (1.0f / 16777216.0f); }
    float normal() {
        const float a = std::max(uni(), 1e-7f), b = uni();
        return std::sqrt(-2.0f * std::log(a)) * std::cos(6.28318531f * b);
    }
    int below(int n) { return (int) (u32() % (uint32_t) n); }
};

constexpr int NLAY = 3, COLD = 24, CAND = 48, NE = 512, OS = 800;   // OS: the rows' stride (floats)
int K=10; // --dspark exercises 30/32 rows at top-3; Nano stays at 16 rows/top-10.
const int LAYER_ID[NLAY] = {4, 9, 37};                                       // the model's layer numbers (the calls)

struct Src {
    std::vector<uint8_t> up, down;
};

struct World {
    ExpertShape s{768, 4096, 768, NE, false, Act::RELU2};
    std::vector<std::vector<int>> cand;
    std::vector<std::vector<char>> cold;         // [layer][expert]: in the arena
    std::vector<std::vector<Src>> src;
    std::unique_ptr<NumaArena> A;
    std::unique_ptr<CpuPool> pool;
    std::unique_ptr<MbService> svc;
    MbLayout L{};
    void* box = nullptr;
    void* dbox = nullptr;
    // device
    const char** tab = nullptr;                  // [NLAY][NE]
    int *topi = nullptr, *ctl = nullptr, *nent = nullptr;
    float *topw = nullptr, *out = nullptr;
    uint8_t* latq = nullptr;
    unsigned *cnt = nullptr, *err = nullptr;
    unsigned long long *stats = nullptr, *lstats = nullptr;
    std::vector<tier::CallDev> call;
    int b0[2], b1[2];
};

void rand_mx(std::vector<uint8_t>& v, size_t blocks, Rng& r) {
    v.resize(blocks * 17);
    for (size_t b = 0; b < blocks; ++b) {
        uint8_t* p = v.data() + b * 17;
        p[0] = (uint8_t) (118 + r.below(6));
        for (int j = 1; j < 17; ++j) p[j] = (uint8_t) r.u32();
    }
}

// one window's inputs for every layer: picks (VRAM-only for the layers in vram_only), weights, q8 rows, starting rows
struct Win {
    int T = 0;
    std::vector<std::vector<int>> ex;
    std::vector<std::vector<float>> w;
    std::vector<std::vector<uint8_t>> q8;
    std::vector<std::vector<float>> out0;
};
Win make_win(World& W, Rng& r, int T, uint32_t vram_only_mask, int lacking_layer = -1) {
    Win v;
    v.T = T;
    for (int l = 0; l < NLAY; ++l) {
        std::vector<int> ex((size_t) T * K);
        std::vector<float> w((size_t) T * K);
        for (int row = 0; row < T; ++row)
            for (int j = 0; j < K;) {
                const bool vram = vram_only_mask >> l & 1;
                const int e = W.cand[(size_t) l][(size_t) (vram ? COLD + r.below(CAND - COLD) : r.below(CAND))];
                bool dup = false;
                for (int q = 0; q < j; ++q) dup = dup || ex[(size_t) row * K + q] == e;
                if (dup) continue;
                ex[(size_t) row * K + j] = e;
                w[(size_t) row * K + j] = 0.05f + 0.4f * r.uni();
                ++j;
            }
        if (l == lacking_layer) ex[0] = NE - 1;   // marked cold on the card (tab null) but not in the arena: refused
        std::vector<uint8_t> q8((size_t) T * W.L.q8_row());
        std::vector<float> x((size_t) W.s.k_in);
        for (int row = 0; row < T; ++row) {
            for (float& a : x) a = r.normal();
            ref::q81_row(x.data(), W.s.k_in, q8.data() + (size_t) row * W.L.q8_row());
        }
        std::vector<float> o((size_t) T * OS);
        for (float& a : o) a = r.normal();
        v.ex.push_back(std::move(ex));
        v.w.push_back(std::move(w));
        v.q8.push_back(std::move(q8));
        v.out0.push_back(std::move(o));
    }
    return v;
}

// what the card's rows must be after the window: its rows + part 0 + part 1 of the reference's, in that order, for each
// row with a cold pick; untouched otherwise. Also the expected counters' increments
struct Want {
    std::vector<std::vector<float>> out;
    unsigned long long calls = 0, published = 0, picks = 0, coldp = 0, entries = 0;
};
Want expect(World& W, const Win& v, bool lacking_is_cold = false) {
    Want wt;
    for (int l = 0; l < NLAY; ++l) {
        std::vector<float> o = v.out0[(size_t) l];
        std::vector<MbEnt> ent;
        std::map<int, int> at;
        for (int i = 0; i < v.T * K; ++i) {
            const int e = v.ex[(size_t) l][(size_t) i];
            const bool cold = W.cold[(size_t) l][(size_t) e] || (lacking_is_cold && e == NE - 1);
            if (!cold) continue;
            auto it = at.find(e);
            if (it == at.end()) {
                it = at.emplace(e, (int) ent.size()).first;
                ent.push_back(MbEnt{});
                ent.back().expert = e;
            }
            MbEnt& E = ent[(size_t) it->second];
            E.row[E.n] = (uint8_t) (i / K);
            E.w[E.n] = v.w[(size_t) l][(size_t) i];
            ++E.n;
            ++wt.coldp;
        }
        ++wt.calls;
        wt.picks += (unsigned long long) v.T * K;
        wt.entries += ent.size();
        if (!ent.empty()) {
            ++wt.published;
            if (!(lacking_is_cold && at.count(NE - 1))) {
                std::vector<ref::Expert> rex;
                for (const MbEnt& E : ent) {
                    const Src& x = W.src[(size_t) l][(size_t) E.expert];
                    rex.push_back(ref::Expert{nullptr, x.up.data(), x.down.data()});
                }
                std::vector<float> p0((size_t) MB_ROWS * W.L.part_row()), p1(p0.size());
                float* outs[2] = {p0.data(), p1.data()};
                const uint32_t mask = ref::batch(W.s, 16.0f, 2, W.b0, W.b1, v.q8[(size_t) l].data(), W.L.q8_row(), ent.data(), (int) ent.size(), rex.data(),
                                                 outs, W.L.part_row());
                for (int t = 0; t < v.T; ++t)
                    if (mask >> t & 1)
                        for (int j = 0; j < W.s.n_out; ++j) {
                            float a = o[(size_t) t * OS + j];
                            a += p0[(size_t) t * W.L.part_row() + j];
                            a += p1[(size_t) t * W.L.part_row() + j];
                            o[(size_t) t * OS + j] = a;
                        }
            }
        }
        wt.out.push_back(std::move(o));
    }
    return wt;
}

void upload(World& W, const Win& v, uint32_t tag) {
    const int h[2] = {0, (int) tag};
    ck(cudaMemcpy(W.ctl, h, sizeof h, cudaMemcpyHostToDevice), "ctl");
    for (int l = 0; l < NLAY; ++l) {
        ck(cudaMemcpy(W.topi + (size_t) l * MB_ROWS * K, v.ex[(size_t) l].data(), v.ex[(size_t) l].size() * 4, cudaMemcpyHostToDevice), "topi");
        ck(cudaMemcpy(W.topw + (size_t) l * MB_ROWS * K, v.w[(size_t) l].data(), v.w[(size_t) l].size() * 4, cudaMemcpyHostToDevice), "topw");
        ck(cudaMemcpy(W.latq + (size_t) l * MB_ROWS * W.L.q8_row(), v.q8[(size_t) l].data(), v.q8[(size_t) l].size(), cudaMemcpyHostToDevice), "q8");
        ck(cudaMemcpy(W.out + (size_t) l * MB_ROWS * OS, v.out0[(size_t) l].data(), v.out0[(size_t) l].size() * 4, cudaMemcpyHostToDevice), "rows");
    }
}

void launch(World& W, int T, cudaStream_t st, unsigned long long limit_ns) {
    for (int l = 0; l < NLAY; ++l) {
        tier::k_tier_publish<<<1, tier::PUB_THREADS, 0, st>>>(W.call[(size_t) l], W.topi + (size_t) l * MB_ROWS * K, W.topw + (size_t) l * MB_ROWS * K, T,
                                                            W.latq + (size_t) l * MB_ROWS * W.L.q8_row());
        tier::k_tier_wait_add<<<tier::WAIT_BLOCKS, tier::WAIT_THREADS, 0, st>>>(W.call[(size_t) l], T, W.out + (size_t) l * MB_ROWS * OS, OS, W.err, limit_ns);
    }
    ck(cudaGetLastError(), "launch");
}

bool rows_equal(World& W, const Win& v, const Want& wt, std::string& why) {
    for (int l = 0; l < NLAY; ++l) {
        std::vector<float> got((size_t) v.T * OS);
        ck(cudaMemcpy(got.data(), W.out + (size_t) l * MB_ROWS * OS, got.size() * 4, cudaMemcpyDeviceToHost), "rows back");
        for (size_t i = 0; i < got.size(); ++i)
            if (std::memcmp(&got[i], &wt.out[(size_t) l][i], 4)) {
                why = "layer " + std::to_string(LAYER_ID[l]) + " row " + std::to_string(i / OS) + " value " + std::to_string(i % OS) + ": " +
                      std::to_string(got[i]) + " against " + std::to_string(wt.out[(size_t) l][i]);
                return false;
            }
    }
    return true;
}

std::vector<unsigned long long> stats_of(World& W) {
    std::vector<unsigned long long> s(tier::S_N);
    ck(cudaMemcpy(s.data(), W.stats, s.size() * 8, cudaMemcpyDeviceToHost), "stats");
    return s;
}
unsigned err_of(World& W, bool clear = true) {
    unsigned e = 0;
    ck(cudaMemcpy(&e, W.err, 4, cudaMemcpyDeviceToHost), "err");
    if (clear) ck(cudaMemset(W.err, 0, 4), "err");
    return e;
}

void run() {
    World W;
    Rng r(11);
    W.s.check();
    // the arena's two parts on two NUMA nodes when the process may use two (a window's container), else both on one
    const Topology topo = topology();
    std::vector<int> nodes;
    for (int n : topo.nodes)
        if (topo.mem_ok(n)) nodes.push_back(n);
    if (nodes.empty()) throw std::runtime_error("no NUMA node this process may use");
    if (nodes.size() == 1) nodes.push_back(nodes[0]);
    nodes.resize(2);
    const int node = nodes[0];
    W.cand.resize(NLAY);
    W.cold.assign(NLAY, std::vector<char>(NE, 0));
    W.src.assign(NLAY, std::vector<Src>(NE));
    W.A = std::make_unique<NumaArena>(W.s, nodes, std::vector<int>(NLAY, COLD));
    for (int l = 0; l < NLAY; ++l) {
        std::vector<int> ids(NE - 1);   // NE - 1 is kept out: the "lacking" expert
        for (int e = 0; e < NE - 1; ++e) ids[(size_t) e] = e;
        for (int e = NE - 2; e > 0; --e) std::swap(ids[(size_t) e], ids[(size_t) r.below(e + 1)]);
        W.cand[(size_t) l].assign(ids.begin(), ids.begin() + CAND);
        for (int i = 0; i < COLD; ++i) {
            const int e = W.cand[(size_t) l][(size_t) i];
            Src& x = W.src[(size_t) l][(size_t) e];
            rand_mx(x.up, (size_t) W.s.ff * W.s.kb(), r);
            rand_mx(x.down, (size_t) W.s.n_out * W.s.nb(), r);
            W.A->fill(l, i, nullptr, x.up.data(), x.down.data());
            W.A->set_slot(l, e, i);
            W.cold[(size_t) l][(size_t) e] = 1;
        }
    }
    W.b0[0] = W.A->b0(0), W.b1[0] = W.A->b1(0), W.b0[1] = W.A->b0(1), W.b1[1] = W.A->b1(1);
    PoolOpts po;
    po.threads = 4;
    po.spin_us = 2000;
    W.pool = std::make_unique<CpuPool>(*W.A, po);
    W.L = MbLayout{W.s.k_in, W.s.n_out, 2, MB_ROWS * K, 64};
    ck(cudaSetDevice(0), "device");
    ck(cudaHostAlloc(&W.box, W.L.bytes(), cudaHostAllocPortable | cudaHostAllocMapped), "mailbox");
    std::memset(W.box, 0, W.L.bytes());
    ck(cudaHostGetDevicePointer(&W.dbox, W.box, 0), "mailbox device address");
    SvcOpts so;
    so.lim = {16.0f};
    so.idle_us = 20000;
    so.nap_us = 20;
    W.svc = std::make_unique<MbService>(*W.pool, std::vector<MbService::Box>{{W.box, W.L}}, so);
    // the card's buffers; the layer tables: a non-null address for a "VRAM" expert (never read), null for a cold one
    // (and for the lacking expert NE - 1, which the arena does not hold)
    std::vector<const char*> tab((size_t) NLAY * NE);
    for (int l = 0; l < NLAY; ++l)
        for (int e = 0; e < NE; ++e) tab[(size_t) l * NE + e] = W.cold[(size_t) l][(size_t) e] || e == NE - 1 ? nullptr : (const char*) 0x1000;
    // (the lacking expert is null in every table but never picked unless a test asks: make_win draws from cand)
    ck(cudaMalloc(&W.tab, tab.size() * sizeof(char*)), "alloc");
    ck(cudaMemcpy(W.tab, tab.data(), tab.size() * sizeof(char*), cudaMemcpyHostToDevice), "tab");
    ck(cudaMalloc(&W.topi, (size_t) NLAY * MB_ROWS * K * 4), "alloc");
    ck(cudaMalloc(&W.topw, (size_t) NLAY * MB_ROWS * K * 4), "alloc");
    ck(cudaMalloc(&W.latq, (size_t) NLAY * MB_ROWS * W.L.q8_row()), "alloc");
    ck(cudaMalloc(&W.out, (size_t) NLAY * MB_ROWS * OS * 4), "alloc");
    ck(cudaMalloc(&W.ctl, 8), "alloc");
    ck(cudaMalloc(&W.nent, 64 * 4), "alloc");
    ck(cudaMalloc(&W.cnt, (size_t) NLAY * NE * 4), "alloc");
    ck(cudaMalloc(&W.err, 4), "alloc");
    ck(cudaMalloc(&W.stats, tier::S_N * 8), "alloc");
    ck(cudaMalloc(&W.lstats, (size_t) NLAY * tier::L_N * 8), "alloc");
    ck(cudaMemset(W.err, 0, 4), "zero");
    ck(cudaMemset(W.stats, 0, tier::S_N * 8), "zero");
    ck(cudaMemset(W.lstats, 0, (size_t) NLAY * tier::L_N * 8), "zero");
    ck(cudaMemset(W.cnt, 0, (size_t) NLAY * NE * 4), "zero");
    for (int l = 0; l < NLAY; ++l) {
        tier::CallDev d;
        d.box = W.dbox;
        d.L = W.L;
        d.ctl = W.ctl;
        d.tab = W.tab + (size_t) l * NE;
        d.call = LAYER_ID[l];
        d.layer = l;   // the arena's layer index (the service checks it against the arena's layers)
        d.k = K;
        d.cnt = W.cnt + (size_t) l * NE;
        d.nent = W.nent + l;
        d.stats = W.stats;
        d.lstats = W.lstats + (size_t) l * tier::L_N;
        W.call.push_back(d);
    }
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    const unsigned long long LIMIT = 2000000000ull;
    const std::string tag = "tier kernels (Nano's experts, parts on nodes " + std::to_string(nodes[0]) + " and " + std::to_string(nodes[1]) + ")";
    (void) node;

    // ds41 WP11b: invalid row counts fail before any input or mailbox read.
    for(int invalid:{0,cpu::MB_ROWS+1}){
        auto call=W.call[0];
        tier::k_tier_publish<<<1,tier::PUB_THREADS,0,st>>>(call,nullptr,nullptr,invalid,nullptr);
        tier::k_tier_wait_add<<<1,tier::WAIT_THREADS,0,st>>>(call,invalid,nullptr,OS,W.err,LIMIT);
        ck(cudaStreamSynchronize(st),"publish bound");unsigned e=0;
        ck(cudaMemcpy(&e,W.err,4,cudaMemcpyDeviceToHost),"publish bound error");
        if(e!=tier::ERR_ABORT)fail("device publisher bounds");
        ck(cudaMemset(W.err,0,4),"clear bound error");
    }
    ok("device publisher rejects 0 and 33 rows before reading inputs");

    // 1. windows launched directly: rows bit for bit, counters
    {
        int bad = 0, self = 0;
        Want total;
        uint32_t tagn = 1;
        for (int w = 0; w < 24; ++w, ++tagn) {
            const int T = w % 6 == 5 ? (K==3?30:16) : 1 + r.below(8);
            const uint32_t vram_only = w % 4 == 3 ? 2u : 0u;   // now and then a layer with no cold pick
            const Win v = make_win(W, r, T, vram_only);
            const Want wt = expect(W, v);
            total.calls += wt.calls, total.published += wt.published, total.picks += wt.picks, total.coldp += wt.coldp, total.entries += wt.entries;
            self += (int) (wt.calls - wt.published);
            upload(W, v, tagn);
            launch(W, T, st, LIMIT);
            ck(cudaStreamSynchronize(st), "window");
            std::string why;
            const unsigned e = err_of(W);
            if ((e || !rows_equal(W, v, wt, why)) && bad++ < 3) fail(tag + ": window " + std::to_string(w) + ": err " + std::to_string(e) + " " + why);
        }
        const auto s = stats_of(W);
        const bool counters = s[tier::S_CALLS] == total.calls && s[tier::S_PUBLISHED] == total.published && s[tier::S_PICKS] == total.picks &&
                              s[tier::S_COLD] == total.coldp && s[tier::S_ENTRIES] == total.entries;
        if (!bad && counters)
            ok(tag + ": 24 windows x 3 calls launched: every row bit for bit (its own + part 0 + part 1 of the reference), " + std::to_string(self) +
               " calls answered themselves untouched; counters " + std::to_string(s[tier::S_CALLS]) + " calls, " + std::to_string(s[tier::S_PUBLISHED]) +
               " published, " + std::to_string(s[tier::S_COLD]) + " of " + std::to_string(s[tier::S_PICKS]) + " picks cold, " +
               std::to_string(s[tier::S_ENTRIES]) + " entries");
        else if (!counters)
            fail(tag + ": the counters differ from the windows' (calls " + std::to_string(s[tier::S_CALLS]) + "/" + std::to_string(total.calls) + ", cold " +
                 std::to_string(s[tier::S_COLD]) + "/" + std::to_string(total.coldp) + ")");
    }
    // 2. a captured graph replayed: only the tag (ctl[1]) and the inputs change
    {
        const int T = 7;
        cudaGraph_t g;
        cudaGraphExec_t ge;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "capture");
        launch(W, T, st, LIMIT);
        ck(cudaStreamEndCapture(st, &g), "capture");
        ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
        int bad = 0;
        for (int w = 0; w < 12; ++w) {
            const Win v = make_win(W, r, T, w == 5 ? 7u : 0u);   // window 5: no cold pick in any layer
            const Want wt = expect(W, v);
            upload(W, v, 1000 + (uint32_t) w);
            ck(cudaGraphLaunch(ge, st), "graph launch");
            ck(cudaStreamSynchronize(st), "graph window");
            std::string why;
            const unsigned e = err_of(W);
            if ((e || !rows_equal(W, v, wt, why)) && bad++ < 3) fail(tag + ": graph replay " + std::to_string(w) + ": err " + std::to_string(e) + " " + why);
        }
        if (!bad) ok(tag + ": a captured window replayed 12 times with new tags and inputs (one with no cold pick): every row bit for bit");
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
    }
    // 3. the timeout: the service held; then the engine's abort and calls served again
    {
        const Win v = make_win(W, r, 3, 0u);
        upload(W, v, 2000);
        W.svc->hold(true);
        const auto t0 = std::chrono::steady_clock::now();
        launch(W, 3, st, 50000000ull);   // 50 ms
        ck(cudaStreamSynchronize(st), "timeout window");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const unsigned e = err_of(W);
        std::string why;
        Want untouched;
        untouched.out = v.out0;
        const bool same = rows_equal(W, v, untouched, why);
        W.svc->abort_pending(MB_ERR_STOP);
        W.svc->hold(false);
        const Win v2 = make_win(W, r, 4, 0u);
        const Want wt2 = expect(W, v2);
        upload(W, v2, 2001);
        launch(W, 4, st, LIMIT);
        ck(cudaStreamSynchronize(st), "after timeout");
        const unsigned e2 = err_of(W);
        std::string why2;
        const bool fine = !e2 && rows_equal(W, v2, wt2, why2);
        if ((e & tier::ERR_TIMEOUT) && !(e & tier::ERR_ABORT) && same && fine)
            ok(tag + ": the service held: ERR_TIMEOUT after the 50 ms limit (3 calls, " + std::to_string((int) ms) + " ms), the rows untouched; after "
                     "abort_pending the next window is served bit for bit");
        else
            fail(tag + ": timeout: err " + std::to_string(e) + (same ? "" : ", rows touched: " + why) + "; next window err " + std::to_string(e2) + " " + why2);
    }
    // 4. a refusal: a pick the card marks cold that the arena lacks (MB_ERR_COLD), then a window served again
    {
        const Win v = make_win(W, r, 2, 0u, 1);
        Want wt = expect(W, v, true);   // layer 1's rows untouched (refused); the others served
        upload(W, v, 3000);
        launch(W, 2, st, LIMIT);
        ck(cudaStreamSynchronize(st), "refusal window");
        const unsigned e = err_of(W);
        const auto s = stats_of(W);
        std::string why;
        const bool rows = rows_equal(W, v, wt, why);
        const Win v2 = make_win(W, r, 5, 0u);
        const Want wt2 = expect(W, v2);
        upload(W, v2, 3001);
        launch(W, 5, st, LIMIT);
        ck(cudaStreamSynchronize(st), "after refusal");
        const unsigned e2 = err_of(W);
        std::string why2;
        const bool fine = !e2 && rows_equal(W, v2, wt2, why2);
        if ((e & tier::ERR_ABORT) && !(e & tier::ERR_TIMEOUT) && s[tier::S_LAST_ERR] == MB_ERR_COLD && rows && fine)
            ok(tag + ": an expert the arena lacks: ERR_ABORT (err MB_ERR_COLD), the refused call's rows untouched, the others served; the next "
                     "window served bit for bit");
        else
            fail(tag + ": refusal: err " + std::to_string(e) + ", last err " + std::to_string(s[tier::S_LAST_ERR]) + (rows ? "" : ", rows: " + why) +
                 "; next window err " + std::to_string(e2) + " " + why2);
    }
    // 5. timing (a card's view): one call of one cold expert and one row; a self-answered call; a 16-row window's call
    {
        auto time_calls = [&](int T, uint32_t vram_only, int n, uint32_t tag0, bool one_cold) {
            Win v = make_win(W, r, T, vram_only);
            if (one_cold)   // one row, one cold pick: the rest VRAM experts
                for (int l = 0; l < NLAY; ++l)
                    for (int j = 0; j < K; ++j) v.ex[(size_t) l][(size_t) j] = W.cand[(size_t) l][(size_t) (j ? COLD + j : 0)];
            cudaEvent_t a, b;
            ck(cudaEventCreate(&a), "event");
            ck(cudaEventCreate(&b), "event");
            std::vector<float> ms;
            for (int i = 0; i < n; ++i) {
                upload(W, v, tag0 + (uint32_t) i);
                ck(cudaEventRecord(a, st), "event");
                launch(W, T, st, LIMIT);
                ck(cudaEventRecord(b, st), "event");
                ck(cudaEventSynchronize(b), "event");
                float x = 0;
                ck(cudaEventElapsedTime(&x, a, b), "event");
                if (i) ms.push_back(x / NLAY);
            }
            cudaEventDestroy(a);
            cudaEventDestroy(b);
            std::sort(ms.begin(), ms.end());
            return std::make_pair(ms[ms.size() / 2], ms[ms.size() * 9 / 10]);
        };
        const auto one = time_calls(1, 0u, 101, 4000, true);
        const auto self = time_calls(1, 7u, 101, 5000, false);
        const int full_rows=K==3?32:16;
        const auto full = time_calls(full_rows, 0u, 41, 6000, false);
        err_of(W);
        std::printf("   timing a call (publish, the pool, wait and add; median / p90): one cold expert of one row %.3f / %.3f ms; answered itself "
                    "%.3f / %.3f ms; a %d-row window's (~%d cold experts) %.3f / %.3f ms\n",
                    one.first, one.second, self.first, self.second, full_rows, COLD * 3 / 4, full.first, full.second);
    }
    const MbService::Stats sv = W.svc->stats();
    std::printf("   the service: %llu requests, %llu refused, slowest %.2f ms\n", (unsigned long long) sv.requests, (unsigned long long) sv.aborted,
                sv.max_us / 1e3);
    W.svc.reset();
    cudaStreamDestroy(st);
    cudaFreeHost(W.box);
}

}  // namespace

int main(int argc,char** argv) {
    if(argc==2&&std::string(argv[1])=="--dspark")K=3;
    else if(argc!=1){std::printf("usage: tier_kern_test [--dspark]\n");return 2;}
    try {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
            std::printf("tier_kern_test: no CUDA card\n");
            return 2;
        }
        run();
    } catch (const std::exception& e) {
        fail(std::string("exception: ") + e.what());
    }
    if (fails) {
        std::printf("tier_kern_test: %d FAILED\n", fails);
        return 1;
    }
    std::printf("tier_kern_test: all passed\n");
    return 0;
}
