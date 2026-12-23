// The pipeline stages on real cards, without a model (ds41 WP5; make FNX_MODEL=nano): what the engine's stages are built
// from, checked where the model cannot be (pair3's two V100-16GB hold neither Nano's weights nor its files):
//   1. the ring: k_nano_ring as a template on the ring's cards (nano_ring.cuh) at NC = NCARD gives byte for byte what the
//      kernel before the template gave (a copy of it below), on random rows of each width the engine sums, T 1..MAXT and
//      a prompt chunk's rows, on NCARD cards;
//   2. the hand-off (pipe.cuh): a toy pipeline of two stages of one card each (1+1: card 0, card 1), every window's
//      rows (a payload of two pieces) through a link of two slots, the windows of two lane groups interleaved as the
//      engine schedules them (PipeSched: stage 0's part at launch, stage 1's when the results are wanted, a "draft" on
//      stage 1 between a group's windows, one graph a stage and slot, each window's hand-off number on the cards). Every
//      window's output equals its layers' arithmetic done on the CPU (fused multiply-adds, bit for bit), and the
//      interleaved groups take less wall time than the same windows one after another (the stages working at once);
//   3. a split send: both cards store their shares of a window's rows in one slot (a flag each), both read all of it.
// Needs NCARD visible cards (the gpu kind: pair3's two). Prints each part's result; exit 0 when all pass.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "../src/nano_ring.cuh"
#include "../src/pipe.cuh"
#include "../src/pipe_sched.hpp"

using namespace fnx;

static int fails = 0;
static void fail(const std::string& m) {
    std::printf("FAIL: %s\n", m.c_str());
    ++fails;
}
static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ---- 1. the ring kernel before the template (nano_ring.cuh at ds41-int2), for the comparison
static __global__ void __launch_bounds__(256) k_ring_old(R3 r, float* x, int width, int stride, int T, const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x, g = r.card, set = tag & 1;
    const int nt = (width + 2) / 3;
    auto lo_of = [&](int k) { return k * nt / NCARD; };
    auto xv = [&](int t, int i) { return i < width ? x[(size_t) t * stride + i] : 0.f; };
    const size_t in_set = (size_t) R3_STEPS * NANO_PFR * NR_CH, ag_set = (size_t) NANO_PFR * NR_NT;
    unsigned long long* in = r.in + set * in_set;
    unsigned long long* nin = r.next_in + set * in_set;
    unsigned long long* ag = r.ag + set * ag_set;
    unsigned long long* nag = r.next_ag + set * ag_set;
    auto slot = [&](unsigned long long* b, int s, int t, int i) { return b + ((size_t) s * NANO_PFR + t) * NR_CH + i; };
    {
        const int lo = lo_of(g), len = lo_of(g + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, j = 3 * (lo + e % len);
            r3_put(slot(nin, 0, t, e % len), xv(t, j), xv(t, j + 1), xv(t, j + 2), tag, r.err);
        }
    }
#pragma unroll
    for (int s = 1; s < R3_STEPS; ++s) {
        const int c = (g + NCARD - s) % NCARD, lo = lo_of(c), len = lo_of(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len, j = 3 * (lo + i);
            const float3 a = r3_take(slot(in, s - 1, t, i), tag, r.err);
            r3_put(slot(nin, s, t, i), a.x + xv(t, j), a.y + xv(t, j + 1), a.z + xv(t, j + 2), tag, r.err);
        }
    }
    {
        const int c = (g + 1) % NCARD, lo = lo_of(c), len = lo_of(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len, j = 3 * (lo + i);
            const float3 a = r3_take(slot(in, R3_STEPS - 1, t, i), tag, r.err);
            const float v0 = a.x + xv(t, j), v1 = a.y + xv(t, j + 1), v2 = a.z + xv(t, j + 2);
            r3_put(ag + (size_t) t * NR_NT + lo + i, v0, v1, v2, tag, r.err);
            r3_put(nag + (size_t) t * NR_NT + lo + i, v0, v1, v2, tag, r.err);
        }
    }
#pragma unroll
    for (int f = 1; f < R3_STEPS; ++f) {
        const int c = (g + NCARD - f + 1) % NCARD, lo = lo_of(c), len = lo_of(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            const float3 v = r3_take(ag + (size_t) t * NR_NT + lo + i, tag, r.err);
            r3_put(nag + (size_t) t * NR_NT + lo + i, v.x, v.y, v.z, tag, r.err);
        }
    }
    for (int e = tid; e < T * nt; e += n) {
        const int t = e / nt, j = 3 * (e % nt);
        const float3 v = r3_take(ag + (size_t) t * NR_NT + e % nt, tag, r.err);
        float* row = x + (size_t) t * stride;
        row[j] = v.x;
        if (j + 1 < width) row[j + 1] = v.y;
        if (j + 2 < width) row[j + 2] = v.z;
    }
}

static void ring_test() {
    struct Card {
        R3 r;
        float* x = nullptr;
        unsigned* tag = nullptr;
        cudaStream_t st = nullptr;
    };
    std::vector<Card> cd(NCARD);
    const int rows_max = 64;   // windows' rows and a few more (the ring's buffers hold a prompt chunk's)
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(c), "set");
        for (int p = 0; p < NCARD; ++p)
            if (p != c) {
                const cudaError_t e = cudaDeviceEnablePeerAccess(p, 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) ck(e, "peer access");
                cudaGetLastError();
            }
        Card& k = cd[(size_t) c];
        k.r.card = c;
        ck(cudaMalloc(&k.r.in, nr_in_words() * 8), "ring in");
        ck(cudaMalloc(&k.r.ag, nr_ag_words() * 8), "ring ag");
        ck(cudaMalloc(&k.r.err, 4), "err");
        ck(cudaMemset(k.r.err, 0, 4), "err");
        ck(cudaMalloc(&k.x, (size_t) rows_max * NANO_BO * 4), "x");
        ck(cudaMalloc(&k.tag, 4), "tag");
        ck(cudaStreamCreateWithFlags(&k.st, cudaStreamNonBlocking), "stream");
    }
    for (int c = 0; c < NCARD; ++c) cd[(size_t) c].r.next_in = cd[(size_t) ((c + 1) % NCARD)].r.in, cd[(size_t) c].r.next_ag = cd[(size_t) ((c + 1) % NCARD)].r.ag;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-4.f, 4.f);
    int cases = 0;
    unsigned tag = 1;
    for (int width : {NANO_BO, N, 7, 3071})
        for (int T : {1, 2, 5, 16, 33, 64}) {
            // every card's rows (its addend), the same for both kernels
            std::vector<std::vector<float>> in((size_t) NCARD, std::vector<float>((size_t) T * NANO_BO));
            for (auto& v : in)
                for (float& f : v) f = u(rng);
            std::vector<std::vector<float>> out[2];
            for (int k = 0; k < 2; ++k) {
                out[k].assign((size_t) NCARD, std::vector<float>((size_t) T * NANO_BO));
                for (int c = 0; c < NCARD; ++c) {   // fresh buffers and a fresh tag: nothing left from the run before
                    Card& d = cd[(size_t) c];
                    ck(cudaSetDevice(c), "set");
                    ck(cudaMemset(d.r.in, 0, nr_in_words() * 8), "zero");
                    ck(cudaMemset(d.r.ag, 0, nr_ag_words() * 8), "zero");
                    ck(cudaMemcpy(d.x, in[(size_t) c].data(), (size_t) T * NANO_BO * 4, cudaMemcpyHostToDevice), "x");
                    ck(cudaMemcpy(d.tag, &tag, 4, cudaMemcpyHostToDevice), "tag");
                    ck(cudaDeviceSynchronize(), "sync");
                }
                for (int c = 0; c < NCARD; ++c) {
                    Card& d = cd[(size_t) c];
                    ck(cudaSetDevice(c), "set");
                    if (k == 0) k_ring_old<<<NR_BLOCKS, 256, 0, d.st>>>(d.r, d.x, width, NANO_BO, T, d.tag, 3);
                    else nano_ring_launch(NCARD, d.r, d.x, width, NANO_BO, T, d.tag, 3, d.st);
                    ck(cudaGetLastError(), "ring launch");
                }
                for (int c = 0; c < NCARD; ++c) {
                    ck(cudaSetDevice(c), "set");
                    ck(cudaStreamSynchronize(cd[(size_t) c].st), "ring sync");
                    ck(cudaMemcpy(out[k][(size_t) c].data(), cd[(size_t) c].x, (size_t) T * NANO_BO * 4, cudaMemcpyDeviceToHost), "out");
                    unsigned err = 0;
                    ck(cudaMemcpy(&err, cd[(size_t) c].r.err, 4, cudaMemcpyDeviceToHost), "err");
                    if (err) fail("ring: width " + std::to_string(width) + ", " + std::to_string(T) + " rows: error bits " + std::to_string(err));
                }
                ++tag;
            }
            for (int c = 0; c < NCARD; ++c) {
                if (std::memcmp(out[0][(size_t) c].data(), out[1][(size_t) c].data(), (size_t) T * NANO_BO * 4))
                    fail("ring: width " + std::to_string(width) + ", " + std::to_string(T) + " rows, card " + std::to_string(c) +
                         ": the template's sum differs from the kernel before it");
                // and it is the sum (fp16 words on the way: within fp16's rounding of the running sums)
                double worst = 0;
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < width; ++i) {
                        double s = 0;
                        for (int q = 0; q < NCARD; ++q) s += in[(size_t) q][(size_t) t * NANO_BO + i];
                        worst = std::max(worst, std::fabs(s - out[1][(size_t) c][(size_t) t * NANO_BO + i]) / (std::fabs(s) + 1.0));
                    }
                if (worst > 0.01) fail("ring: width " + std::to_string(width) + ": card " + std::to_string(c) + " is off the sum by " + std::to_string(worst));
            }
            ++cases;
        }
    std::printf("ring: the template at %d cards gives the kernel before it byte for byte, and the sum: %d cases (widths %d, %d, 7, 3071; 1-64 rows)\n",
                NCARD, cases, NANO_BO, N);
}

// ---- 2. the hand-off and the interleaved schedule, 1+1 on cards 0 and 1
constexpr int TW = 256;            // a toy row: TW floats, then 32 ints (two pieces)
constexpr int TI = 32;
static __global__ void k_toy(float* x, int* v, int T, float a, float b, long long spin) {
    const int n = T * TW;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = __fmaf_rn(x[i], a, b);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * TI; i += gridDim.x * blockDim.x) v[i] += 1;
    if (spin && threadIdx.x == 0) {   // a stage's work: the block holds its SM this long
        const long long t0 = clock64();
        while (clock64() - t0 < spin) {
        }
    }
}
static float layer_a(int l) { return 1.0f + 0.001f * (float) (l + 1); }
static float layer_b(int l) { return 0.01f * (float) (l % 7) - 0.03f; }

struct Toy {
    static constexpr int L0 = 3, L1 = 3;   // layers a stage
    long long spin = 0;
    PipeLink link;
    struct Side {
        int dev = 0;
        cudaStream_t st = nullptr;
        float* x = nullptr;
        int* v = nullptr;
        int* seq = nullptr;
        unsigned *cnt = nullptr, *err = nullptr;
        std::map<std::pair<int, int>, cudaGraphExec_t> g;   // (slot, T)
        cudaEvent_t done[2] = {nullptr, nullptr};            // a slot's part done
    } s0, s1;
    struct SlotHost {
        float *in = nullptr, *out = nullptr;
        int *vin = nullptr, *vout = nullptr;
        int* seq = nullptr;
    } h[2];
    unsigned next_seq = 0;
    PipeRow row(Side& s) {
        PipeRow r;
        r.add(s.x, TW * 4, TW * 4);
        r.add(s.v, TI * 4, TI * 4);
        return r;
    }
    void init() {
        for (Side* s : {&s0, &s1}) {
            s->dev = s == &s0 ? 0 : 1;
            ck(cudaSetDevice(s->dev), "set");
            ck(cudaStreamCreateWithFlags(&s->st, cudaStreamNonBlocking), "stream");
            ck(cudaMalloc(&s->x, (size_t) MAXT * TW * 4), "x");
            ck(cudaMalloc(&s->v, (size_t) MAXT * TI * 4), "v");
            ck(cudaMalloc(&s->seq, 4), "seq");
            ck(cudaMalloc(&s->cnt, 4), "cnt");
            ck(cudaMemset(s->cnt, 0, 4), "cnt");
            ck(cudaMalloc(&s->err, 4), "err");
            ck(cudaMemset(s->err, 0, 4), "err");
            for (cudaEvent_t& e : s->done) ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
        }
        for (SlotHost& x : h) {
            ck(cudaHostAlloc(&x.in, (size_t) MAXT * TW * 4, cudaHostAllocPortable), "pinned");
            ck(cudaHostAlloc(&x.out, (size_t) MAXT * TW * 4, cudaHostAllocPortable), "pinned");
            ck(cudaHostAlloc(&x.vin, (size_t) MAXT * TI * 4, cudaHostAllocPortable), "pinned");
            ck(cudaHostAlloc(&x.vout, (size_t) MAXT * TI * 4, cudaHostAllocPortable), "pinned");
            ck(cudaHostAlloc(&x.seq, 4, cudaHostAllocPortable), "pinned");
        }
        link = pipe_link_alloc(2, MAXT, (TW + TI) * 4, 1, [](void*) {});
    }
    // stage s's graph for slot k and T rows: stage 0 uploads the rows, runs its layers, sends them; stage 1 takes them,
    // runs its layers, downloads them
    cudaGraphExec_t graph(int s, int k, int T) {
        Side& d = s ? s1 : s0;
        auto it = d.g.find({k, T});
        if (it != d.g.end()) return it->second;
        ck(cudaSetDevice(d.dev), "set");
        ck(cudaStreamBeginCapture(d.st, cudaStreamCaptureModeRelaxed), "capture");
        if (s == 0) {
            ck(cudaMemcpyAsync(d.x, h[k].in, (size_t) T * TW * 4, cudaMemcpyHostToDevice, d.st), "in");
            ck(cudaMemcpyAsync(d.v, h[k].vin, (size_t) T * TI * 4, cudaMemcpyHostToDevice, d.st), "vin");
            for (int l = 0; l < L0; ++l) k_toy<<<16, 256, 0, d.st>>>(d.x, d.v, T, layer_a(l), layer_b(l), spin);
            pipe_send(link, k, row(d), 0, T, d.seq, 0, d.cnt, d.st);
        } else {
            pipe_recv(link, k, row(d), T, d.seq, 0, d.err, d.st);
            for (int l = 0; l < L1; ++l) k_toy<<<16, 256, 0, d.st>>>(d.x, d.v, T, layer_a(L0 + l), layer_b(L0 + l), spin);
            ck(cudaMemcpyAsync(h[k].out, d.x, (size_t) T * TW * 4, cudaMemcpyDeviceToHost, d.st), "out");
            ck(cudaMemcpyAsync(h[k].vout, d.v, (size_t) T * TI * 4, cudaMemcpyDeviceToHost, d.st), "vout");
        }
        cudaGraph_t g;
        ck(cudaStreamEndCapture(d.st, &g), "end capture");
        cudaGraphExec_t e;
        ck(cudaGraphInstantiate(&e, g, 0), "instantiate");
        ck(cudaGraphDestroy(g), "destroy");
        d.g[{k, T}] = e;
        return e;
    }
    void part(int s, int k, int T) {
        Side& d = s ? s1 : s0;
        cudaGraphExec_t e = graph(s, k, T);
        ck(cudaSetDevice(d.dev), "set");
        ck(cudaMemcpyAsync(d.seq, h[k].seq, 4, cudaMemcpyHostToDevice, d.st), "seq");
        ck(cudaGraphLaunch(e, d.st), "launch");
        ck(cudaEventRecord(d.done[k], d.st), "event");
    }
};

static void handoff_test() {
    Toy toy;
    toy.init();
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-2.f, 2.f);
    struct Win {
        int T = 0;
        std::vector<float> in;
        std::vector<int> vin;
    };
    // a group's windows: random rows, T 1..MAXT
    auto make = [&](int count) {
        std::vector<Win> v((size_t) count);
        for (Win& w : v) {
            w.T = 1 + (int) (rng() % MAXT);
            w.in.resize((size_t) w.T * TW);
            for (float& f : w.in) f = u(rng);
            w.vin.resize((size_t) w.T * TI);
            for (int& x : w.vin) x = (int) (rng() % 1000);
        }
        return v;
    };
    auto check = [&](const Win& w, int k, const std::string& at) {
        for (int i = 0; i < w.T * TW; ++i) {
            float x = w.in[(size_t) i];
            for (int l = 0; l < Toy::L0 + Toy::L1; ++l) x = std::fmaf(x, layer_a(l), layer_b(l));
            if (std::memcmp(&x, &toy.h[k].out[i], 4)) {
                fail("hand-off: " + at + ": row value " + std::to_string(i) + " is " + std::to_string(toy.h[k].out[i]) + ", not " + std::to_string(x));
                return;
            }
        }
        for (int i = 0; i < w.T * TI; ++i)
            if (toy.h[k].vout[i] != w.vin[(size_t) i] + Toy::L0 + Toy::L1) {
                fail("hand-off: " + at + ": the second piece is off at " + std::to_string(i));
                return;
            }
    };
    // the schedule as the engine runs it: G groups, each window launched on stage 0, its stage 1 part enqueued when its
    // results are wanted (PipeSched::due), a "draft" on stage 1 after it, the group's next window launched then
    auto run = [&](int G, int per, bool interleave, long long draft_spin, const char* name) {
        std::vector<std::vector<Win>> wins((size_t) G);
        for (auto& v : wins) v = make(per);
        PipeSched ps(2, 2);
        std::vector<int> at((size_t) G, 0);
        std::map<unsigned, int> group_of;
        auto launch = [&](int g) {
            const Win& w = wins[(size_t) g][(size_t) at[(size_t) g]];
            const int k = ps.next_slot({g});
            std::memcpy(toy.h[k].in, w.in.data(), w.in.size() * 4);
            std::memcpy(toy.h[k].vin, w.vin.data(), w.vin.size() * 4);
            *toy.h[k].seq = (int) ++toy.next_seq;
            const unsigned id = ps.launch({g});
            group_of[id] = g;
            toy.part(0, k, w.T);
        };
        auto settle = [&](unsigned id) {
            const int g = group_of[id], k = ps.get(id).slot;
            const Win& w = wins[(size_t) g][(size_t) at[(size_t) g]];
            for (const PipeSched::Part& p : ps.due(id)) {
                const PipeSched::Ticket& t = ps.get(p.first);
                toy.part(1, t.slot, wins[(size_t) group_of[p.first]][(size_t) at[(size_t) group_of[p.first]]].T);
            }
            ck(cudaSetDevice(1), "set");
            ck(cudaEventSynchronize(toy.s1.done[k]), "window");
            ps.finished(id);
            check(w, k, std::string(name) + " group " + std::to_string(g) + " window " + std::to_string(at[(size_t) g]));
            ps.committed(id);
            if (draft_spin) {   // the draft layer's call on the later stage, before the next window's part there
                k_toy<<<1, 32, 0, toy.s1.st>>>(toy.s1.x, toy.s1.v, 0, 1.f, 0.f, draft_spin);
                ck(cudaStreamSynchronize(toy.s1.st), "draft");
            }
            ++at[(size_t) g];
        };
        const auto t0 = std::chrono::steady_clock::now();
        if (interleave) {
            for (int g = 0; g < G; ++g) launch(g);
            while (ps.in_flight()) {
                const unsigned id = ps.tickets().front().id;
                const int g = group_of[id];
                settle(id);
                if (at[(size_t) g] < per) launch(g);
            }
        } else {
            for (int i = 0; i < per; ++i)
                for (int g = 0; g < G; ++g) {
                    launch(g);
                    settle(ps.tickets().front().id);
                }
        }
        unsigned err = 0;
        ck(cudaMemcpy(&err, toy.s1.err, 4, cudaMemcpyDeviceToHost), "err");
        if (err) fail(std::string("hand-off: ") + name + ": error bits " + std::to_string(err));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    toy.spin = 0;
    run(2, 200, true, 0, "interleaved");
    run(1, 50, true, 0, "one group");
    // the stages at once: each layer of a stage holds its SMs ~0.5 ms (1.38 GHz clock64); interleaved groups against
    // the same windows one after another
    toy.spin = 700000;
    for (Toy::Side* d : {&toy.s0, &toy.s1}) {   // the graphs again, with the spin
        for (auto& kv : d->g) cudaGraphExecDestroy(kv.second);
        d->g.clear();
    }
    const double inter = run(2, 30, true, 300000, "interleaved, timed");
    const double seq = run(2, 30, false, 300000, "one after another, timed");
    std::printf("hand-off: 1+1 stages on cards 0 and 1, a two-piece payload through two slots: every window's rows as computed "
                "on the CPU; two groups interleaved %.0f ms against %.0f ms one after another (%.2fx)\n", inter, seq, seq / inter);
    if (!(inter < 0.85 * seq)) fail("hand-off: the interleaved groups did not overlap the stages (" + std::to_string(inter) + " ms against " +
                                    std::to_string(seq) + " ms)");
}

// ---- 3. a split send: both cards hold the same rows, each stores its share (its own flag), both read all of them
static void split_test() {
    PipeLink L = pipe_link_alloc(1, MAXT, TW * 4, 2, [](void*) {});
    float *x[2], *y[2];
    unsigned *cnt[2], *err[2];
    cudaStream_t st[2];
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (int c = 0; c < 2; ++c) {
        ck(cudaSetDevice(c), "set");
        ck(cudaMalloc(&x[c], (size_t) MAXT * TW * 4), "x");
        ck(cudaMalloc(&y[c], (size_t) MAXT * TW * 4), "y");
        ck(cudaMalloc(&cnt[c], 4), "cnt");
        ck(cudaMemset(cnt[c], 0, 4), "cnt");
        ck(cudaMalloc(&err[c], 4), "err");
        ck(cudaMemset(err[c], 0, 4), "err");
        ck(cudaStreamCreateWithFlags(&st[c], cudaStreamNonBlocking), "stream");
    }
    int rounds = 0;
    for (unsigned seq = 1; seq <= 40; ++seq) {
        const int T = 1 + (int) (rng() % MAXT);
        std::vector<float> v((size_t) T * TW);
        for (float& f : v) f = u(rng);
        for (int c = 0; c < 2; ++c) {
            ck(cudaSetDevice(c), "set");
            ck(cudaMemcpy(x[c], v.data(), v.size() * 4, cudaMemcpyHostToDevice), "x");
            ck(cudaMemset(y[c], 0, (size_t) MAXT * TW * 4), "y");
        }
        for (int c = 0; c < 2; ++c) {
            ck(cudaSetDevice(c), "set");
            PipeRow src, dst;
            src.add(x[c], TW * 4, TW * 4);
            dst.add(y[c], TW * 4, TW * 4);
            pipe_send(L, 0, src, c, T, nullptr, seq, cnt[c], st[c]);
            pipe_recv(L, 0, dst, T, nullptr, seq, err[c], st[c]);
        }
        for (int c = 0; c < 2; ++c) {
            ck(cudaSetDevice(c), "set");
            ck(cudaStreamSynchronize(st[c]), "split sync");
            std::vector<float> got((size_t) T * TW);
            ck(cudaMemcpy(got.data(), y[c], got.size() * 4, cudaMemcpyDeviceToHost), "y");
            unsigned e = 0;
            ck(cudaMemcpy(&e, err[c], 4, cudaMemcpyDeviceToHost), "err");
            if (e || std::memcmp(got.data(), v.data(), v.size() * 4))
                fail("split send: round " + std::to_string(seq) + " (" + std::to_string(T) + " rows), card " + std::to_string(c) + ": not the rows sent");
        }
        ++rounds;
    }
    std::printf("split send: two cards' shares of a window's rows in one slot, each with its own flag, read back whole by both: %d rounds\n", rounds);
}

int main() {
    int n = 0;
    ck(cudaGetDeviceCount(&n), "cudaGetDeviceCount");
    if (n < NCARD || NCARD < 2) {
        std::printf("FAIL: pipe_gpu_test needs %d cards (FNX_NCARD, at least 2), sees %d\n", NCARD, n);
        return 1;
    }
    ring_test();
    handoff_test();
    split_test();
    if (fails) {
        std::printf("pipe_gpu_test: %d failures\n", fails);
        return 1;
    }
    std::printf("pipe_gpu_test: ok\n");
    return 0;
}
