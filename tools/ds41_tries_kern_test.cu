// FNX_DS41_NORM_PLANE, _HALF_TURN and _THREE_LOOKS (src/ds41_tries.hpp) against the kernels they stand in for, without a model: every byte (check), then times by turns (time). The first two on the
// first card, the sums on a stage's four when so many are visible. The kernels' own source is part of this program, so that each can be launched alone, compiled as the engine's object is.
#include "../src/ds41_kernels.cu"
#include "../src/ds41_ring.cuh"
#include "ds41_tries_test.hpp"
#include <memory>

using namespace tries;
using namespace fnx;
namespace K = fnx::ds41;
namespace {
void with(unsigned bits, bool on) { K::set_tries(on ? bits : 0); }

// ---- the boundary
struct Boundary {
    static constexpr int ROWS = K::TMAX;
    Buf<float> fn{normals(size_t(K::HC_MIX) * D, .02f)}, scale{std::vector<float>{1.1f, .9f, 1.3f}}, base{normals(K::HC_MIX, .5f)}, norm{normals(N, .2f)}, scratch{K::hc_scratch_floats(ROWS)}, y{normals(size_t(ROWS) * N)};
    Buf<unsigned> err{1};
    explicit Boundary(int cap = 0) { K::hc_prepare(scratch.p, cap); }
    void run(Buf<float>& R, Buf<float>& mix, Buf<float>& x, Buf<char>& q, Buf<int8_t>& tq, Buf<float>& td, int T, bool mixing, bool small, cudaStream_t st) {
        K::HcMix m;
        if (mixing) m = {fn.p, scale.p, base.p, small};
        K::hc_boundary(R.p, mix.p, {y.p, N}, m, {norm.p, x.p, q.p, tq.p, td.p}, nullptr, scratch.p, err.p, T, 1e-5f, 1e-8f, st, small);
    }
};
void boundary_bytes(cudaStream_t st) {
    for (const int cap : {0, K::HC_APART}) {
        Boundary b(cap);
        for (const bool small : {true, false})
            for (const bool mixing : {true, false})
                for (const int T : {1, 2, 3, 5, 8, 12, 16, 64}) {
                    const auto R = normals(size_t(T) * D), mix = normals(size_t(T) * K::HC_MIX, .3f);
                    Buf<float> R0(R), R1(R), m0(mix), m1(mix), x0(size_t(T) * N), x1(x0.n), d0(size_t(T) * N / 32), d1(d0.n);
                    Buf<char> q0(size_t(T) * K::Q8_ROW), q1(q0.n);
                    Buf<int8_t> t0(size_t(T) * N), t1(t0.n);
                    for (int again = 0; again < 3; ++again) {   // (one behind the other: the read takes the numbers that the boundary before made)
                        with(0, false), b.run(R0, m0, x0, q0, t0, d0, T, mixing, small, st);
                        with(K::TRY_NORM_PLANE, true), b.run(R1, m1, x1, q1, t1, d1, T, mixing, small, st), with(0, false);
                        const std::string at = std::string("a boundary") + (cap ? " in two launches" : "") + (small ? ", small" : "") + (mixing ? "" : ", a read alone") + ", T=" + std::to_string(T) + ": ";
                        same(R0, R1, at + "streams"), same(m0, m1, at + "mixing numbers"), same(x0, x1, at + "the row"), same(q0, q1, at + "its q8_1 blocks"), same(t0, t1, at + "codes"), same(d0, d1, at + "scales");
                    }
                }
        // no room is written past the scratch, however it lies: the last words of a buffer of its own size, from every place that a stream's 8-byte pieces can start at
        for (const int off : {0, 2, 4, 6}) {
            Buf<float> room(K::hc_scratch_floats(K::TMAX) + 64);
            std::vector<float> mark(room.n, 7.f);
            room.put(mark);
            K::hc_prepare(room.p + off, cap);
            const auto R = normals(size_t(K::TMAX) * D), mix = normals(size_t(K::TMAX) * K::HC_MIX, .3f);
            Buf<float> Rs(R), m(mix), x(size_t(K::TMAX) * N);
            with(K::TRY_NORM_PLANE, true), K::hc_boundary(Rs.p, m.p, {b.y.p, N}, {b.fn.p, b.scale.p, b.base.p}, {b.norm.p, x.p}, nullptr, room.p + off, b.err.p, K::TMAX, 1e-5f, 1e-8f, st), with(0, false);
            const auto v = room.get();
            ++checks;
            for (size_t i = off + K::hc_scratch_floats(K::TMAX); i < v.size(); ++i) if (v[i] != 7.f) throw std::runtime_error("a boundary wrote past its scratch");
        }
        if (b.err.get()[0]) throw std::runtime_error("a boundary's error bits");
    }
}

// ---- the experts
struct Experts {
    static constexpr int COUNT = 48, ROWS = 16;
    int ffs, nb;
    size_t gu_blocks, dn_blocks;
    Buf<uint8_t> gu, dn;
    Buf<int8_t> sgq, sdq;
    Buf<uint16_t> sgd, sdd;
    Buf<int8_t> xq{size_t(ROWS) * N};
    Buf<float> xd{size_t(ROWS) * N / 32}, topw{size_t(ROWS) * TOPK};
    Buf<float> guf, part, shgu, shout;
    Buf<int4> h, shh;
    Buf<Job> jobs{size_t(ROWS) * TOPK};
    Buf<int> njobs{1};
    int cap = 0, T = 0, distinct = 0;
    static std::vector<uint8_t> planes(int n, size_t blocks) {   // codes, then scales, an expert
        auto v = any_bytes<uint8_t>(size_t(n) * blocks * 17);
        for (int e = 0; e < n; ++e) for (size_t i = 0; i < blocks; ++i) v[size_t(e) * blocks * 17 + blocks * 16 + i] = uint8_t(118 + rng() % 6);
        return v;
    }
    static std::vector<uint16_t> halves(size_t n) { std::vector<uint16_t> v(n); for (auto& x : v) x = uint16_t(0x1400 + rng() % 0x800); return v; }
    explicit Experts(int blocks) : ffs(32 * blocks), nb(blocks), gu_blocks(size_t(2) * ffs * (N / 32)), dn_blocks(size_t(N) * nb), gu(planes(COUNT, gu_blocks)), dn(planes(COUNT, dn_blocks)),
        sgq(any_bytes<int8_t>(size_t(2) * ffs * N)), sdq(any_bytes<int8_t>(size_t(N) * ffs)), sgd(halves(sgq.n / 32)), sdd(halves(sdq.n / 32)),
        guf(size_t(ROWS) * TOPK * 2 * ffs), part(size_t(ROWS) * TOPK * N), shgu(size_t(ROWS) * 2 * ffs), shout(size_t(ROWS) * N), h(size_t(ROWS) * TOPK * (2 * nb + nb)), shh(size_t(ROWS) * 3 * nb) {}
    // T rows of six different experts each; from: they pick among so many (few: rows meet in one expert)
    void rows(int rows_, int among, cudaStream_t st) {
        T = rows_, cap = K::route_jobs_cap(T);
        std::vector<float> x = normals(size_t(T) * N), w(topw.n);
        for (int i = 0; i < 32 * T; ++i) x[size_t(i) + 64] = 0.f;   // blocks of zeros
        for (auto& v : w) v = .05f + float(rng() % 1000) / 2000.f;
        Buf<float> X(x);
        topw.put(w), K::quantize_rows(X.p, N, N, nullptr, xq.p, xd.p, T, st), ck(cudaStreamSynchronize(st));
        std::vector<Job> v;
        std::vector<int> at(COUNT, -1);
        for (int t = 0; t < T; ++t) {
            std::vector<int> mine;
            while (int(mine.size()) < TOPK) { const int e = int(rng() % unsigned(among)); if (std::find(mine.begin(), mine.end(), e) == mine.end()) mine.push_back(e); }
            for (int k = 0; k < TOPK; ++k) {
                int& j = at[size_t(mine[size_t(k)])];
                if (j < 0 || v[size_t(j)].n == K::JOB_ROWS) j = int(v.size()), v.push_back(Job{}), v.back().w = mine[size_t(k)];
                Job& job = v[size_t(j)];
                job.y[job.n] = t, job.out[job.n++] = t * TOPK + k;
            }
        }
        distinct = int(v.size());
        njobs.put({distinct});
        v.resize(size_t(cap), Job{});
        jobs.put(v);
        K::MxsArgs g = args();
        const dim3 grid(2 * ffs / K::GU_ROWS, cap);
        K::k_mxs_gu<8, true><<<grid, K::GU_THREADS, 0, st>>>(g), K::k_mxs_h<<<dim3(K::MXS_H_BLOCKS, cap), 256, 0, st>>>(g);
        ck(cudaGetLastError()), ck(cudaStreamSynchronize(st));
    }
    K::MxsArgs args() {
        int8_t* hq = reinterpret_cast<int8_t*>(h.p);
        K::MxsArgs a{gu.p, gu_blocks * 17, nullptr, ffs, jobs.p, njobs.p, xq.p, xd.p, guf.p, topw.p, 10.f, hq, reinterpret_cast<float*>(hq + size_t(T) * TOPK * ffs), part.p, N};
        a.once = true;
        return a;
    }
    template <int CAP, bool TURN> void down_as(cudaStream_t st) {
        K::MxsArgs d = args();
        d.p = dn.p, d.stride = dn_blocks * 17;
        const int gs = nb <= 8 ? 8 : nb <= 16 ? 16 : 32, rpb = cap >= 24 ? 128 : cap >= 8 ? 64 : 32;   // (experts_split's)
        K::k_mxs_down<CAP, true, TURN><<<dim3(N / rpb, cap), K::DN_THREADS, K::mxs_down_smem(std::min(T, K::JOB_ROWS), nb), st>>>(d, gs, rpb);
    }
    template <bool TURN> void down(cudaStream_t st) {
        switch (K::mxs_cap(T)) {
            case 1: down_as<1, TURN>(st); break;
            case 2: down_as<2, TURN>(st); break;
            case 4: down_as<4, TURN>(st); break;
            default: down_as<8, TURN>(st);
        }
    }
    void shared(cudaStream_t st) {
        K::shared_expert({sgq.p, sgd.p, nullptr}, {sdq.p, sdd.p, nullptr}, ffs, xq.p, 10.f, shgu.p, shh.p, shout.p, N, T, st, true, xq.p, xd.p, true);
    }
    template <bool TURN> void shared_down(cudaStream_t st) {   // (shared_expert's launch, its last)
        const int gs = nb <= 8 ? 8 : nb <= 16 ? 16 : 32, n = (T + K::JOB_ROWS - 1) / K::JOB_ROWS;
        const int8_t* hq = reinterpret_cast<const int8_t*>(shh.p);
        K::shared_down<TURN>({sdq.p, sdd.p, nullptr}, ffs, hq, reinterpret_cast<const float*>(hq + size_t(T) * ffs), shout.p, N, T, gs, 32, true, dim3(N / 32, n),
                             size_t(std::min(T, K::JOB_ROWS)) * nb * (2 * sizeof(int4) + sizeof(float)), st);
    }
};
void expert_bytes(cudaStream_t st) {
    for (const int nb : {7, 10, 12, 19, 26, 29, 32, 36}) {
        Experts e(nb);
        for (const int T : {1, 2, 3, 4, 6, 8, 11, 16})
            for (const int among : {6, 9, Experts::COUNT}) {
                e.rows(T, among, st);
                const std::string at = std::to_string(nb) + " blocks, T=" + std::to_string(T) + " among " + std::to_string(among) + ": ";
                e.part.zero(), e.down<false>(st);
                const auto was = e.part.get();
                e.part.zero(), e.down<true>(st);
                same(was, e.part.get(), at + "the experts' down products");
                with(0, false), e.shout.zero(), e.shared(st);
                const auto s = e.shout.get();
                with(K::TRY_HALF_TURN, true), e.shout.zero(), e.shared(st), with(0, false);
                same(s, e.shout.get(), at + "the shared expert");
            }
    }
}

// ---- the sum between four cards
__global__ void k_late(unsigned us) {   // a card that is behind the others
    const long long t0 = clock64();
    while (clock64() - t0 < 1400ll * us) __nanosleep(256);
}
struct Stage {
    static constexpr int CARDS = 4, ROWS = 16;
    struct Card {
        K::StageRing ring;
        Buf<unsigned long long> in{K::ring_in_words(CARDS, ROWS)}, ag{K::ring_ag_words(ROWS)}, turns{2 * K::TURN_PEERS};
        Buf<unsigned> err{1}, tag{1}, gmask{size_t(ROWS)};
        Buf<float> x{size_t(ROWS) * N}, part{size_t(ROWS) * TOPK * N}, sh{size_t(ROWS) * N};
        Other other;
        cudaStream_t st = nullptr;
        Card() { ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); }
    };
    std::vector<std::unique_ptr<Card>> c;
    unsigned tag = 100;
    template <class F> void each(F f) { for (int k = 0; k < CARDS; ++k) ck(cudaSetDevice(k)), f(*c[size_t(k)], k); }
    Stage() {
        for (int k = 0; k < CARDS; ++k) {
            ck(cudaSetDevice(k));
            for (int p = 0; p < CARDS; ++p) if (p != k) { const auto e = cudaDeviceEnablePeerAccess(p, 0); if (e != cudaErrorPeerAccessAlreadyEnabled) ck(e); cudaGetLastError(); }
            c.push_back(std::make_unique<Card>());
        }
        each([&](Card& a, int k) {
            K::StageRing& r = a.ring;
            r.card = k, r.count = CARDS, r.pitch = ROWS, r.mode = K::RING_PAIRS, r.apart = true, r.in = a.in.p, r.ag = a.ag.p, r.err = a.err.p, r.turns.in = a.turns.p;
            r.next_in = c[size_t((k + 1) % CARDS)]->in.p, r.next_ag = c[size_t((k + 1) % CARDS)]->ag.p;
            for (int p = 0; p < CARDS; ++p) r.peer_in[p] = c[size_t(p)]->in.p, r.peer_ag[p] = c[size_t(p)]->ag.p, r.turns.peer[p] = c[size_t(p)]->turns.p;
        });
    }
    ~Stage() { each([](Card& a, int) { cudaStreamDestroy(a.st); }); each([&](Card&, int k) { c[size_t(k)].reset(); }); }
    void next_tag() { ++tag; each([&](Card& a, int) { a.tag.put({tag}); }); }
    void wait() { each([](Card& a, int) { ck(cudaStreamSynchronize(a.st)); }); }
};
void sum_bytes() {
    Stage s;
    constexpr int CALLS = 6;
    std::vector<std::vector<float>> from;
    for (int k = 0; k < Stage::CARDS; ++k) from.push_back(normals(size_t(Stage::ROWS) * N, k == 2 ? 30.f : 1.f));
    s.each([&](Stage::Card& a, int) {
        std::vector<unsigned> m(Stage::ROWS);
        for (auto& v : m) v = unsigned(rng() % 64);
        a.part.put(normals(a.part.n)), a.sh.put(normals(a.sh.n)), a.gmask.put(m);
    });
    for (int again = 0; again < 10; ++again)
        for (const int T : {1, 2, 3, 4, 6, 8, 11, 12, 16})
            for (const bool parts : {false, true}) {
                std::vector<std::vector<float>> got[2];
                for (const bool fresh : {false, true}) {
                    with(K::TRY_THREE_LOOKS, fresh);
                    s.each([&](Stage::Card& a, int k) { a.x.put(from[size_t(k)]); if (again % 4 == 3) K::ring_clear(a.ring); });
                    if (again % 4 == 3 && again > 4) s.tag = 100;   // the tags begin again, the words cleared
                    s.next_tag();
                    s.each([&](Stage::Card& a, int k) {
                        const K::Combine f{a.part.p, N, a.gmask.p, a.sh.p, N};
                        for (int call = 0; call < CALLS; ++call) {
                            if (again % 5 && (call + k + again) % 4 == 0) k_late<<<1, 1, 0, a.st>>>(again % 5 == 1 ? 20 : 300 * (k + 1));   // words of one card there before another's, and none yet
                            K::stage_sum(a.ring, a.x.p, T, a.tag.p, call, a.st, parts && call % 2 ? &f : nullptr);
                        }
                    });
                    s.wait();
                    s.each([&](Stage::Card& a, int) {
                        got[fresh].push_back(a.x.get());
                        if (a.err.get()[0]) throw std::runtime_error("a sum's error bits " + std::to_string(a.err.get()[0]));
                        for (const auto w : a.in.get()) if (w) throw std::runtime_error("a sum left a word that nobody cleared");
                    });
                }
                with(0, false);
                for (int k = 0; k < Stage::CARDS; ++k) same(got[0][size_t(k)], got[1][size_t(k)], "sums of T=" + std::to_string(T) + (parts ? " with the experts' parts" : "") + ", card " + std::to_string(k));
            }
    // one card never comes: the others flag it once, after ten seconds, and nobody waits again
    s.next_tag(), with(K::TRY_THREE_LOOKS, true);
    s.each([&](Stage::Card& a, int k) { K::ring_clear(a.ring); if (k + 1 < Stage::CARDS) for (int call = 0; call < 20; ++call) K::stage_sum(a.ring, a.x.p, 6, a.tag.p, call, a.st); });
    s.wait(), with(0, false);
    s.each([&](Stage::Card& a, int k) { ++checks; if (k + 1 < Stage::CARDS && !(a.err.get()[0] & 1u)) throw std::runtime_error("a card that never came was not noticed"); });
}
// Attention's last projection and the sum behind it, for one card: 5,120 rows of Q8_0 over 2,048 columns (a card's two groups of eight heads), as output_projections and layer_attention_merged launch them
struct LastProjection {
    static constexpr int COLS = 2048;
    Buf<int8_t> q{any_bytes<int8_t>(size_t(N) * COLS)}, xq{any_bytes<int8_t>(size_t(Stage::ROWS) * COLS)};
    Buf<uint16_t> d{Experts::halves(size_t(N) * COLS / 32)};
    Buf<float> xd;
    static std::vector<float> scales() { auto v = normals(size_t(Stage::ROWS) * COLS / 32, .01f); for (auto& x : v) x = std::fabs(x); return v; }
    LastProjection() : xd(scales()) {}
    void run(Stage::Card& a, int T, int call, bool early, int per_warp) {
        const K::DenseSeg seg{{q.p, d.p, nullptr}, xq.p, xd.p, a.x.p, N, COLS, COLS, N};
        if (early) K::dense_rows_send(seg, T, K::sum_slots(a.ring, call), a.st, true, per_warp);
        else K::dense_rows(&seg, 1, T, a.st, per_warp, true, true, true);
        K::stage_sum(a.ring, a.x.p, T, a.tag.p, call, a.st, nullptr, early);
    }
};
void early_bytes() {
    Stage s;
    std::vector<std::unique_ptr<LastProjection>> w;
    s.each([&](Stage::Card&, int) { w.push_back(std::make_unique<LastProjection>()); });
    constexpr int CALLS = 6;   // attention's sums with a projection before them, the FFN's between them: as in a window's layers
    std::vector<std::vector<float>> ffn;
    for (int k = 0; k < Stage::CARDS; ++k) ffn.push_back(normals(size_t(Stage::ROWS) * N));
    for (int again = 0; again < 6; ++again)
        for (const int T : {1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 16})
            for (const int per_warp : {0, 2, 4}) {
                std::vector<std::vector<float>> got[2];
                for (const bool early : {false, true}) {
                    s.next_tag();
                    std::vector<std::unique_ptr<Buf<float>>> kept, in;
                    s.each([&](Stage::Card&, int k) { kept.push_back(std::make_unique<Buf<float>>(size_t(CALLS) * T * N)), in.push_back(std::make_unique<Buf<float>>(ffn[size_t(k)])); });
                    s.each([&](Stage::Card& a, int k) {
                        for (int call = 0; call < CALLS; ++call) {
                            if (again && (call + k + again) % 4 == 0) k_late<<<1, 1, 0, a.st>>>(again % 2 ? 20 : 250 * (k + 1));
                            if (call % 2) ck(cudaMemcpyAsync(a.x.p, in[size_t(k)]->p, size_t(T) * N * 4, cudaMemcpyDeviceToDevice, a.st)), K::stage_sum(a.ring, a.x.p, T, a.tag.p, call, a.st);
                            else w[size_t(k)]->run(a, T, call, early, per_warp);
                            ck(cudaMemcpyAsync(kept[size_t(k)]->p + size_t(call) * T * N, a.x.p, size_t(T) * N * 4, cudaMemcpyDeviceToDevice, a.st));
                        }
                    });
                    s.wait();
                    s.each([&](Stage::Card& a, int k) {
                        got[early].push_back(kept[size_t(k)]->get());
                        if (a.err.get()[0]) throw std::runtime_error("a projection that sends: error bits " + std::to_string(a.err.get()[0]));
                        for (const auto x : a.in.get()) if (x) throw std::runtime_error("a projection that sends: a word that nobody cleared");
                    });
                    s.each([&](Stage::Card&, int k) { kept[size_t(k)].reset(), in[size_t(k)].reset(); });
                }
                for (int k = 0; k < Stage::CARDS; ++k) {
                    same(got[0][size_t(k)], got[1][size_t(k)], "the projection and its sum, T=" + std::to_string(T) + ", " + std::to_string(per_warp) + " rows a warp, card " + std::to_string(k));
                    if (std::none_of(got[0][size_t(k)].begin(), got[0][size_t(k)].begin() + N, [](float v) { return v != 0.f; })) throw std::runtime_error("a projection of zeros shows nothing");
                }
            }
    s.each([&](Stage::Card&, int k) { w[size_t(k)].reset(); });
}
// us of `body(card, k, call, fresh)`, today's and the new way: the slowest of the four cards; what: the setting. launches: of it in a check through 40 layers
template <class F> void on_four(Stage& s, const std::string& what, const std::string& name, int T, int launches, F body) {
    constexpr int CALLS = 40, REPS = 3;
    for (const bool alone : {false, true}) {
        std::vector<cudaGraphExec_t> x[3];
        for (int w = 0; w < 3; ++w)
            if (w || !alone) s.each([&](Stage::Card& a, int k) {
                cudaGraph_t g;
                cudaGraphExec_t e;
                ck(cudaStreamBeginCapture(a.st, cudaStreamCaptureModeThreadLocal));
                for (int call = 0; call < CALLS; ++call) { if (!alone) a.other(a.st); if (w) body(a, k, call, w == 2); }
                ck(cudaGetLastError()), ck(cudaStreamEndCapture(a.st, &g)), ck(cudaGraphInstantiate(&e, g, 0)), ck(cudaGraphDestroy(g)), x[w].push_back(e);
            });
        const auto us = [&](int w) {
            std::vector<double> took;
            for (int r = 0; r < REPS; ++r) {
                s.next_tag();
                cudaEvent_t e0[Stage::CARDS], e1[Stage::CARDS];
                s.each([&](Stage::Card&, int k) { ck(cudaEventCreate(&e0[k])), ck(cudaEventCreate(&e1[k])); });
                s.each([&](Stage::Card& a, int k) { ck(cudaEventRecord(e0[k], a.st)), ck(cudaGraphLaunch(x[w][size_t(k)], a.st)), ck(cudaEventRecord(e1[k], a.st)); });
                double most = 0;
                s.each([&](Stage::Card&, int k) { float ms; ck(cudaEventSynchronize(e1[k])), ck(cudaEventElapsedTime(&ms, e0[k], e1[k])), most = std::max(most, 1000. * ms / CALLS), cudaEventDestroy(e0[k]), cudaEventDestroy(e1[k]); });
                took.push_back(most);
            }
            std::sort(took.begin(), took.end());
            return took[REPS / 2];
        };
        for (int w = 0; w < 3; ++w) if (!x[w].empty()) (void) us(w);   // (thrown away)
        const double base = alone ? 0 : us(0);
        const auto t = by_turns([&] { return us(1); }, [&] { return us(2); });
        if (!alone) { Pair all; all.add({t.today - base, t.fresh - base}, launches), a_check(what.c_str(), T, all); }
        std::printf("  %s, T=%-2d %-18s %7.2f -> %7.2f us (%+6.2f, %+5.1f%%, apart %.2f)\n", name.c_str(), T, alone ? "in a loop" : "behind other code", t.today - base, t.fresh - base, t.fresh - t.today, 100 * (t.fresh - t.today) / (t.today - base), t.apart);
        std::fflush(stdout);
        for (auto& v : x) for (auto e : v) cudaGraphExecDestroy(e);
    }
}
void early_times() {
    Stage s;
    std::vector<std::unique_ptr<LastProjection>> w;
    s.each([&](Stage::Card&, int) { w.push_back(std::make_unique<LastProjection>()); });
    std::puts("FNX_DS41_SEND_EARLY, the slowest of four cards");
    for (const int T : {3, 4, 6, 8, 12, 16})
        on_four(s, "SEND_EARLY", "the last projection and its sum", T, 40, [&](Stage::Card& a, int k, int call, bool early) { w[size_t(k)]->run(a, T, call, early, 0); });
    s.each([&](Stage::Card&, int k) { w[size_t(k)].reset(); });
    s.each([](Stage::Card& a, int) { if (a.err.get()[0]) throw std::runtime_error("a sum's error bits"); });
}
void sum_times() {
    Stage s;
    constexpr int CALLS = 40, REPS = 3;
    s.each([](Stage::Card& a, int) { a.x.zero(); });
    std::puts("FNX_DS41_THREE_LOOKS, the slowest of four cards");
    for (const int T : {1, 2, 4, 8, 12})
        for (const bool alone : {false, true}) {
            // (recorded one by one, launched on all cards together: a graph of sums cannot run on one card alone, so nothing is thrown away here but below)
            const auto record = [&](std::vector<std::unique_ptr<cudaGraphExec_t>>& to, int what) {
                s.each([&](Stage::Card& a, int) {
                    cudaGraph_t g;
                    auto x = std::make_unique<cudaGraphExec_t>();
                    with(K::TRY_THREE_LOOKS, what == 2);
                    ck(cudaStreamBeginCapture(a.st, cudaStreamCaptureModeThreadLocal));
                    for (int call = 0; call < CALLS; ++call) { if (!alone) a.other(a.st); if (what) K::stage_sum(a.ring, a.x.p, T, a.tag.p, call, a.st); }
                    ck(cudaGetLastError()), ck(cudaStreamEndCapture(a.st, &g)), ck(cudaGraphInstantiate(x.get(), g, 0)), ck(cudaGraphDestroy(g));
                    with(0, false), to.push_back(std::move(x));
                });
            };
            std::vector<std::unique_ptr<cudaGraphExec_t>> x[3];
            for (int w = 0; w < 3; ++w) if (w || !alone) record(x[w], w);
            const auto us = [&](int w) {
                std::vector<double> took;
                for (int r = 0; r < REPS; ++r) {
                    s.next_tag();
                    std::vector<cudaEvent_t> e0(Stage::CARDS), e1(Stage::CARDS);
                    s.each([&](Stage::Card&, int k) { ck(cudaEventCreate(&e0[size_t(k)])), ck(cudaEventCreate(&e1[size_t(k)])); });
                    s.each([&](Stage::Card& a, int k) { ck(cudaEventRecord(e0[size_t(k)], a.st)), ck(cudaGraphLaunch(*x[w][size_t(k)], a.st)), ck(cudaEventRecord(e1[size_t(k)], a.st)); });
                    double most = 0;
                    s.each([&](Stage::Card&, int k) { float ms; ck(cudaEventSynchronize(e1[size_t(k)])), ck(cudaEventElapsedTime(&ms, e0[size_t(k)], e1[size_t(k)])), most = std::max(most, 1000. * ms / CALLS), cudaEventDestroy(e0[size_t(k)]), cudaEventDestroy(e1[size_t(k)]); });
                    took.push_back(most);
                }
                std::sort(took.begin(), took.end());
                return took[REPS / 2];
            };
            for (int w = 0; w < 3; ++w) if (!x[w].empty()) (void) us(w);   // (thrown away)
            const double base = alone ? 0 : us(0);
            const auto t = by_turns([&] { return us(1); }, [&] { return us(2); });
            if (!alone) { Pair all; all.add({t.today - base, t.fresh - base}, 80), a_check("THREE_LOOKS", T, all); }
            std::printf("  a sum, T=%-2d %-18s %7.2f -> %7.2f us (%+6.2f, %+5.1f%%, apart %.2f)\n", T, alone ? "in a loop" : "behind other code", t.today - base, t.fresh - base, t.fresh - t.today, 100 * (t.fresh - t.today) / (t.today - base), t.apart);
            std::fflush(stdout);
            s.each([&](Stage::Card&, int k) { for (auto& v : x) if (!v.empty()) cudaGraphExecDestroy(*v[size_t(k)]); });
        }
    s.each([](Stage::Card& a, int) { if (a.err.get()[0]) throw std::runtime_error("a sum's error bits"); });
}

void times(cudaStream_t st) {
    Other other;
    std::puts("FNX_DS41_NORM_PLANE");
    {
        Boundary b;
        Buf<float> R(normals(size_t(Boundary::ROWS) * D)), mix(normals(size_t(Boundary::ROWS) * K::HC_MIX, .3f)), x(size_t(Boundary::ROWS) * N), d(size_t(Boundary::ROWS) * N / 32);
        Buf<char> q(size_t(Boundary::ROWS) * K::Q8_ROW);
        Buf<int8_t> t(size_t(Boundary::ROWS) * N);
        for (const bool small : {true, false})
            for (const int T : {1, 2, 4, 8, 12, 64}) {
                if (small == (T == 64)) continue;   // (the bulk read's: 64 rows at a time)
                const Pair one = compare(st, other, small ? "a boundary" : "a boundary of a bulk read", T, [&](bool fresh) { with(K::TRY_NORM_PLANE, fresh), b.run(R, mix, x, q, t, d, T, true, small, st), with(0, false); });
                Pair all;   // (two a layer; up to two rows they are made by the four cards together, FNX_DS41_SHARE)
                all.add(one, 80);
                if (small) a_check("NORM_PLANE", T, all);
            }
    }
    std::puts("FNX_DS41_HALF_TURN");
    for (const int nb : {26, 10, 19, 29, 12}) {   // the cards' slices
        Experts e(nb);
        for (const int T : {1, 2, 4, 8, 12}) {
            if (nb != 26 && nb != 10 && T != 8 && T != 1) continue;
            e.rows(T, Experts::COUNT, st);
            with(0, false), e.shared(st), ck(cudaStreamSynchronize(st));
            Pair all;
            all.add(compare(st, other, "down, " + std::to_string(nb) + " blocks, " + std::to_string(e.distinct) + " experts", T, [&](bool fresh) { fresh ? e.down<true>(st) : e.down<false>(st); }), 40);
            a_check(("HALF_TURN " + std::to_string(nb)).c_str(), T, all);
            if (nb == 26 || nb == 10) compare(st, other, "  the shared one's", T, [&](bool fresh) { fresh ? e.shared_down<true>(st) : e.shared_down<false>(st); });
        }
    }
    // two rows a warp for the narrow projections at 9 to 12 rows (measured before at eleven, serve/ds41's dense part: slower): new is two, today four
    std::puts("two rows a warp where today has four");
    {
        constexpr int ROWS = 12;
        const auto matrix = [](size_t values, Buf<int8_t>& q, Buf<uint16_t>& d) { q.put(any_bytes<int8_t>(values)), d.put(Experts::halves(values / 32)); };
        Buf<int8_t> q0(size_t(1792) * N), q1(size_t(2048) * 4096), xq(any_bytes<int8_t>(size_t(ROWS) * 8192));
        Buf<uint16_t> d0(q0.n / 32), d1(q1.n / 32);
        Buf<float> xd(std::vector<float>(size_t(ROWS) * 256, .01f)), y(size_t(ROWS) * 2048);
        matrix(q0.n, q0, d0), matrix(q1.n, q1, d1);
        for (const int T : {9, 12}) {
            const K::DenseSeg in[2] = {{{q0.p, d0.p, nullptr}, xq.p, xd.p, y.p, 1280, N, N, 2048}, {{q0.p + size_t(1280) * N, d0.p + size_t(1280) * N / 32, nullptr}, xq.p, xd.p, y.p + 1280, 512, N, N, 2048}};
            const K::DenseSeg out[2] = {{{q1.p, d1.p, nullptr}, xq.p, xd.p, y.p, 1024, 4096, 8192, 2048}, {{q1.p + size_t(1024) * 4096, d1.p + size_t(1024) * 128, nullptr}, xq.p + 4096, xd.p + 128, y.p + 1024, 1024, 4096, 8192, 2048}};
            compare(st, other, "projections of a layer's input", T, [&](bool fresh) { K::dense_rows(in, 2, T, st, fresh ? 2 : 4, true, true, true); });
            compare(st, other, "projections of the outputs", T, [&](bool fresh) { K::dense_rows(out, 2, T, st, fresh ? 2 : 4, true, true, true); });
        }
    }
}
}  // namespace
int main(int argc, char** argv) {
    try {
        const std::string what = argc > 1 ? argv[1] : "check";
        if (argc > 2 || (what != "check" && what != "time" && what != "early-check" && what != "early-time")) throw std::runtime_error("usage: ds41_tries_kern_test [check|time|early-check|early-time]");
        int cards = 0;
        ck(cudaGetDeviceCount(&cards));
        cudaStream_t st;
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        Parts part;
        if (what == "early-check" || what == "early-time") {   // (B9 alone)
            if (cards != 4) throw std::runtime_error("four cards");
            if (what == "early-check") part("a projection that sends", [&] { early_bytes(); });
            else part("times of a projection that sends", [&] { early_times(); });
        } else if (what == "check") {
            part("boundaries", [&] { boundary_bytes(st); });
            part("experts", [&] { expert_bytes(st); });
            if (cards == 4) part("a projection that sends", [&] { early_bytes(); }), part("sums of four cards", [&] { sum_bytes(); });
        } else {
            part("times", [&] { times(st); });
            if (cards == 4) part("times of a projection that sends", [&] { early_times(); }), part("times of four cards", [&] { sum_times(); });
        }
        if (cards != 4) std::printf("the sums of four cards: NOT RUN, %d visible\n", cards);
        ck(cudaSetDevice(0)), ck(cudaStreamDestroy(st));
        std::printf("ds41_tries_kern_test %s: %s\n", what.c_str(), part.failed ? "FAILED" : "PASS");
        return part.failed;
    } catch (const std::exception& e) {
        std::printf("ds41_tries_kern_test: FAILED: %s\n", e.what());
        return 2;
    }
}
