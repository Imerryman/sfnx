// FNX_DS41_SHARE against the kernels it stands for, on a stage's two or four cards and without a model: a layer's two boundaries, its router and its
// sums by every card for itself (stage_sum, hc_boundary, route) and by the cards together (share_*), from the same rows, for several layers and windows on
// end, one layer among them with the streams whole on every card as Engram layers want them. Every byte, the CPU's mailbox too. Then the times.
//   ds41_share_test 2|4     that many visible cards of one socket
#include "../src/ds41_kernels.hpp"
#include "../src/ds41_ring.cuh"
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace fnx;
namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template <class T> struct Buf {
    T* p = nullptr;
    size_t n;
    explicit Buf(size_t count) : n(count) { ck(cudaMalloc(&p, n * sizeof(T))), ck(cudaMemset(p, 0, n * sizeof(T))), ck(cudaDeviceSynchronize()); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    void put(const std::vector<T>& v) { ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)), ck(cudaDeviceSynchronize()); }
    std::vector<T> get(size_t count) const { std::vector<T> v(count); ck(cudaDeviceSynchronize()), ck(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
std::mt19937 rng(41);
std::vector<float> normals(size_t n, float s = 1) { std::normal_distribution<float> d(0, s); std::vector<float> v(n); for (auto& x : v) x = d(rng); return v; }
constexpr int ROWS = MAXT, PROJ = 1792;   // a small projection of the attention's input, in whose launch the mixing numbers are made
constexpr float EPS = 1e-5f, HC_EPS = 1e-8f, SCALE = 1.5f;
int checks = 0;
// one way of running a window on one card: everything a layer reads or leaves
struct Side {
    Buf<float> R{size_t(ROWS) * D}, mix{size_t(ROWS) * ds41::HC_MIX}, y{size_t(ROWS) * N}, x{size_t(ROWS) * N}, td{size_t(ROWS) * N / 32}, logits{size_t(ROWS) * NEXP}, soft{size_t(ROWS) * NEXP}, topw{size_t(ROWS) * TOPK}, z{size_t(ROWS) * PROJ};
    Buf<char> xq{size_t(ROWS) * ds41::Q8_ROW};
    Buf<int8_t> tq{size_t(ROWS) * N};
    Buf<int> topi{size_t(ROWS) * TOPK}, njobs{1}, ncpu{1};
    Buf<Job> jobs{size_t(ROWS) * TOPK};
    Buf<unsigned> gmask{size_t(ROWS)}, counter{1};
    ds41::HcRead read(const float* norm) { return {norm, x.p, xq.p, tq.p, td.p}; }
    ds41::RouteOut out(bool compact) { return {logits.p, topi.p, topw.p, jobs.p, njobs.p, gmask.p, ncpu.p, counter.p, compact ? soft.p : nullptr}; }
};
struct Weights {   // every card's alike
    Buf<float> fn_a{size_t(ds41::HC_MIX) * D}, fn_f{size_t(ds41::HC_MIX) * D}, scale{3}, base{size_t(ds41::HC_MIX)}, norm_a{size_t(N)}, norm_f{size_t(N)}, bias{size_t(NEXP)};
    Buf<uint16_t> W16{size_t(NEXP) * N}, pd{size_t(PROJ) * (N / 32)};
    Buf<int8_t> pq{size_t(PROJ) * N};
    Buf<int> slot{size_t(NEXP)};
};
struct Card {
    Side old, now;
    Weights w;
    ds41::StageRing ring;
    ds41::StageShare share;
    Buf<unsigned long long> in, ag, words, streams;
    Buf<unsigned> err{1}, bar{1}, tag{1};
    Buf<float> scratch{ds41::hc_scratch_floats(ROWS)}, part{size_t(ROWS) * TOPK * N}, sh{size_t(ROWS) * N};   // the experts' rows and the shared one's: this card's part of the FFN's output
    Buf<unsigned> has{size_t(ROWS)};
    cudaStream_t st = nullptr;
    explicit Card(int cards) : in(ds41::ring_in_words(cards, ROWS)), ag(ds41::ring_ag_words(ROWS)), words(ds41::share_words(ROWS)), streams(ds41::share_stream_words(ROWS)) {
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        ds41::hc_prepare(scratch.p);
    }
    ds41::HcMix attn() const { return {w.fn_a.p, w.scale.p, w.base.p}; }
    ds41::HcMix ffn() const { return {w.fn_f.p, w.scale.p, w.base.p}; }
    ds41::RouteW router() const { return {nullptr, w.bias.p, SCALE, w.slot.p, w.W16.p}; }
    ds41::DenseSeg projection(Side& s) const { return {Q8S{w.pq.p, w.pd.p, nullptr}, s.tq.p, s.td.p, s.z.p, PROJ, N, N, PROJ}; }
};
struct Mailbox {
    cpu::MbLayout L;
    void* base = nullptr;
    Mailbox() {
        L.k_in = N, L.n_out = N, L.parts = 2, L.max_ent = ROWS * TOPK, L.slots = 4;
        ck(cudaHostAlloc(&base, L.bytes(), cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(base, 0, L.bytes());
    }
    ~Mailbox() { cudaFreeHost(base); }
};
template <class T> void same(const Buf<T>& a, const Buf<T>& b, size_t n, const std::string& what) {
    const auto x = a.get(n), y = b.get(n);
    ++checks;
    if (!std::memcmp(x.data(), y.data(), n * sizeof(T))) return;
    size_t at = 0, wrong = 0;
    for (size_t i = 0; i < n; ++i) if (std::memcmp(&x[i], &y[i], sizeof(T))) at = wrong++ ? at : i;
    throw std::runtime_error(what + ": " + std::to_string(wrong) + " of " + std::to_string(n) + " differ, the first at " + std::to_string(at));
}
using Cards = std::vector<std::unique_ptr<Card>>;
template <class F> void each(Cards& c, F f) { for (int k = 0; k < int(c.size()); ++k) ck(cudaSetDevice(k)), f(*c[size_t(k)], k); }

// A layer from its FFN's boundary to the next attention's input, one way and the other. y holds each card's part of a sublayer's output throughout.
struct Call { int l; bool lead; const Mailbox* box; };
void ffn_old(Card& b, int T, const Call& a) {
    Side& s = b.old;
    const ds41::Publish pub{a.box->base, a.box->L, s.xq.p, b.tag.p, a.l, a.l};
    ds41::stage_sum(b.ring, s.y.p, T, b.tag.p, 2 * a.l, b.st);
    ds41::hc_boundary(s.R.p, s.mix.p, {s.y.p, N}, b.ffn(), s.read(b.w.norm_f.p), nullptr, b.scratch.p, b.err.p, T, EPS, HC_EPS, b.st);
    ds41::route(b.router(), s.x.p, s.out(false), a.lead ? &pub : nullptr, T, b.st);
}
void ffn_now(Card& b, int T, const Call& a) {
    Side& s = b.now;
    const ds41::Publish pub{a.box->base, a.box->L, s.xq.p, b.tag.p, a.l, a.l};
    ds41::share_ffn(b.share, s.R.p, s.mix.p, {s.y.p, N}, b.ffn(), s.read(b.w.norm_f.p), b.router(), s.out(true), a.lead ? &pub : nullptr, T, EPS, HC_EPS, b.st);
}
void attention_old(Card& b, int T, int l) {
    Side& s = b.old;
    ds41::moe_combine(b.part.p, N, b.has.p, b.sh.p, N, s.y.p, N, T, b.st);
    ds41::stage_sum(b.ring, s.y.p, T, b.tag.p, 2 * l + 1, b.st);
    ds41::hc_boundary(s.R.p, s.mix.p, {s.y.p, N}, b.attn(), s.read(b.w.norm_a.p), nullptr, b.scratch.p, b.err.p, T, EPS, HC_EPS, b.st);
    const auto p = b.projection(s);
    ds41::dense_rows(&p, 1, T, b.st);
}
void attention_now(Card& b, int T, int l, bool whole) {
    Side& s = b.now;
    const ds41::ShareMixing after_ffn{s.mix.p, b.ffn(), 0, EPS, HC_EPS}, after_attn{s.mix.p, b.attn(), 1, EPS, HC_EPS};
    const auto p = b.projection(s);
    if (whole) {
        ds41::moe_combine(b.part.p, N, b.has.p, b.sh.p, N, s.y.p, N, T, b.st);
        ds41::stage_sum(b.ring, s.y.p, T, b.tag.p, 2 * l + 1, b.st);
        ds41::share_mixes(b.share, after_ffn, T, b.st);
        ds41::share_streams(b.share, s.R.p, T, b.st);
        ds41::hc_boundary(s.R.p, s.mix.p, {s.y.p, N}, b.attn(), s.read(b.w.norm_a.p), nullptr, b.scratch.p, b.err.p, T, EPS, HC_EPS, b.st);
        return ds41::dense_rows(&p, 1, T, b.st);
    }
    const ds41::Combine from{b.part.p, N, b.has.p, b.sh.p, N};
    ds41::share_sum(b.share, s.y.p, T, after_ffn, b.st, &from);
    ds41::share_attention(b.share, s.R.p, s.mix.p, {s.y.p, N}, b.attn(), {b.w.norm_a.p, nullptr, nullptr, s.tq.p, s.td.p}, T, EPS, HC_EPS, b.st);
    ds41::dense_rows_mixing(&p, 1, T, b.share, after_attn, b.st);
}
void window(Cards& c, int T, const Mailbox& old_box, const Mailbox& now_box, unsigned tag) {
    constexpr int LAYERS = 4, WHOLE = 1;
    const auto R = normals(size_t(T) * D), mix = normals(size_t(T) * ds41::HC_MIX, .3f);
    each(c, [&](Card& b, int) { for (Side* s : {&b.old, &b.now}) s->R.put(R), s->mix.put(mix); b.tag.put({tag}); });
    const auto draw = [&] { each(c, [&](Card& b, int) { const auto y = normals(size_t(T) * N, .5f); b.old.y.put(y), b.now.y.put(y); }); };
    const auto errors = [&](Card& b, const std::string& at) { ck(cudaStreamSynchronize(b.st)); if (const unsigned e = b.err.get(1)[0]) throw std::runtime_error(at + "error bits " + std::to_string(e)); };
    const auto idle = [&] { each(c, [](Card& b, int) { ck(cudaStreamSynchronize(b.st)); }); };   // both ways use the same set of words, one right after the other
    for (int l = 0; l < LAYERS; ++l) {
        const std::string head = std::to_string(c.size()) + " cards, T=" + std::to_string(T) + ", layer " + std::to_string(l);
        draw();
        each(c, [&](Card& b, int k) { ffn_old(b, T, {l, k == 0, &old_box}); });
        idle();
        each(c, [&](Card& b, int k) { ffn_now(b, T, {l, k == 0, &now_box}); });
        each(c, [&](Card& b, int k) {
            const std::string at = head + ", FFN, card " + std::to_string(k) + ": ";
            errors(b, at);
            same(b.old.x, b.now.x, size_t(T) * N, at + "the row"), same(b.old.xq, b.now.xq, size_t(T) * ds41::Q8_ROW, at + "its q8_1 blocks");
            same(b.old.tq, b.now.tq, size_t(T) * N, at + "codes"), same(b.old.td, b.now.td, size_t(T) * N / 32, at + "scales");
            same(b.old.logits, b.now.logits, size_t(T) * NEXP, at + "logits"), same(b.old.topi, b.now.topi, size_t(T) * TOPK, at + "picks"), same(b.old.topw, b.now.topw, size_t(T) * TOPK, at + "weights");
            same(b.old.gmask, b.now.gmask, T, at + "whose picks"), same(b.old.njobs, b.now.njobs, 1, at + "jobs"), same(b.old.jobs, b.now.jobs, size_t(b.old.njobs.get(1)[0]), at + "the jobs");
            same(b.old.ncpu, b.now.ncpu, 1, at + "cold experts"), same(b.old.counter, b.now.counter, 1, at + "the counter");
        });
        ++checks;
        if (std::memcmp(old_box.base, now_box.base, old_box.L.bytes())) throw std::runtime_error(head + ": the CPU's requests differ");
        each(c, [&](Card& b, int) {
            std::vector<unsigned> has;
            for (int t = 0; t < T; ++t) has.push_back(rng() % (1u << TOPK));
            b.part.put(normals(size_t(T) * TOPK * N, .3f)), b.sh.put(normals(size_t(T) * N, .3f)), b.has.put(has);
        });
        each(c, [&](Card& b, int) { attention_old(b, T, l); });
        idle();
        each(c, [&](Card& b, int) { attention_now(b, T, l, l == WHOLE); });
        each(c, [&](Card& b, int k) {
            const std::string at = head + ", attention, card " + std::to_string(k) + ": ";
            errors(b, at);
            same(b.old.tq, b.now.tq, size_t(T) * N, at + "codes"), same(b.old.td, b.now.td, size_t(T) * N / 32, at + "scales");
            same(b.old.mix, b.now.mix, size_t(T) * ds41::HC_MIX, at + "mixing numbers"), same(b.old.z, b.now.z, size_t(T) * PROJ, at + "the projection");
        });
    }
    each(c, [&](Card& b, int) { ds41::share_streams(b.share, b.now.R.p, T, b.st); });
    each(c, [&](Card& b, int k) {
        const std::string at = std::to_string(c.size()) + " cards, T=" + std::to_string(T) + ", card " + std::to_string(k) + ": ";
        same(b.old.R, b.now.R, size_t(T) * D, at + "the streams");
        for (const auto* w : {&b.words, &b.streams, &b.in, &b.ag})
            for (const auto x : w->get(w->n)) if (x) throw std::runtime_error(at + "a word was left behind");
    });
}
// us a layer (an FFN's boundary with the router and the request, the two sums, an attention's boundary and the small projection), the slowest card's, in a graph
double layer_us(Cards& c, int T, bool now, const Mailbox& box) {
    constexpr int LAYERS = 16, REPS = 20;
    std::vector<cudaGraphExec_t> x(c.size());
    std::vector<cudaEvent_t> a(c.size()), z(c.size());
    each(c, [&](Card& b, int k) {
        cudaGraph_t g;
        ck(cudaStreamBeginCapture(b.st, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < LAYERS; ++l) {
            if (now) ffn_now(b, T, {l, k == 0, &box}), attention_now(b, T, l, false);
            else ffn_old(b, T, {l, k == 0, &box}), attention_old(b, T, l);
        }
        ck(cudaStreamEndCapture(b.st, &g)), ck(cudaGraphInstantiate(&x[size_t(k)], g, 0)), ck(cudaGraphDestroy(g));
        ck(cudaEventCreate(&a[size_t(k)])), ck(cudaEventCreate(&z[size_t(k)]));
    });
    for (int i = -3; i < REPS; ++i) each(c, [&](Card& b, int k) { if (!i) ck(cudaEventRecord(a[size_t(k)], b.st)); ck(cudaGraphLaunch(x[size_t(k)], b.st)); });
    float most = 0;
    each(c, [&](Card& b, int k) {
        float ms = 0;
        ck(cudaEventRecord(z[size_t(k)], b.st)), ck(cudaEventSynchronize(z[size_t(k)])), ck(cudaEventElapsedTime(&ms, a[size_t(k)], z[size_t(k)]));
        most = std::max(most, ms);
        cudaEventDestroy(a[size_t(k)]), cudaEventDestroy(z[size_t(k)]), cudaGraphExecDestroy(x[size_t(k)]);
        if (const unsigned e = b.err.get(1)[0]) throw std::runtime_error("times: error bits " + std::to_string(e));
    });
    return 1000. * most / (LAYERS * REPS);
}
void run(int cards) {
    Cards c;
    for (int k = 0; k < cards; ++k) {
        ck(cudaSetDevice(k));
        for (int p = 0; p < cards; ++p) if (p != k) { const auto e = cudaDeviceEnablePeerAccess(p, 0); if (e != cudaErrorPeerAccessAlreadyEnabled) ck(e); cudaGetLastError(); }
        c.push_back(std::make_unique<Card>(cards));
    }
    const auto fn_a = normals(size_t(ds41::HC_MIX) * D, .02f), fn_f = normals(size_t(ds41::HC_MIX) * D, .02f), base = normals(ds41::HC_MIX, .5f), na = normals(N, .2f), nf = normals(N, .2f), bias = normals(NEXP, .3f);
    std::vector<uint16_t> W16(size_t(NEXP) * N), pd(size_t(PROJ) * (N / 32));
    const auto W = normals(W16.size(), 2.f / std::sqrt(float(N)));
    for (size_t i = 0; i < W16.size(); ++i) { uint32_t bits; std::memcpy(&bits, &W[i], 4), W16[i] = uint16_t(bits >> 16); }
    for (auto& v : pd) v = uint16_t(0x1400 + rng() % 0x400);   // small fp16 scales
    std::vector<int8_t> pq(size_t(PROJ) * N);
    for (auto& v : pq) v = int8_t(int(rng() % 255) - 127);
    std::vector<int> slot(NEXP);
    for (int e = 0; e < NEXP; ++e) slot[size_t(e)] = rng() % 4 ? e : -1;   // a quarter cold
    each(c, [&](Card& b, int k) {
        auto& w = b.w;
        w.fn_a.put(fn_a), w.fn_f.put(fn_f), w.scale.put({1.1f, .9f, 1.3f}), w.base.put(base), w.norm_a.put(na), w.norm_f.put(nf), w.bias.put(bias), w.W16.put(W16), w.pd.put(pd), w.pq.put(pq), w.slot.put(slot);
        auto &r = b.ring;
        auto &s = b.share;
        r.card = s.card = k, r.count = s.count = cards, r.pitch = s.rows = s.in_rows = ROWS, r.mode = ds41::RING_PAIRS;
        r.in = s.in = b.in.p, r.ag = b.ag.p, r.err = s.err = b.err.p, s.bar = b.bar.p, s.words = b.words.p, s.streams = b.streams.p;
        for (int p = 0; p < cards; ++p) {
            const Card& o = *c[size_t(p)];
            r.peer_in[p] = s.peer_in[p] = o.in.p, r.peer_ag[p] = o.ag.p, s.peer[p] = o.words.p, s.peer_streams[p] = o.streams.p;
        }
        const Card& next = *c[size_t((k + 1) % cards)];
        r.next_in = next.in.p, r.next_ag = next.ag.p;
    });
    const Mailbox old_box, now_box;
    unsigned tag = 1;
    for (const int T : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 1, 16}) for (int again = 0; again < 2; ++again) window(c, T, old_box, now_box, tag++);
    std::printf("%d cards: %d comparisons, every byte the same\n", cards, checks);
    each(c, [](Card& b, int) { for (Side* s : {&b.old, &b.now}) s->y.put(std::vector<float>(s->y.n)); });   // (the attention's is added up in place, layer after layer)
    for (const int T : {1, 2, 4, 6, 12, 16}) {
        const double a = layer_us(c, T, false, old_box), b = layer_us(c, T, true, now_box);
        std::printf("  %d cards, T=%-2d: the boundaries, sums and router of a layer %.1f us, together %.1f\n", cards, T, a, b);
    }
    each(c, [](Card& b, int) { cudaStreamDestroy(b.st); });
}
}  // namespace
int main(int argc, char** argv) {
    try {
        int devices = 0;
        ck(cudaGetDeviceCount(&devices));
        const int cards = argc == 2 ? std::atoi(argv[1]) : 0;
        if ((cards != 2 && cards != 4) || devices != cards) throw std::runtime_error("ds41_share_test 2|4, with that many visible cards");
        run(cards);
        std::printf("ds41_share_test: PASS (%d checks)\n", checks);
        return 0;
    } catch (const std::exception& e) {
        std::printf("ds41_share_test: FAILED: %s\n", e.what());
        return 1;
    }
}
