// FNX_DS41_SHARE against the kernels it stands for, on a stage's two or four cards and without a model: a layer's two boundaries, its router and its
// sums by every card for itself (stage_sum, hc_boundary, route) and by the cards together (share_*), from the same rows, for several layers and windows on
// end, one layer among them with the streams whole on every card as Engram layers want them. The CPU's answer is added as the engine adds it: to every card's whole rows, or to its
// own columns. Every byte, the CPU's mailbox too. Then requests taken by a host thread the moment their number shows, and answered; the times; and what must not go on: a row that is
// not finite, a card that does not come. With "fence" all of it again with the last card asking (FNX_DS41_ASK_NARROW), from zeroed lists and mailboxes, so that every byte can be compared there, too; and
// faults put into what the shared way has made, each of which has to be called by its name.
//   ds41_share_test 2|4     that many visible cards of one socket
#include "../src/ds41_kernels.hpp"
#include "../src/ds41_words.cuh"
#include "../src/ds41_ring.cuh"
#include "../src/tier_kernels.cuh"
#include "ds41_request_diff.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <set>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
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
    void zero() {
        const auto clear = [](auto& b) { ck(cudaMemset(b.p, 0, b.n * sizeof *b.p)); };
        clear(R), clear(mix), clear(y), clear(x), clear(td), clear(logits), clear(soft), clear(topw), clear(z), clear(xq), clear(tq), clear(topi), clear(njobs), clear(ncpu), clear(jobs), clear(gmask), clear(counter);
        ck(cudaDeviceSynchronize());
    }
    ds41::HcRead read(const float* norm) { return {norm, x.p, xq.p, tq.p, td.p}; }
    ds41::RouteOut out(bool compact) { return {logits.p, topi.p, topw.p, jobs.p, njobs.p, gmask.p, ncpu.p, counter.p, compact ? soft.p : nullptr}; }
};
struct Weights {   // every card's alike
    Buf<float> fn_a{size_t(ds41::HC_MIX) * D}, fn_f{size_t(ds41::HC_MIX) * D}, scale{3}, base{size_t(ds41::HC_MIX)}, norm_a{size_t(N)}, norm_f{size_t(N)}, bias{size_t(NEXP)};
    Buf<uint16_t> W16{size_t(NEXP) * N}, pd{size_t(PROJ) * (N / 32)};
    Buf<int8_t> pq{size_t(PROJ) * N};
    Buf<int> slot{size_t(NEXP)};
};
bool more = false;   // "more" behind the number of cards: both boundaries from one program (FNX_DS41_SHARE_ONE), the witnesses in blocks of their own (_WITNESS_APART), the matrices read once (_WEIGHTS_ONCE)
int asker = 0;            // the card that asks the CPU: a stage's first, or with FNX_DS41_ASK_NARROW its last narrow one
bool one_fence = false;   // "fence": all of "more", and the requests behind one release (FNX_DS41_ONE_FENCE)
struct Card {
    Side old, now;
    Weights w;
    ds41::StageRing ring;
    ds41::StageShare share;
    Buf<unsigned long long> in, ag, words, streams, turns{size_t(ds41::SHARE_WITNESSES) * ds41::TURN_PEERS};
    Buf<unsigned> err{1}, bar{1}, tag{1};
    Buf<float> scratch{ds41::hc_scratch_floats(ROWS)}, part{size_t(ROWS) * TOPK * N}, sh{size_t(ROWS) * N};   // the experts' rows and the shared one's: this card's part of the FFN's output
    Buf<unsigned> has{size_t(ROWS)};
    Buf<int> ctl{2};   // a window's: its first position, its tag
    cudaStream_t st = nullptr;
    explicit Card(int cards) : in(ds41::ring_in_words(cards, ROWS)), ag(ds41::ring_ag_words(ROWS)), words(ds41::share_words(ROWS)), streams(ds41::share_stream_words(ROWS)) {
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        ds41::hc_prepare(scratch.p);
    }
    ds41::HcMix attn() const { return {w.fn_a.p, w.scale.p, w.base.p, more}; }
    ds41::HcMix ffn() const { return {w.fn_f.p, w.scale.p, w.base.p, more}; }
    ds41::RouteW router(bool once = false) const { return {nullptr, w.bias.p, SCALE, w.slot.p, w.W16.p, once}; }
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
    // the CPU's part of T rows for a call
    void answer(unsigned tag, int call, int T, const std::vector<float>& parts) const {
        const uint32_t seq = tier::call_seq(tag, call);
        cpu::MbRespHead* a = L.resp(base, L.slot_of(seq));
        for (int p = 0; p < L.parts; ++p)
            for (int t = 0; t < T; ++t) std::memcpy(L.part(a, p, t), parts.data() + (size_t(p) * T + t) * N, N * sizeof(float));
        a->rows = (1u << T) - 1u, a->err = 0;
        __atomic_store_n(&a->seq, seq, __ATOMIC_RELEASE);
    }
};
std::vector<std::unique_ptr<Mailbox>> elsewhere;   // a mailbox for each card that is not to ask: nothing may come there
int most_entries = 0;   // of the requests compared so far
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
    const ds41::Publish pub{a.box->base, a.box->L, s.xq.p, b.tag.p, a.l, a.l, b.err.p};
    ds41::stage_sum(b.ring, s.y.p, T, b.tag.p, 2 * a.l, b.st);
    ds41::hc_boundary(s.R.p, s.mix.p, {s.y.p, N}, b.ffn(), s.read(b.w.norm_f.p), nullptr, b.scratch.p, b.err.p, T, EPS, HC_EPS, b.st);
    ds41::route(b.router(), s.x.p, s.out(false), a.lead ? &pub : nullptr, T, b.st);
}
void ffn_now(Card& b, int T, const Call& a) {
    Side& s = b.now;
    const ds41::Publish pub{a.box->base, a.box->L, s.xq.p, b.tag.p, a.l, a.l, b.err.p, one_fence};
    b.share.use = a.l;
    ds41::share_ffn(b.share, s.R.p, s.mix.p, {s.y.p, N}, b.ffn(), s.read(b.w.norm_f.p), b.router(more), s.out(true), a.lead ? &pub : nullptr, T, EPS, HC_EPS, b.st, more);
}
// the CPU's part of layer l, as ds41::pool_wait adds it: to the whole rows, or to this card's columns
void cpu_part(Card& b, Side& s, int T, int l, const Mailbox& box, bool own) {
    tier::CallDev c;
    c.box = box.base, c.L = box.L, c.ctl = b.ctl.p, c.call = c.layer = l, c.nent = s.ncpu.p;
    const auto columns = own ? ds41::share_columns(b.share) : ds41::ShareColumns{};
    tier::wait_add(c, T, s.y.p, N, b.err.p, 2000000000ull, b.st, columns.first, columns.count);
}
void attention_old(Card& b, int T, int l, const Mailbox* box) {   // (box: null, no CPU)
    Side& s = b.old;
    ds41::moe_combine(b.part.p, N, b.has.p, b.sh.p, N, s.y.p, N, T, b.st);
    ds41::stage_sum(b.ring, s.y.p, T, b.tag.p, 2 * l + 1, b.st);
    if (box) cpu_part(b, s, T, l, *box, false);
    ds41::hc_boundary(s.R.p, s.mix.p, {s.y.p, N}, b.attn(), s.read(b.w.norm_a.p), nullptr, b.scratch.p, b.err.p, T, EPS, HC_EPS, b.st);
    const auto p = b.projection(s);
    ds41::dense_rows(&p, 1, T, b.st);
}
void attention_now(Card& b, int T, int l, bool whole, const Mailbox* box) {
    Side& s = b.now;
    const ds41::ShareMixing after_ffn{s.mix.p, b.ffn(), 0, EPS, HC_EPS}, after_attn{s.mix.p, b.attn(), 1, EPS, HC_EPS};
    const auto p = b.projection(s);
    if (whole) {
        ds41::moe_combine(b.part.p, N, b.has.p, b.sh.p, N, s.y.p, N, T, b.st);
        ds41::stage_sum(b.ring, s.y.p, T, b.tag.p, 2 * l + 1, b.st);
        if (box) cpu_part(b, s, T, l, *box, false);
        ds41::share_mixes(b.share, after_ffn, T, b.st);
        ds41::share_streams(b.share, s.R.p, T, b.st);
        ds41::hc_boundary(s.R.p, s.mix.p, {s.y.p, N}, b.attn(), s.read(b.w.norm_a.p), nullptr, b.scratch.p, b.err.p, T, EPS, HC_EPS, b.st);
        return ds41::dense_rows(&p, 1, T, b.st);
    }
    const ds41::Combine from{b.part.p, N, b.has.p, b.sh.p, N};
    ds41::share_sum(b.share, s.y.p, T, after_ffn, b.st, &from);
    if (box) cpu_part(b, s, T, l, *box, true);
    ds41::share_attention(b.share, s.R.p, s.mix.p, {s.y.p, N}, b.attn(), {b.w.norm_a.p, nullptr, nullptr, s.tq.p, s.td.p}, T, EPS, HC_EPS, b.st, more);
    ds41::dense_rows_mixing(&p, 1, T, b.share, after_attn, b.st);
}
// late: in the first layer every card begins so many seconds after the one before it
// spoil, lead: a fault put into what the shared way has made of layer l, and another card than `asker` that asks there (caught())
void window(Cards& c, int T, const Mailbox& old_box, const Mailbox& now_box, unsigned tag, double late = 0, const std::function<void(int l)>& spoil = {}, int lead = -1) {
    constexpr int LAYERS = 4, WHOLE = 1;
    const auto R = normals(size_t(T) * D), mix = normals(size_t(T) * ds41::HC_MIX, .3f);
    each(c, [&](Card& b, int) { for (Side* s : {&b.old, &b.now}) s->R.put(R), s->mix.put(mix); b.tag.put({tag}), b.ctl.put({0, int(tag)}); });
    const auto draw = [&] { each(c, [&](Card& b, int) { const auto y = normals(size_t(T) * N, .5f); b.old.y.put(y), b.now.y.put(y); }); };
    const auto errors = [&](Card& b, const std::string& at) { ck(cudaStreamSynchronize(b.st)); if (const unsigned e = b.err.get(1)[0]) throw std::runtime_error(at + "error bits " + std::to_string(e)); };
    const auto idle = [&] { each(c, [](Card& b, int) { ck(cudaStreamSynchronize(b.st)); }); };   // both ways use the same set of words, one right after the other
    for (int l = 0; l < LAYERS; ++l) {
        const std::string head = std::to_string(c.size()) + " cards, T=" + std::to_string(T) + ", layer " + std::to_string(l);
        draw();
        each(c, [&](Card& b, int k) { ffn_old(b, T, {l, k == asker, &old_box}); });
        idle();
        each(c, [&](Card& b, int k) {
            if (late > 0 && !l && k) std::this_thread::sleep_for(std::chrono::duration<double>(late));
            ffn_now(b, T, {l, k == (lead < 0 ? asker : lead), k == asker ? &now_box : elsewhere[size_t(k)].get()});
        });
        if (spoil) idle(), spoil(l);
        each(c, [&](Card& b, int k) {
            const std::string at = head + ", FFN, card " + std::to_string(k) + ": ";
            errors(b, at);
            same(b.old.x, b.now.x, size_t(T) * N, at + "the row"), same(b.old.xq, b.now.xq, size_t(T) * ds41::Q8_ROW, at + "its q8_1 blocks");
            same(b.old.tq, b.now.tq, size_t(T) * N, at + "codes"), same(b.old.td, b.now.td, size_t(T) * N / 32, at + "scales");
            same(b.old.logits, b.now.logits, size_t(T) * NEXP, at + "logits"), same(b.old.topi, b.now.topi, size_t(T) * TOPK, at + "picks"), same(b.old.topw, b.now.topw, size_t(T) * TOPK, at + "weights");
            same(b.old.gmask, b.now.gmask, T, at + "whose picks"), same(b.old.njobs, b.now.njobs, 1, at + "jobs");
            const size_t jobs = size_t(b.old.njobs.get(1)[0]);
            const auto was = b.old.jobs.get(jobs), is = b.now.jobs.get(jobs);
            if (const auto d = jobs_unlike(was.data(), is.data(), jobs); ++checks, d) throw std::runtime_error(at + d.text());
            same(b.old.ncpu, b.now.ncpu, 1, at + "cold experts"), same(b.old.counter, b.now.counter, 1, at + "the counter");
        });
        checks += 2;
        for (int k = 0; k < int(c.size()); ++k)
            for (int s = 0; s < now_box.L.slots; ++s)
                if (k != asker && elsewhere[size_t(k)]->L.req(elsewhere[size_t(k)]->base, s)->seq) throw std::runtime_error(head + ": card " + std::to_string(k) + " asked the CPU, and card " + std::to_string(asker) + " was to");
        most_entries = std::max(most_entries, int(old_box.L.req(old_box.base, old_box.L.slot_of(tier::call_seq(tag, l)))->nent));
        if (const auto d = requests_unlike(old_box.L, old_box.base, now_box.base)) throw std::runtime_error(head + ": the CPU's requests differ: " + d.text());
        each(c, [&](Card& b, int) {
            std::vector<unsigned> has;
            for (int t = 0; t < T; ++t) has.push_back(rng() % (1u << TOPK));
            b.part.put(normals(size_t(T) * TOPK * N, .3f)), b.sh.put(normals(size_t(T) * N, .3f)), b.has.put(has);
        });
        const auto cpu = normals(size_t(2) * T * N, .3f);
        old_box.answer(tag, l, T, cpu), now_box.answer(tag, l, T, cpu);
        each(c, [&](Card& b, int) { attention_old(b, T, l, &old_box); });
        idle();
        each(c, [&](Card& b, int) { attention_now(b, T, l, l == WHOLE, &now_box); });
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
// The tags begin again (Engine::clear_rings): what was released for a layer before that says the same as what is waited for then. After a window each kind of launch's witness lies there for the layer that
// had it last: a card that looks for it goes on at once. Once the turns are cleared it has to wait for the others, for every kind
__global__ void k_witness(ds41::Turns t, int card, int count, int which, int use, unsigned* err) {
    ds41::Patience patience(err);
    ds41::witness_apart(t, card, count, which, use, patience);
}
void tags_again(Cards& c, const Mailbox& old_box, const Mailbox& now_box, unsigned& tag) {
    window(c, 2, old_box, now_box, tag);   // (its layers: 0 to 3; behind the last, the streams whole on every card)
    const auto look = [&](Card& b, int k, int kind) { k_witness<<<1, 256, 0, b.st>>>(b.share.turns, k, int(c.size()), kind, 3, b.err.p), ck(cudaGetLastError()); };
    for (int kind = 0; kind < ds41::SHARE_WITNESSES; ++kind) {
        const auto waits = [&] {
            ck(cudaSetDevice(0)), look(*c[0], 0, kind);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            return cudaStreamQuery(c[0]->st) == cudaErrorNotReady;
        };
        if (waits()) throw std::runtime_error("tags that begin again: no witness of kind " + std::to_string(kind) + " is left from the window, so this test shows nothing");
        each(c, [&](Card& b, int) { ck(cudaDeviceSynchronize()), ds41::turns_clear(b.share.turns, ds41::SHARE_WITNESSES); });
        checks += 2;
        if (!waits()) throw std::runtime_error("tags that begin again: a card took a release of kind " + std::to_string(kind) + " from before the clear for the one it waits for");
        each(c, [&](Card& b, int k) { if (k) look(b, k, kind); });   // (now they come)
        each(c, [&](Card& b, int) { ck(cudaStreamSynchronize(b.st)); if (b.err.get(1)[0]) throw std::runtime_error("tags that begin again: error bits"); });
        if (kind + 1 < ds41::SHARE_WITNESSES) window(c, 2, old_box, now_box, tag);   // (all kinds' again, with the same tag)
    }
    ++tag;
    std::printf("  %d cards: the same tag again after a clear: no release of the four kinds from before it is taken for a new one\n", int(c.size()));
}
// us a layer (an FFN's boundary with the router and the request, the two sums, an attention's boundary and the small projection), the slowest card's, in a graph
__global__ void k_next(unsigned* tag, int* ctl) { if (!threadIdx.x) ++*tag, ++ctl[1]; }
double layer_us(Cards& c, int T, bool now, const Mailbox& box, bool witness = more) {   // witness: in a block of its own
    constexpr int LAYERS = 16, REPS = 20;
    for (auto& b : c) b->share.apart = witness;
    std::vector<cudaGraphExec_t> x(c.size());
    std::vector<cudaEvent_t> a(c.size()), z(c.size());
    each(c, [&](Card& b, int k) {
        cudaGraph_t g;
        ck(cudaStreamBeginCapture(b.st, cudaStreamCaptureModeThreadLocal));
        k_next<<<1, 32, 0, b.st>>>(b.tag.p, b.ctl.p);   // (each time another window: a turn of the one before is not this one's)
        for (int l = 0; l < LAYERS; ++l) {
            if (now) ffn_now(b, T, {l, k == asker, &box}), attention_now(b, T, l, false, nullptr);
            else ffn_old(b, T, {l, k == asker, &box}), attention_old(b, T, l, nullptr);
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
// ---- requests taken by a host thread the moment their number shows: each has other rows, and every byte of them has to be there. The host wipes what it took and answers, so the card
// goes on: layers one after the other, as in a window, with their sums and the answer added on each card's own columns. All experts are cold: no request without entries
// What a layer adds to the streams is turned by a number of its own. (The same direction every time, only more or less of it, and after some thousand layers the row, which is normalized
// and rounded to eight bits, no longer changed: 86 of 6,000 were the layer's before, on the card itself.)
__global__ void k_stir(const float* from, float* y, int n, const int* ctl, int l) {
    const int by = int((unsigned(ctl[1]) * 4u + unsigned(l)) * 2654435761u >> 8) % n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) y[i] = from[(i + by) % n];
}
unsigned long long weigh(unsigned w, int i) { return (unsigned long long) w * (2u * unsigned(i) + 1u); }
__global__ void k_weigh(const unsigned* rows, int n, const int* ctl, int l, unsigned long long* out, int first) {
    unsigned long long sum = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) sum += (unsigned long long) rows[i] * (2u * unsigned(i) + 1u);
    if (sum) atomicAdd(out + (ctl[1] - first) * 4 + l, sum);
}
void live(Cards& c, int T, unsigned& tag) {
    constexpr int LAYERS = 4, WINDOWS = 1500, REQUESTS = LAYERS * WINDOWS;
    const Mailbox box;
    const int words = T * int(box.L.q8_row() / 4);
    const unsigned first = tag;
    std::vector<std::unique_ptr<Buf<float>>> from;
    std::unique_ptr<Buf<unsigned long long>> seen;
    each(c, [&](Card& b, int k) {
        from.push_back(std::make_unique<Buf<float>>(size_t(T) * N)), from.back()->put(normals(size_t(T) * N, .5f));
        if (k == asker) seen = std::make_unique<Buf<unsigned long long>>(size_t(REQUESTS));
        b.now.R.put(normals(size_t(T) * D)), b.now.mix.put(normals(size_t(T) * ds41::HC_MIX, .3f)), b.part.put(normals(size_t(T) * TOPK * N, .3f)), b.sh.put(normals(size_t(T) * N, .3f));
        b.has.put(std::vector<unsigned>(size_t(T), 1u)), b.tag.put({first - 1u}), b.ctl.put({0, int(first) - 1}), b.w.slot.put(std::vector<int>(size_t(NEXP), -1));
    });
    {   // the streams are one window's: every card has the same
        const auto R = normals(size_t(T) * D), mix = normals(size_t(T) * ds41::HC_MIX, .3f);
        each(c, [&](Card& b, int) { b.now.R.put(R), b.now.mix.put(mix); });
    }
    std::vector<cudaGraphExec_t> x(c.size());
    each(c, [&](Card& b, int k) {
        cudaGraph_t g;
        ck(cudaStreamBeginCapture(b.st, cudaStreamCaptureModeThreadLocal));
        k_next<<<1, 32, 0, b.st>>>(b.tag.p, b.ctl.p);
        for (int l = 0; l < LAYERS; ++l) {
            k_stir<<<80, 256, 0, b.st>>>(from[size_t(k)]->p, b.now.y.p, T * N, b.ctl.p, l);
            ffn_now(b, T, {l, k == asker, &box});
            if (k == asker) k_weigh<<<80, 256, 0, b.st>>>(reinterpret_cast<const unsigned*>(b.now.xq.p), words, b.ctl.p, l, seen->p, int(first));
            attention_now(b, T, l, false, &box);
        }
        ck(cudaGetLastError()), ck(cudaStreamEndCapture(b.st, &g)), ck(cudaGraphInstantiate(&x[size_t(k)], g, 0)), ck(cudaGraphDestroy(g));
    });
    std::vector<unsigned long long> took(size_t(REQUESTS), 0ull);
    std::string wrong;
    std::thread host([&] {
        const std::vector<float> none(size_t(2) * T * N, 1.f / 1024);
        for (int i = 0; i < REQUESTS; ++i) {
            const uint32_t seq = tier::call_seq(first + unsigned(i / LAYERS), i % LAYERS);
            cpu::MbReqHead* r = box.L.req(box.base, box.L.slot_of(seq));
            const auto t0 = std::chrono::steady_clock::now();
            while (__atomic_load_n(&r->seq, __ATOMIC_ACQUIRE) != seq)
                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) { if (wrong.empty()) wrong = "request " + std::to_string(i) + " never came"; return; }
            const auto* q = reinterpret_cast<const unsigned*>(box.L.q8(r));
            for (int w = 0; w < words; ++w) took[size_t(i)] += weigh(q[w], w);
            const cpu::MbEnt* en = box.L.ent(r);
            bool ok = r->layer == i % LAYERS && r->nrows == T && r->nent > 0 && r->nent <= T * TOPK && r->flags == 0;
            for (int e = 0; ok && e < r->nent; ++e) {
                ok = en[e].expert >= 0 && en[e].expert < NEXP && en[e].n >= 1 && en[e].n <= T;
                for (int j = 0; ok && j < en[e].n; ++j) ok = en[e].row[j] < T && en[e].w[j] > 0.f;
            }
            if (!ok && wrong.empty()) wrong = "request " + std::to_string(i) + ": its head or its entries";
            std::memset((void*) q, 0, size_t(words) * 4), std::memset((void*) en, 0xff, size_t(T) * TOPK * sizeof(cpu::MbEnt));
            r->layer = r->nrows = r->nent = 0;
            box.answer(first + unsigned(i / LAYERS), i % LAYERS, T, none);
        }
    });
    const auto t0 = std::chrono::steady_clock::now();
    for (int w = 0; w < WINDOWS; ++w) each(c, [&](Card& b, int k) { ck(cudaGraphLaunch(x[size_t(k)], b.st)); });
    host.join();
    each(c, [&](Card& b, int k) { ck(cudaStreamSynchronize(b.st)), ck(cudaGraphExecDestroy(x[size_t(k)])); });
    const double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / REQUESTS;
    ck(cudaSetDevice(asker));
    const auto card = seen->get(size_t(REQUESTS));
    // off: the rows that the host took against the card's own, each request's. An early look finds zeros in the slot, which the host left there after the last request in it, or some of them
    // still: the card's own rows against its own of the layer before. None of what the host took is in this: rows that are the same twice could not tell an old one
    int off = 0, still = 0;
    for (size_t i = 0; i < card.size(); ++i) off += card[i] != took[i], still += i && card[i] == card[i - 1];
    each(c, [&](Card& b, int k) { if (const unsigned e = b.err.get(1)[0]) wrong += (wrong.empty() ? "" : "; ") + std::string("card ") + std::to_string(k) + ": error bits " + std::to_string(e); });
    ++checks;
    if (!wrong.empty() || off || still) throw std::runtime_error("T=" + std::to_string(T) + ", requests as their number shows: " + (wrong.empty() ? "" : wrong + "; ") + std::to_string(off) + " of " + std::to_string(REQUESTS) +
                                                                " were taken with other rows than the card's; on the card " + std::to_string(still) + " layers made the row of the layer before again, which this test could not tell from an old one");
    std::printf("  %d cards, T=%-2d: %d requests taken as their number showed, each whole; %.0f us a layer with the host's answer\n", int(c.size()), T, REQUESTS, us);
    tag = first + unsigned(WINDOWS);
}
// ---- a boundary's barrier that runs out: on the card that asks the CPU its counter is `ahead` ahead, so the last so many blocks to come wait for ones that never do. They flag the card, copy
// none of the row, send zeros for their rows of logits, and the card asks for nothing. The other cards wait for those logits and give up before that, after their 10 s. Two rows, all experts cold.
// (Two rows of the request are three blocks' work: with one ahead the block that waits is seldom one of them, with all but one ahead at least two are)
void barrier(Cards& c, unsigned tag, int ahead) {
    constexpr int T = 2, BLOCKS = 96, THREADS = 256;   // (SH_WORKERS, SH_THREADS)
    const Mailbox box;
    const auto R = normals(size_t(T) * D), mix = normals(size_t(T) * ds41::HC_MIX, .3f);
    const uint32_t seq = tier::call_seq(tag, 0);
    auto* rows = reinterpret_cast<unsigned char*>(box.L.q8(box.L.req(box.base, box.L.slot_of(seq))));
    const size_t bytes = size_t(T) * box.L.q8_row();
    std::memset(rows, 0xa5, bytes);
    each(c, [&](Card& b, int k) {
        b.now.R.put(R), b.now.mix.put(mix), b.now.y.put(normals(size_t(T) * N, .5f)), b.tag.put({tag}), b.ctl.put({0, int(tag)}), b.w.slot.put(std::vector<int>(size_t(NEXP), -1)), b.err.put({0u});
        b.bar.put({k == asker ? unsigned(ahead) : 0u});
    });
    const auto t0 = std::chrono::steady_clock::now();
    each(c, [&](Card& b, int k) { ffn_now(b, T, {0, k == asker, &box}); });
    std::vector<unsigned> e;
    each(c, [&](Card& b, int) { ck(cudaStreamSynchronize(b.st)), e.push_back(b.err.get(1)[0]); });
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    checks += 4;
    std::string bits;
    for (const unsigned x : e) bits += " " + std::to_string(x);
    bool flags = e[size_t(asker)] & 4u;
    for (size_t k = 0; k < e.size(); ++k) flags &= int(k) == asker || e[k] == 1u;
    if (!flags || s < 9 || s > 14) throw std::runtime_error("a barrier that runs out: error bits" + bits + ", after " + std::to_string(s) + " s");
    if (__atomic_load_n(&box.L.req(box.base, box.L.slot_of(seq))->seq, __ATOMIC_ACQUIRE) == seq) throw std::runtime_error("a barrier that runs out: the CPU was asked all the same");
    ck(cudaSetDevice(asker));
    const auto z = c[size_t(asker)]->now.logits.get(size_t(T) * NEXP);
    std::set<int> waited;   // the blocks whose rows of logits are zero, all of them
    for (int b = 0; b < BLOCKS; ++b) {
        int zeros = 0, all = 0;
        for (int x = b; x < NEXP / int(c.size()); x += BLOCKS) for (int row = 0; row < T; ++row) ++all, zeros += z[size_t(row) * NEXP + asker * (NEXP / int(c.size())) + x] == 0.f;   // (its own experts' part)
        if (zeros == all) waited.insert(b);
        else if (zeros) throw std::runtime_error("a barrier that runs out: block " + std::to_string(b) + " has zeros for " + std::to_string(zeros) + " of its " + std::to_string(all) + " logits");
    }
    if (int(waited.size()) != ahead) throw std::runtime_error("a barrier that runs out: " + std::to_string(waited.size()) + " blocks' logits are zero, not " + std::to_string(ahead));
    int left = 0;
    for (int b = 0; size_t(b) * THREADS * 16 < bytes; ++b) {   // a block's part of the request: 16 bytes a thread
        bool whole = true, any = false;
        for (size_t i = size_t(b) * THREADS * 16; i < std::min(bytes, size_t(b + 1) * THREADS * 16); i += 16) {
            const bool there = std::memcmp(rows + i, "\xa5\xa5\xa5\xa5\xa5\xa5\xa5\xa5\xa5\xa5\xa5\xa5\xa5\xa5\xa5\xa5", 16) != 0;
            whole &= there, any |= there;
        }
        const bool stuck = waited.count(b);
        if (stuck ? any : !whole) throw std::runtime_error("a barrier that runs out: block " + std::to_string(b) + (stuck ? " copied the row it had waited for in vain" : " did not copy its part"));
        left += stuck;
    }
    if (ahead == BLOCKS - 1 && left < 2) throw std::runtime_error("a barrier that runs out: " + std::to_string(left) + " of the blocks that waited had a part of the request to leave out");
    std::printf("  %d cards: a barrier that runs out for %d of %d blocks flags its card after %.1f s; they send zeros for their rows of logits and copy nothing (%d of them would have had to), and nobody asks the CPU\n",
                int(c.size()), ahead, BLOCKS, s, left);
    each(c, [](Card& b, int) {   // (what a flagged card did not take still lies there)
        for (auto* w : {&b.words, &b.streams, &b.in, &b.ag}) w->put(std::vector<unsigned long long>(w->n, 0ull));
        b.err.put({0u}), b.bar.put({0u});
    });
}
// behind something that has failed: as if nothing had been, for the next one
void clean(Cards& c) {
    each(c, [](Card& b, int) {
        ck(cudaStreamSynchronize(b.st));
        for (auto* w : {&b.words, &b.streams, &b.in, &b.ag, &b.turns}) w->put(std::vector<unsigned long long>(w->n, 0ull));
        b.err.put({0u}), b.bar.put({0u});
    });
}
// ---- what must not go on. Nothing between the cards is right afterwards, until clean()
void faults(Cards& c, unsigned tag) {
    const Mailbox box;
    const int last = int(c.size()) - 1, odd = asker ? 0 : 1, away = asker == last ? last - 1 : last;   // (of two cards the same one)
    const auto flags = [&] { std::vector<unsigned> e; each(c, [&](Card& b, int) { ck(cudaStreamSynchronize(b.st)), e.push_back(b.err.get(1)[0]); }); return e; };
    // cpu: the wait for its answer too, which never comes
    const auto layer = [&](Card& b, int k, int l, bool cpu) { ffn_now(b, 2, {l, k == asker, &box}), attention_now(b, 2, l, false, cpu ? &box : nullptr); };
    const auto asked = [&](int l) { const uint32_t seq = tier::call_seq(tag, l); return __atomic_load_n(&box.L.req(box.base, box.L.slot_of(seq))->seq, __ATOMIC_ACQUIRE) == seq; };
    const auto since = [](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); };
    const auto R = normals(size_t(2) * D), mix = normals(size_t(2) * ds41::HC_MIX, .3f);
    each(c, [&](Card& b, int k) {
        auto y = normals(size_t(2) * N, .5f);
        if (k == odd) y[size_t(N) + (odd ? 0 : size_t(N) / c.size()) + 7] = INFINITY;   // (in another card's columns: a value is looked at where it is sent)
        b.now.R.put(R), b.now.mix.put(mix), b.now.y.put(y), b.tag.put({tag}), b.ctl.put({0, int(tag)}), b.w.slot.put(std::vector<int>(size_t(NEXP), -1));   // (all experts cold: every layer asks)
    });
    each(c, [&](Card& b, int k) { layer(b, k, 0, false); });
    const auto bad = flags();
    ++checks;
    if (!(bad[size_t(odd)] & 2u) || std::any_of(bad.begin(), bad.end(), [](unsigned e) { return e & 1u; })) throw std::runtime_error("a value that is not finite: its card has to say so, and nobody waits for it");
    if (!asked(0)) throw std::runtime_error("the card that asks had every logit and asked the CPU for nothing");
    // one card stays away: the others give up once, not once a word or a launch, and stay flagged; none asks the CPU for a row without all of its logits, or waits for the answer
    const auto t0 = std::chrono::steady_clock::now();
    each(c, [&](Card& b, int k) { for (int l = 1; l < 4 && k != away; ++l) layer(b, k, l, true); });
    const auto gone = flags();
    const double s = since(t0);
    checks += 3;
    for (int k = 0; k <= last; ++k) if (k != away && k != odd && !(gone[size_t(k)] & 1u)) throw std::runtime_error("card " + std::to_string(k) + " did not notice that one never came");   // (odd is flagged already, and waits for nobody)
    for (int l = 1; l < 4; ++l) if (asked(l)) throw std::runtime_error("layer " + std::to_string(l) + ": a request to the CPU from a row whose logits had not all come");
    if (s < 8 || s > 13) throw std::runtime_error("three layers without one card took " + std::to_string(s) + " s, not the 10 of one wait");
    // flagged for something else before it: nobody waits at all, and the host's side is left alone, rows and all
    each(c, [](Card& b, int) { b.err.put({2u}); });
    const auto slot = [&](int l) { return reinterpret_cast<unsigned char*>(box.L.req(box.base, box.L.slot_of(tier::call_seq(tag, l)))); };
    const auto spoil = [&](int l) { std::memset(slot(l), 0xa5, box.L.req_bytes()); };
    const auto touched = [&](int l) { size_t n = 0; for (size_t i = 0; i < box.L.req_bytes(); ++i) n += slot(l)[i] != 0xa5; return n; };
    for (int l = 4; l < 9; ++l) spoil(l);
    const auto t1 = std::chrono::steady_clock::now();
    each(c, [&](Card& b, int k) { for (int l = 4; l < 7 && k != away; ++l) layer(b, k, l, true); });
    const auto known = flags();
    const double at_once = since(t1);
    checks += 2;
    if (at_once > 2 || std::any_of(known.begin(), known.end(), [](unsigned e) { return e & 1u; })) throw std::runtime_error("flagged cards waited " + std::to_string(at_once) + " s for one that never comes");
    for (int l = 4; l < 7; ++l) if (asked(l) || touched(l)) throw std::runtime_error("layer " + std::to_string(l) + ": a flagged card wrote " + std::to_string(touched(l)) + " bytes of a request to the CPU");
    // nor for the CPU, which nobody has asked, in a layer that every card adds up whole
    const auto t2 = std::chrono::steady_clock::now();
    each(c, [&](Card& b, int) { for (int l = 4; l < 7; ++l) cpu_part(b, b.now, 2, l, box, false); });
    flags();
    ++checks;
    if (since(t2) > 1) throw std::runtime_error("flagged cards waited " + std::to_string(since(t2)) + " s for answers that nobody had asked for");
    // one card flagged, the one that asks, and the older kernels: it writes nothing and waits for nothing; the others wait their two seconds once for the answer, and are flagged then, too
    each(c, [](Card& b, int k) { b.err.put({k == asker ? 2u : 0u}); });
    const auto t3 = std::chrono::steady_clock::now();
    each(c, [&](Card& b, int k) { for (int l = 7; l < 9; ++l) ffn_old(b, 2, {l, k == asker, &box}), attention_old(b, 2, l, &box); });   // (whole layers: the two sums of a layer take turns with the ring's words)
    const auto alone = flags();
    const double once = since(t3);
    checks += 3;
    for (int l = 7; l < 9; ++l) if (asked(l) || touched(l)) throw std::runtime_error("layer " + std::to_string(l) + ": the older router wrote " + std::to_string(touched(l)) + " bytes of a request on a flagged card");
    if (std::any_of(alone.begin(), alone.end(), [](unsigned e) { return !e; })) throw std::runtime_error("a card that got no answer did not flag it");
    if (once < 1.5 || once > 3) throw std::runtime_error("two layers behind a flagged card that asks for nothing took " + std::to_string(once) + " s, not the 2 of one wait");
    std::printf("  %d cards: one that never comes ends three layers after %.1f s, the others stay flagged and ask the CPU for nothing; cards flagged before it are through in %.0f ms; a value that is not "
                "finite flags its card\n", int(c.size()), s, at_once * 1e3);
}
// Both ways from zeros again. The parts between two rounds of comparisons run one way only and leave other rows in the lists and other requests in the mailboxes: said here, before it goes. Then nothing has to be left
// out of a comparison.
void afresh(Cards& c, const Mailbox& old_box, const Mailbox& now_box, bool say) {
    clean(c);
    if (say) {
        ck(cudaSetDevice(0));
        const auto was = c[0]->old.jobs.get(4), is = c[0]->now.jobs.get(4);
        int other = 0, first = -1;
        for (int i = 0; i < 4; ++i)
            if (std::memcmp(was[size_t(i)].y + 1, is[size_t(i)].y + 1, sizeof(int) * (MAXT - 1)) || std::memcmp(was[size_t(i)].out + 1, is[size_t(i)].out + 1, sizeof(int) * (MAXT - 1))) first = other++ ? first : i;
        std::string slots;
        for (int s = 0; s < old_box.L.slots; ++s) if (std::memcmp(old_box.L.req(old_box.base, s), now_box.L.req(now_box.base, s), old_box.L.slot_bytes())) slots += " " + std::to_string(s);
        std::printf("  left by the parts that ran one way only: behind the first row of card 0's jobs 0 to 3, %d of 4 differ, the first at %d; the mailboxes' slots%s differ. All of it is zeroed now\n", other, first, slots.empty() ? " none" : slots.c_str());
    }
    each(c, [](Card& b, int) { b.old.zero(), b.now.zero(); });
    for (const Mailbox* m : {&old_box, &now_box}) std::memset(m->base, 0, m->L.bytes());
    for (const auto& m : elsewhere) std::memset(m->base, 0, m->L.bytes());
}
// The comparisons' own test: each of these faults is put into what the shared way has just made, on the cards and in the mailbox, and window() has to call it by its name
void caught(Cards& c, const Mailbox& old_box, const Mailbox& now_box, unsigned& tag) {
    constexpr int T = 6;
    const int other = asker ? asker - 1 : 1;   // a card that is not to ask
    const auto request = [&] { return now_box.L.req(now_box.base, 0); };   // (layer 0's, whose slot is the first)
    const auto entry = [&](int i) -> cpu::MbEnt& { return now_box.L.ent(request())[i]; };
    const auto list = [&](const std::function<void(Job&)>& f) {
        ck(cudaSetDevice(other));
        auto j = c[size_t(other)]->now.jobs.get(1);
        f(j[0]), c[size_t(other)]->now.jobs.put(j);
    };
    window(c, T, old_box, now_box, tag++);
    const cpu::MbEnt before = entry(1);
    const std::string job = "FFN, card " + std::to_string(other) + ": job 0 of ";
    struct Fault { const char* what; std::string name, kind; std::function<void()> put; int lead; };
    const std::vector<Fault> faults = {
        {"an entry's row is another one", "slot 0: entry 0: its row 0 is the window's", "", [&] { entry(0).row[0] = uint8_t((entry(0).row[0] + 1) % T); }, -1},
        {"an entry's expert is another one", "slot 0: entry 1: expert", "", [&] { entry(1).expert ^= 1; }, -1},
        {"an entry is an earlier window's", "slot 0: entry 1: ", "", [&] { entry(1) = before; }, -1},
        {"a weight's last bit", "slot 0: entry 0: its row 0 has another weight", "", [&] { unsigned w; std::memcpy(&w, &entry(0).w[0], 4), w ^= 1u, std::memcpy(&entry(0).w[0], &w, 4); }, -1},
        {"the sequence number of the window before", "slot 0: sequence number", "", [&] { request()->seq -= tier::CALLS; }, -1},
        {"an entry too few", "slot 0: entries", "", [&] { --request()->nent; }, -1},
        {"a byte of the last row", "slot 0: row 5 of the input", "", [&] { now_box.L.q8(request())[size_t(T) * now_box.L.q8_row() - 1] ^= 1; }, -1},
        {"a byte that nobody reads", "slot 0: behind the window's last row, row 6 of the input", "", [&] { now_box.L.q8(request())[size_t(T) * now_box.L.q8_row()] ^= 1; }, -1},
        {"another card asks", "card " + std::to_string(other) + " asked the CPU, and card " + std::to_string(asker) + " was to", "", {}, other},
        {"a card computes another expert", job, ": expert ", [&] { list([](Job& j) { j.w ^= 1; }); }, -1},
        {"a card computes another row", job, ": its row 0 is the window's ", [&] { list([](Job& j) { j.y[0] = (j.y[0] + 1) % T; }); }, -1},
        {"a card computes a row that an earlier window left", job, ": its number of rows ", [&] { list([](Job& j) { ++j.n; }); }, -1},
    };
    for (const auto& f : faults) {
        std::string said = "nothing";
        try { window(c, T, old_box, now_box, tag++, 0, [&](int l) { if (!l && f.put) f.put(); }, f.lead); } catch (const std::runtime_error& e) { said = e.what(); }
        ++checks;
        if (said.find(f.name) == std::string::npos || said.find(f.kind) == std::string::npos) throw std::runtime_error(std::string("a deliberate fault, ") + f.what + ", is not called '" + f.name + f.kind + "' but: " + said);
        std::printf("  a deliberate fault, %s: %s\n", f.what, said.c_str());
        afresh(c, old_box, now_box, false);
    }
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
        s.turns.in = b.turns.p, s.turns.tag = b.tag.p, s.apart = more;
        for (int p = 0; p < cards; ++p) {
            const Card& o = *c[size_t(p)];
            r.peer_in[p] = s.peer_in[p] = o.in.p, r.peer_ag[p] = o.ag.p, s.peer[p] = o.words.p, s.peer_streams[p] = o.streams.p, s.turns.peer[p] = o.turns.p;
        }
        const Card& next = *c[size_t((k + 1) % cards)];
        r.next_in = next.in.p, r.next_ag = next.ag.p;
    });
    const Mailbox old_box, now_box;
    for (int k = 0; k < cards; ++k) elsewhere.push_back(std::make_unique<Mailbox>());
    {   // the blocks that write a request's rows and the one that releases its number have to ask the same error word
        Card& b = *c[0];
        Side& s = b.now;
        unsigned other = 0;
        const ds41::Publish pub{now_box.base, now_box.L, s.xq.p, b.tag.p, 0, 0, &other, false};
        std::string said;
        try { ds41::share_ffn(b.share, s.R.p, s.mix.p, {s.y.p, N}, b.ffn(), s.read(b.w.norm_f.p), b.router(more), s.out(true), &pub, 2, EPS, HC_EPS, b.st, more); } catch (const std::runtime_error& e) { said = e.what(); }
        ++checks;
        if (said.find("another error word") == std::string::npos) throw std::runtime_error("a request that asks another error word is not refused: '" + said + "'");
    }
    unsigned tag = 1;
    for (const int T : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 1, 16}) for (int again = 0; again < 2; ++again) window(c, T, old_box, now_box, tag++);
    window(c, 6, old_box, now_box, tag++, 2.5);
    // every expert in RAM: the largest requests that a window can make, and no job for a card
    const auto all_cold = [&] {
        each(c, [](Card& b, int) { b.w.slot.put(std::vector<int>(size_t(NEXP), -1)); });
        for (const int T : {1, 2, 6, 12, 16}) window(c, T, old_box, now_box, tag++);
        each(c, [&](Card& b, int) { b.w.slot.put(slot); });
    };
    all_cold();
    std::printf("%d cards: %d comparisons, every byte the same, in a window too for which each card came 2.5 s after the one before it; the largest request had %d experts\n", cards, checks, most_entries);
    if (more) tags_again(c, old_box, now_box, tag);
    for (const int T : cards == 4 ? std::vector<int>{1, 2, 5, 16} : std::vector<int>{1, 2, 8, 16}) live(c, T, tag);
    each(c, [&](Card& b, int) { b.w.slot.put(slot); });
    each(c, [](Card& b, int) { for (Side* s : {&b.old, &b.now}) s->y.put(std::vector<float>(s->y.n)); });   // (the attention's is added up in place, layer after layer)
    for (const int T : {1, 2, 4, 6, 12, 16}) {
        const double a = layer_us(c, T, false, old_box), b = layer_us(c, T, true, now_box), w = layer_us(c, T, true, now_box, !more);
        std::printf("  %d cards, T=%-2d: the boundaries, sums and router of a layer %.1f us, together%s %.1f; with the witnesses %s %.1f\n", cards, T, a, more ? " from one program" : "", b, more ? "before the data" : "apart", w);
    }
    each(c, [](Card& b, int) { b.share.apart = more; });
    barrier(c, tag + 1, 1);
    barrier(c, tag + 2, 95);
    faults(c, tag + 3);
    if (one_fence) {   // the last card asks: FNX_DS41_ASK_NARROW on a stage of 32/32/16/16 GB. (Its requests are the same bytes as the first one's, whoever makes them: window() compares with the older kernels)
        asker = cards - 1, tag += 4;
        afresh(c, old_box, now_box, true), each(c, [&](Card& b, int) { b.w.slot.put(slot); });
        const int until = checks;
        for (const int T : {1, 2, 3, 6, 16}) window(c, T, old_box, now_box, tag++);
        window(c, 2, old_box, now_box, tag++, 2.5);
        most_entries = 0, all_cold();
        std::printf("  %d cards, card %d asking the CPU: %d comparisons, every byte the same; the largest request had %d experts\n", cards, asker, checks - until, most_entries);
        caught(c, old_box, now_box, tag);
        for (const int T : {1, 2, 6}) live(c, T, tag);
        barrier(c, tag + 1, 1);
        faults(c, tag + 2);
        std::printf("  %d cards: the same with card %d asking the CPU\n", cards, asker);
    }
    each(c, [](Card& b, int) { cudaStreamDestroy(b.st); });
    elsewhere.clear();
}
}  // namespace
int main(int argc, char** argv) {
    try {
        int devices = 0;
        ck(cudaGetDeviceCount(&devices));
        const int cards = argc >= 2 ? std::atoi(argv[1]) : 0;
        one_fence = argc == 3 && std::string(argv[2]) == "fence";
        more = one_fence || (argc == 3 && std::string(argv[2]) == "more");
        if ((cards != 2 && cards != 4) || devices != cards || argc > 2 + more) throw std::runtime_error("ds41_share_test 2|4 [more|fence], with that many visible cards");
        run(cards);
        std::printf("ds41_share_test: PASS (%d checks)\n", checks);
        return 0;
    } catch (const std::exception& e) {
        std::printf("ds41_share_test: FAILED: %s\n", e.what());
        return 1;
    }
}
