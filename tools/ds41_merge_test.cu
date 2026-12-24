// FNX_DS41_MERGE and FNX_DS41_ENGRAM_SHARE against the kernels they stand for, without a model.
//
//   the first card: what stands between a layer's projections, for every kind of layer, by the separate kernels and by the merged ones, on two
//   copies of the same caches: every byte either leaves behind; then their times, and what a launch costs in a graph with and without a side stream;
//   all cards, when two or four of one socket are visible: an Engram layer's projection made by the cards together against one card's own.
#include "../src/ds41_attn.hpp"
#include "../src/ds41_kernels.hpp"
#include "../src/ds41_ring.cuh"
#include "../src/kernels.hpp"
#include "ds41_turns_again.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace fnx;
namespace da = fnx::ds41_attn;
namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template <class T> struct Buf {
    T* p = nullptr;
    size_t n;
    int dev = 0;
    explicit Buf(size_t count) : n(count) {
        ck(cudaGetDevice(&dev));
        ck(cudaMalloc(&p, n * sizeof(T)));
        ck(cudaMemset(p, 0, n * sizeof(T)));
        ck(cudaStreamSynchronize(0));
    }
    explicit Buf(const std::vector<T>& v) : Buf(v.size()) { put(v); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    void put(const std::vector<T>& v) {
        if (v.size() > n) throw std::logic_error("upload past a buffer");
        ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        ck(cudaDeviceSynchronize());
    }
    std::vector<T> get() const {
        std::vector<T> v(n);
        ck(cudaDeviceSynchronize());
        ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
// numbers in page-locked memory: a copy of them waits in its stream and not in the caller, also where the stream itself waits for a card that this thread has yet to start
struct Locked {
    float* p = nullptr;
    size_t bytes;
    explicit Locked(const std::vector<float>& v) : bytes(v.size() * 4) { ck(cudaHostAlloc(&p, bytes, cudaHostAllocPortable)); std::memcpy(p, v.data(), bytes); }
    Locked(Locked&& o) noexcept : p(std::exchange(o.p, nullptr)), bytes(o.bytes) {}
    ~Locked() { if (p) cudaFreeHost(p); }
    void to(float* d, cudaStream_t st) const { ck(cudaMemcpyAsync(d, p, bytes, cudaMemcpyHostToDevice, st)); }
};
std::mt19937 rng(20261222);
std::vector<float> normals(size_t n, float scale = 1) {
    std::normal_distribution<float> d(0, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
template <class T> std::vector<T> bytes(size_t n) {   // any bytes: caches are read as they are
    std::vector<T> v(n);
    auto* b = reinterpret_cast<uint8_t*>(v.data());
    for (size_t i = 0; i < n * sizeof(T); ++i) b[i] = uint8_t(rng() >> 11);
    return v;
}
int checks = 0;
template <class T> void same(const Buf<T>& a, const Buf<T>& b, const std::string& what) {
    const auto x = a.get(), y = b.get();
    ++checks;
    if (std::memcmp(x.data(), y.data(), x.size() * sizeof(T))) {
        size_t at = 0, wrong = 0;
        for (size_t i = 0; i < x.size(); ++i) if (std::memcmp(&x[i], &y[i], sizeof(T))) at = wrong++ ? at : i;
        throw std::runtime_error(what + ": " + std::to_string(wrong) + " of " + std::to_string(x.size()) + " differ, the first at " + std::to_string(at));
    }
}
template <class F> double graph_us(cudaStream_t st, int reps, F body) {
    cudaGraph_t g;
    cudaGraphExec_t x;
    cudaEvent_t a, b;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    body();
    ck(cudaStreamEndCapture(st, &g));
    ck(cudaGraphInstantiate(&x, g, 0));
    ck(cudaEventCreate(&a)), ck(cudaEventCreate(&b));
    for (int i = 0; i < 3; ++i) ck(cudaGraphLaunch(x, st));
    ck(cudaEventRecord(a, st));
    for (int i = 0; i < reps; ++i) ck(cudaGraphLaunch(x, st));
    ck(cudaEventRecord(b, st));
    ck(cudaEventSynchronize(b));
    float ms;
    ck(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a), cudaEventDestroy(b), cudaGraphExecDestroy(x), cudaGraphDestroy(g);
    return 1000. * ms / reps;
}

constexpr int SLOTS = 256, ROWS = 32, PAGES = 24, HEADS = 24, CTX = PAGES * da::PAGE, STRIDE = 16384, LANES = 3;
constexpr float EPS = 1e-5f;
int heads = 16;   // a card's, of HEADS at most: two groups of eight, or one or three, which the tiles do not take
struct Kind {
    const char* name;
    int ratio;
    bool source, index, makes, uses;   // it runs the compressor; the indexer; makes layer 20's candidates; picks among them
};
const Kind KINDS[] = {{"window only", 0, false, false, false, false}, {"reuses picks, 2:1", 2, false, false, false, false}, {"source, 2:1", 2, true, true, false, false},
                      {"source of candidates", 1, true, true, true, false}, {"picks among candidates", 1, false, true, false, true}, {"reuses picks", 1, false, false, false, false}};

// a layer's caches for every lane, and what one way of running it writes
struct Side {
    Buf<da::Window> ring{size_t(LANES) * SLOTS};
    Buf<float> raw_a{size_t(LANES) * SLOTS * 512}, raw_g{size_t(LANES) * SLOTS * 512};
    Buf<da::Compressed> packed{size_t(LANES) * CTX};
    Buf<da::IndexKey> keys{size_t(LANES) * CTX};
    Buf<da::Compressed*> packed_pages{size_t(LANES) * PAGES};
    Buf<da::IndexKey*> key_pages{size_t(LANES) * PAGES};
    Buf<da::Row> rows{ROWS};
    Buf<float> qr{size_t(ROWS) * 1280}, kv{size_t(ROWS) * 512}, ca{size_t(ROWS) * 512}, cg{size_t(ROWS) * 512}, latent{size_t(ROWS) * 512}, key{size_t(ROWS) * 128};
    Buf<float> q{size_t(ROWS) * HEADS * 512}, iq{size_t(ROWS) * 4096}, iw{size_t(ROWS) * 32}, scores{size_t(ROWS) * STRIDE}, block_scores{size_t(ROWS) * STRIDE / 8};
    Buf<float> part{da::part_floats(ROWS, HEADS / 8)}, att{size_t(ROWS) * HEADS * 512};
    Buf<int8_t> qr_q{size_t(ROWS) * 1280}, latent_q{size_t(ROWS) * 512}, att_q{size_t(ROWS) * HEADS * 512};
    Buf<float> qr_d{size_t(ROWS) * 40}, latent_d{size_t(ROWS) * 16}, att_d{size_t(ROWS) * HEADS * 16};
    Buf<int> picks{size_t(ROWS) * 512}, blocks{size_t(ROWS) * 2048}, entries{size_t(ROWS) * STRIDE}, counts{ROWS}, seen{ROWS};
    Side() {
        std::vector<da::Compressed*> pp;
        std::vector<da::IndexKey*> kp;
        for (int i = 0; i < LANES * PAGES; ++i) pp.push_back(packed.p + size_t(i) * da::PAGE), kp.push_back(keys.p + size_t(i) * da::PAGE);
        packed_pages.put(pp), key_pages.put(kp);
    }
};
struct Weights {
    Buf<float> qr{normals(1280)}, kv{normals(512)}, latent{normals(512)}, key{normals(128)}, sinks{normals(HEADS)};
};
// The engine's two ways through a layer (ds41_engine.cu), but for the projections: what they would make is drawn beforehand. groups of steps, for the times
enum { NORMS = 1, SOURCE = 2, INDEX = 4, ATTENTION = 8, ALL = 15 };
void apart(Side& s, const Weights& w, const Kind& k, int T, cudaStream_t st, int steps = ALL) {
    const bool yarn = k.ratio != 0;
    if (steps & NORMS) {
        da::rms(s.qr.p, w.qr.p, 1280, T, EPS, st);
        ds41::quantize_rows(s.qr.p, 1280, 1280, nullptr, s.qr_q.p, s.qr_d.p, T, st);
        da::rms(s.kv.p, w.kv.p, 512, T, EPS, st);
        da::window_store(s.kv.p, s.rows.p, SLOTS, T, yarn, st);
    }
    if (k.source && steps & SOURCE) {
        da::compress(s.ca.p, k.ratio == 2 ? s.cg.p : nullptr, w.latent.p, s.latent.p, s.rows.p, SLOTS, k.ratio, T, st);
        ds41::quantize_rows(s.latent.p, 512, 512, nullptr, s.latent_q.p, s.latent_d.p, T, st);
        da::rms(s.key.p, w.key.p, 128, T, EPS, st);
        da::key_store(s.key.p, s.rows.p, k.ratio, T, st);
        da::compressed_store(s.latent.p, s.rows.p, k.ratio, T, st);
    }
    if (k.index && steps & INDEX) {
        da::rope(s.iq.p, s.rows.p, 128, 32, T, true, false, st);
        da::round(s.iq.p, 4096, T, da::Grid::IndexFP4, st);
        da::index_scores(s.iq.p, s.iw.p, s.rows.p, k.ratio, k.uses ? s.entries.p : nullptr, k.uses ? s.counts.p : nullptr, s.scores.p, STRIDE, T, st);
        da::top(s.scores.p, k.uses ? s.entries.p : nullptr, k.uses ? s.counts.p : s.seen.p, STRIDE, 512, s.picks.p, T, st);
        if (k.makes) {
            da::candidate_scores(s.scores.p, s.rows.p, s.block_scores.p, s.counts.p, STRIDE, STRIDE / 8, T, st);
            da::top(s.block_scores.p, nullptr, s.counts.p, STRIDE / 8, 2048, s.blocks.p, T, st);
            da::candidate_expand(s.blocks.p, s.rows.p, s.entries.p, s.counts.p, T, st);
        }
    }
    if (steps & ATTENTION) {
        da::rope(s.q.p, s.rows.p, 512, heads, T, yarn, false, st);
        da::attention(s.q.p, w.sinks.p, s.rows.p, SLOTS, k.ratio, k.ratio ? s.picks.p : nullptr, s.part.p, s.att.p, heads / 8, T, st);
        da::output_input(s.att.p, s.rows.p, heads / 8, T, yarn, st);
        ds41::quantize_rows(s.att.p, heads * 512, heads * 512, nullptr, s.att_q.p, s.att_d.p, T, st);
    }
}
bool lean = false;   // attention_rows' (part lean: all of layers once more with it)
void merged(Side& s, const Weights& w, const Kind& k, int T, cudaStream_t st, int steps = ALL) {
    const bool yarn = k.ratio != 0;
    if (steps & NORMS) {
        da::Norms n;
        n.qr = s.qr.p, n.qr_norm = w.qr.p, n.qr_q = s.qr_q.p, n.qr_d = s.qr_d.p, n.kv = s.kv.p, n.kv_norm = w.kv.p, n.rows = s.rows.p;
        if (k.source && steps & SOURCE) n.ratio = k.ratio, n.ca = s.ca.p, n.cg = k.ratio == 2 ? s.cg.p : nullptr, n.latent_norm = w.latent.p, n.latent_q = s.latent_q.p, n.latent_d = s.latent_d.p;
        da::norms(n, SLOTS, T, yarn, EPS, st);
    }
    if (k.source && steps & SOURCE) da::key_rows(s.key.p, w.key.p, s.rows.p, k.ratio, T, EPS, st);
    if (k.index && steps & INDEX) {
        da::index_scores_raw(s.iq.p, s.iw.p, s.rows.p, k.ratio, k.uses ? s.entries.p : nullptr, k.uses ? s.counts.p : nullptr, s.scores.p, STRIDE, T, st);
        da::top(s.scores.p, k.uses ? s.entries.p : nullptr, k.uses ? s.counts.p : s.seen.p, STRIDE, 512, s.picks.p, T, st);
        if (k.makes) {
            da::candidate_scores(s.scores.p, s.rows.p, s.block_scores.p, s.counts.p, STRIDE, STRIDE / 8, T, st);
            da::top(s.block_scores.p, nullptr, s.counts.p, STRIDE / 8, 2048, s.blocks.p, T, st);
            da::candidate_expand_wide(s.blocks.p, s.rows.p, s.entries.p, s.counts.p, T, st);
        }
    }
    if (steps & ATTENTION) da::attention_rows(s.q.p, w.sinks.p, s.rows.p, SLOTS, k.ratio, k.ratio ? s.picks.p : nullptr, s.part.p, s.att_q.p, s.att_d.p, heads / 8, T, st, lean);
}
// The same draw for both ways: caches when `fresh`, a window's inputs always. T rows over the lanes, each lane's side by side from its position on
void draw(Side& a, Side& b, const Kind& k, int T, int lanes, const std::vector<int>& pos, bool fresh) {
    const auto both = [&](auto m, const auto& v) { (a.*m).put(v), (b.*m).put(v); };
    if (fresh) {
        auto ring = bytes<da::Window>(a.ring.n);
        for (auto& x : ring) for (auto& e : x.scale) e = int16_t(int(rng() % 9) - 8);
        both(&Side::ring, ring);
        both(&Side::raw_a, normals(a.raw_a.n)), both(&Side::raw_g, normals(a.raw_g.n));
        both(&Side::packed, bytes<da::Compressed>(a.packed.n));
        auto keys = bytes<da::IndexKey>(a.keys.n);
        for (auto& x : keys) for (auto& e : x.scale) e = uint8_t(122 + rng() % 6);
        both(&Side::keys, keys);
    }
    both(&Side::qr, normals(a.qr.n)), both(&Side::kv, normals(a.kv.n)), both(&Side::ca, normals(a.ca.n)), both(&Side::cg, normals(a.cg.n)), both(&Side::key, normals(a.key.n));
    both(&Side::q, normals(a.q.n, .3f)), both(&Side::iq, normals(a.iq.n));
    auto weights = normals(a.iw.n);
    b.iw.put(weights);
    for (auto& x : weights) x *= 1.f / 64;   // the engine's scale32
    a.iw.put(weights);
    std::vector<int> seen(T), blocks(size_t(ROWS) * 2048, -1), counts(ROWS, STRIDE), picks(size_t(ROWS) * 512, -1), entries(size_t(ROWS) * STRIDE, -1);
    std::vector<da::Row> ra(T), rb(T);
    for (int t = 0, left = 0, lane = -1, p = 0; t < T; ++t, ++p) {
        if (!left) ++lane, left = T / lanes + (lane < T % lanes), p = pos[size_t(lane)];
        --left;
        const auto row = [&](Side& s) {
            return da::Row{p, s.ring.p + lane * SLOTS, s.raw_a.p + size_t(lane) * SLOTS * 512, k.ratio == 2 ? s.raw_g.p + size_t(lane) * SLOTS * 512 : nullptr, s.packed_pages.p + lane * PAGES, s.key_pages.p + lane * PAGES};
        };
        ra[size_t(t)] = row(a), rb[size_t(t)] = row(b);
        seen[size_t(t)] = k.ratio ? (p + 1) / k.ratio : 0;
        if (!k.index && k.ratio) {   // picks of an earlier layer, some of them rows that this window has just made
            const int n = seen[size_t(t)], m = std::min(n, 512);
            for (int j = 0; j < m; ++j) picks[size_t(t) * 512 + j] = int((long long) (j + 1) * n / m) - 1;
        }
        if (k.uses)
            for (int j = 0, e = 0; j * 8 <= p && e < 2048; j += 1 + int(rng() % 2), ++e)
                for (int i = 0; i < 8; ++i) entries[(size_t(t) * 2048 + e) * 8 + i] = j * 8 + i <= p ? j * 8 + i : -1;
    }
    a.rows.put(ra), b.rows.put(rb);
    both(&Side::seen, seen), both(&Side::picks, picks), both(&Side::entries, entries), both(&Side::counts, counts), both(&Side::blocks, blocks);
}
void layers(cudaStream_t st) {
    const Weights w;
    Side a, b;
    constexpr int SIZES[] = {1, 2, 6, 5, 12, 16, 3, 9, 4, 11, 7, 14, 8, 13, 10, 15}, EACH = 6;   // six of them a case, by turns, and a prompt's 32: every kind of layer meets every size
    int turn = 0;
    for (const Kind& k : KINDS)
        for (const int lanes : {1, 3})
            for (const int start : {0, 7, 125, 255, 2100, 6000}) {
                std::vector<int> pos{start, start / 2, start + 30};
                bool fresh = true;
                for (int i = 0; i <= EACH; ++i) {   // one window after another on the same caches: rings wrap, pairs straddle windows
                    const int T = i < EACH ? SIZES[turn++ % 16] : 32;
                    if (T < lanes) continue;
                    draw(a, b, k, T, lanes, pos, fresh);
                    fresh = false;
                    apart(a, w, k, T, st), merged(b, w, k, T, st);
                    ck(cudaStreamSynchronize(st));
                    const std::string at = std::string(k.name) + ", " + std::to_string(lanes) + " lanes from " + std::to_string(start) + ", T=" + std::to_string(T) + ": ";
                    same(a.qr_q, b.qr_q, at + "the queries' split row"), same(a.qr_d, b.qr_d, at + "its scales");
                    same(a.ring, b.ring, at + "the window's ring");
                    if (k.source) {
                        same(a.raw_a, b.raw_a, at + "raw rows"), same(a.raw_g, b.raw_g, at + "raw gates");
                        same(a.latent_q, b.latent_q, at + "the latent's split row"), same(a.latent_d, b.latent_d, at + "its scales");
                        same(a.packed, b.packed, at + "compressed rows"), same(a.keys, b.keys, at + "index keys");
                    }
                    if (k.index) same(a.scores, b.scores, at + "scores"), same(a.picks, b.picks, at + "picks");
                    if (k.makes) same(a.entries, b.entries, at + "candidates"), same(a.counts, b.counts, at + "their count");
                    same(a.att_q, b.att_q, at + "the attention's split row"), same(a.att_d, b.att_d, at + "its scales");
                    for (int i = 0; i < lanes; ++i) pos[size_t(i)] += T / lanes + (i < T % lanes);
                }
            }
    // an odd number of head groups: the attention alone has another way there
    for (const int groups : {1, 3})
        for (const Kind& k : KINDS)
            if (!k.index)
                for (const int T : {1, 5, 6, 16, 32}) {
                    heads = groups * 8;
                    draw(a, b, k, T, T < 3 ? 1 : 3, {2100, 125, 6000}, true);
                    apart(a, w, k, T, st, ATTENTION), merged(b, w, k, T, st, ATTENTION);
                    ck(cudaStreamSynchronize(st));
                    const std::string at = std::string(k.name) + ", " + std::to_string(groups) + " groups of heads, T=" + std::to_string(T) + ": ";
                    same(a.att_q, b.att_q, at + "the attention's split row"), same(a.att_d, b.att_d, at + "its scales");
                }
    heads = 16;
    std::printf("merged kernels: %d comparisons, every byte the same\n", checks);
    // times, by groups of steps
    const struct { const char* name; int kind, steps; } groups[] = {{"norms, stores            ", 0, NORMS}, {"  ... of a source layer  ", 2, NORMS | SOURCE}, {"scores and picks         ", 2, INDEX},
                                                                    {"  ... making candidates  ", 3, INDEX}, {"attention to split row   ", 1, ATTENTION}, {"  ... window only        ", 0, ATTENTION}};
    for (const auto& g : groups) {
        std::string line = std::string("  ") + g.name;
        for (const int T : {1, 6, 12}) {
            const Kind& k = KINDS[g.kind];
            draw(a, b, k, T, 1, {3000, 0, 0}, true);
            const double x = graph_us(st, 50, [&] { apart(a, w, k, T, st, g.steps); }), y = graph_us(st, 50, [&] { merged(b, w, k, T, st, g.steps); });
            char t[96];
            std::snprintf(t, sizeof t, "  T=%-2d %6.1f -> %6.1f us", T, x, y);
            line += t;
        }
        std::puts(line.c_str());
    }
}

// ---- what passes between two kernels of a graph
__global__ void k_tiny(int* x) { if (!threadIdx.x) x[blockIdx.x] += 1; }
void gaps(cudaStream_t st) {
    constexpr int LAYERS = 20, EACH = 24;
    cudaStream_t side;
    cudaEvent_t fork, join;
    ck(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking)), ck(cudaEventCreate(&fork)), ck(cudaEventCreate(&join));
    Buf<int> x(8), y(8);
    const auto tiny = [&](cudaStream_t s, int* at) { k_tiny<<<1, 32, 0, s>>>(at); };
    // order: 0 no side stream; 1 its launch is captured before the chain's next one, as the engine's shared expert is; 2 after it. Which of a
    // fork's two branches a graph keeps on the stream it began on may hang on that
    const auto run = [&](int order, bool joined) {
        return graph_us(st, 20, [&] {
            const auto beside = [&] { ck(cudaStreamWaitEvent(side, fork, 0)), tiny(side, y.p), ck(cudaEventRecord(join, side)); };
            for (int l = 0; l < LAYERS; ++l) {
                for (int i = 0; i < EACH / 2; ++i) tiny(st, x.p);
                if (order) ck(cudaEventRecord(fork, st));
                if (order == 1) beside();
                tiny(st, x.p);
                if (order == 2) beside();
                for (int i = 1; i < EACH / 2; ++i) tiny(st, x.p);
                if (order && joined) ck(cudaStreamWaitEvent(st, join, 0));
            }
            if (order && !joined) ck(cudaStreamWaitEvent(st, join, 0));   // (a recording has to end with everything joined: once, behind it all)
        }) / (LAYERS * EACH);
    };
    const double chain = run(0, false), forked = run(1, false), joined = run(1, true), later = run(2, false), later_joined = run(2, true);
    std::printf("a launch in a graph, nothing to do: %.2f us in a chain; with a side stream every %d, captured first, %.2f, and %.2f where it joins again; captured second, %.2f and %.2f\n", chain,
                EACH, forked, joined, later, later_joined);
    cudaEventDestroy(fork), cudaEventDestroy(join), cudaStreamDestroy(side);
}

// ---- an Engram layer on a stage's cards
void engram(int cards) {
    constexpr int IN = 6144, OUT = ds41::EG_WIDTH, NB = IN / 32, WINDOWS = 3;
    const int share = OUT / cards;
    std::vector<int8_t> q(size_t(OUT) * IN);
    unsigned bits = 5;
    for (auto& v : q) bits = bits * 1664525u + 1013904223u, v = int8_t(int(bits >> 24) - 128 | 1);
    std::vector<__half> d(size_t(OUT) * NB);
    for (size_t i = 0; i < d.size(); ++i) d[i] = __float2half((1 + int(i * 7 % 5)) / 4096.f);
    struct Card {
        Buf<int8_t> wq;
        Buf<__half> wd;
        Buf<float> gate, ple{size_t(MAXT) * 2 * IN}, R{size_t(MAXT) * D}, mix{size_t(MAXT) * ds41::HC_MIX}, y{size_t(MAXT) * N}, full{size_t(MAXT) * OUT}, own, xd{size_t(MAXT) * NB};
        Buf<int8_t> xq{size_t(MAXT) * IN};
        Buf<unsigned long long> words{ds41::engram_words(MAXT)}, turns{size_t(ds41::TURN_PEERS)};
        Buf<unsigned> err{1}, tag{1};
        ds41::EngramTask task;
        ds41::EngramShare& s = task.share;
        cudaStream_t st = nullptr, side = nullptr;
        cudaEvent_t fork = nullptr;
        Card(const std::vector<int8_t>& a, const std::vector<__half>& b, const std::vector<float>& g, int share) : wq(a), wd(b), gate(g), own(size_t(MAXT) * share) {
            for (auto* x : {&st, &side}) ck(cudaStreamCreateWithFlags(x, cudaStreamNonBlocking));
            for (auto* x : {&fork, &task.done}) ck(cudaEventCreate(x));
            task.own = own.p, s.turns.in = turns.p, s.turns.tag = tag.p;
        }
    };
    const auto gate = normals(size_t(HC) * N);
    std::vector<std::unique_ptr<Card>> c;
    for (int k = 0; k < cards; ++k) {
        ck(cudaSetDevice(k));
        for (int p = 0; p < cards; ++p) if (p != k) { const auto e = cudaDeviceEnablePeerAccess(p, 0); if (e != cudaErrorPeerAccessAlreadyEnabled) ck(e); cudaGetLastError(); }
        c.push_back(std::make_unique<Card>(q, d, gate, share));
    }
    for (int k = 0; k < cards; ++k) {
        auto& s = c[size_t(k)]->s;
        s.card = k, s.count = cards, s.in = c[size_t(k)]->words.p, s.err = c[size_t(k)]->err.p;
        for (int p = 0; p < cards; ++p) s.peer[p] = c[size_t(p)]->words.p, s.turns.peer[p] = c[size_t(p)]->turns.p;
    }
    const auto weights = [&](Card& b) { return Q8S{b.wq.p, reinterpret_cast<uint16_t*>(b.wd.p), nullptr}; };
    unsigned tag = 0;
    for (const int T : {1, 2, 5, 6, 12, 16}) {
        double whole = 0, ahead = 0, gated = 0;
        for (const bool pending : {false, true})
            for (int window = 0; window < WINDOWS; ++window) {   // the same words again and again; the last window has the tag of the one before it, as where the tags begin again
                const auto ple = normals(size_t(T) * 2 * IN), R = normals(size_t(T) * D), mix = normals(size_t(T) * ds41::HC_MIX, .3f), y = normals(size_t(T) * N);
                if (window + 1 < WINDOWS) ++tag;
                else {
                    std::vector<turns_test::Peer> peers;
                    for (auto& b : c) peers.push_back({b->s.turns, b->err.p, b->side});
                    turns_test::again(peers, 0, "Engram share"), ++checks;
                }
                for (auto& b : c) ck(cudaSetDevice(b->gate.dev)), b->ple.put(ple), b->R.put(R), b->mix.put(mix), b->y.put(y), b->tag.put({tag});
                Card& one = *c[0];
                ck(cudaSetDevice(0));
                const ds41::HcWrite w{pending ? one.y.p : nullptr, N};
                const auto alone = [&] {
                    ds41::quantize_rows(one.ple.p + IN, 2 * IN, IN, nullptr, one.xq.p, one.xd.p, T, one.st);
                    const ds41::DenseSeg s{weights(one), one.xq.p, one.xd.p, one.full.p, OUT, IN, IN, OUT};
                    ds41::dense_rows(&s, 1, T, one.st);
                    ds41::engram_gate(one.R.p, one.mix.p, w, one.full.p, OUT, one.gate.p, T, EPS, one.st);
                };
                if (!window && !pending) whole = graph_us(one.st, 10, alone), one.R.put(R);
                alone();
                const auto want = one.R.get();
                one.R.put(R);
                const auto prepare = [&](Card& b) {
                    ds41::quantize_rows(b.ple.p + IN, 2 * IN, IN, nullptr, b.xq.p, b.xd.p, T, b.side);
                    auto m = weights(b);
                    m.q += size_t(b.s.card) * share * IN, m.d += size_t(b.s.card) * share * NB;
                    const ds41::DenseSeg s{m, b.xq.p, b.xd.p, b.own.p, share, IN, IN, share};
                    ds41::dense_rows(&s, 1, T, b.side);
                    ds41::engram_send(b.s, b.own.p, T, b.side);
                };
                std::vector<cudaEvent_t> e0(c.size()), e1(c.size()), e2(c.size());
                for (size_t k = 0; k < c.size(); ++k) {   // the first card's gate is asked for before the last card has sent
                    Card& b = *c[k];
                    ck(cudaSetDevice(int(k)));
                    for (auto* e : {&e0[k], &e1[k], &e2[k]}) ck(cudaEventCreate(e));
                    ck(cudaEventRecord(e0[k], b.side)), prepare(b), ck(cudaEventRecord(b.task.done, b.side)), ck(cudaEventRecord(e1[k], b.side));
                    ds41::engram_gate_shared(b.R.p, b.mix.p, {pending ? b.y.p : nullptr, N}, b.task, b.gate.p, T, EPS, b.st);
                    ck(cudaEventRecord(e2[k], b.st));
                }
                for (size_t k = 0; k < c.size(); ++k) {
                    Card& b = *c[k];
                    ck(cudaSetDevice(int(k))), ck(cudaStreamSynchronize(b.st));
                    float x, y2;
                    ck(cudaEventElapsedTime(&x, e0[k], e1[k])), ck(cudaEventElapsedTime(&y2, e1[k], e2[k]));
                    if (k + 1 == c.size()) ahead = x * 1000, gated = y2 * 1000;   // (nobody is behind the last card)
                    for (auto e : {e0[k], e1[k], e2[k]}) cudaEventDestroy(e);
                    ++checks;
                    if (b.err.get()[0]) throw std::runtime_error("Engram share: error bits " + std::to_string(b.err.get()[0]));
                    const auto got = b.R.get();
                    if (std::memcmp(got.data(), want.data(), want.size() * 4)) throw std::runtime_error("Engram share: T=" + std::to_string(T) + ", card " + std::to_string(k) + ": other bits than one card's own");
                    for (const auto word : b.words.get()) if (word) throw std::runtime_error("Engram share: a word was left");
                }
            }
        std::printf("  Engram, %d cards, T=%-2d: the same bits on each; a card alone %.0f us, its share %.0f beside other work, then %.0f\n", cards, T, whole, ahead, gated);
    }
    for (auto& b : c) { ck(cudaSetDevice(b->gate.dev)); for (auto x : {b->st, b->side}) cudaStreamDestroy(x); for (auto x : {b->fork, b->task.done}) cudaEventDestroy(x); }
}
float bits_of(unsigned n) { float f; std::memcpy(&f, &n, 4); return f; }
__global__ void k_slow(int cycles) { const int t = clock(); while (clock() - t < cycles); }
// The same through a stage's layers, as the engine runs them: ds41::engram_ahead decides beside which layer a part is made, on a side stream that waits for the window's; each layer has
// its two sums; one window goes behind the other without a wait, each with other rows. Two Engram layers, their rows side by side in the window's
void engram_in_layers(int cards) {
    constexpr int IN = 64, OUT = ds41::EG_WIDTH, NB = IN / 32, HI = 6, WINDOWS = 4;   // (a narrow matrix: what is asked is who makes what when)
    unsigned windows = 0;
    for (const std::vector<int>& at : {std::vector<int>{1, 4}, std::vector<int>{2, 3}, std::vector<int>{1, 2}}) {
        const int lo = at[0] == 2 ? 1 : 0, share = OUT / cards;
        struct Card {
            Buf<int8_t> wq;
            Buf<__half> wd;
            Buf<float> gate, ple{size_t(MAXT) * 2 * IN}, R{size_t(MAXT) * D}, mix{size_t(MAXT) * ds41::HC_MIX}, sum{size_t(MAXT) * N}, full{size_t(MAXT) * OUT}, xd{size_t(MAXT) * NB};
            Buf<int8_t> xq{size_t(MAXT) * IN};
            std::vector<std::unique_ptr<Buf<float>>> kept, own, d;
            std::vector<std::unique_ptr<Buf<int8_t>>> q;
            std::vector<std::unique_ptr<Buf<unsigned long long>>> words, turns;
            Buf<unsigned long long> in, ag;
            Buf<unsigned> err{1}, tag{1};
            ds41::StageRing ring;
            std::vector<ds41::EngramTask> tasks;
            cudaStream_t st = nullptr, side = nullptr;
            cudaEvent_t fork = nullptr;
            Card(const std::vector<int8_t>& a, const std::vector<__half>& b, const std::vector<float>& g, int cards) : wq(a), wd(b), gate(g), in(ds41::ring_in_words(cards)), ag(ds41::ring_ag_words()) {
                for (auto* x : {&st, &side}) ck(cudaStreamCreateWithFlags(x, cudaStreamNonBlocking));
                ck(cudaEventCreate(&fork));
            }
        };
        std::vector<int8_t> q(size_t(OUT) * IN);
        std::vector<__half> d(size_t(OUT) * NB);
        for (size_t i = 0; i < q.size(); ++i) q[i] = int8_t(int(rng() % 255) - 127);
        for (size_t i = 0; i < d.size(); ++i) d[i] = __float2half((1 + int(i * 7 % 5)) / 512.f);
        const auto gate = normals(size_t(HC) * N);
        std::vector<std::unique_ptr<Card>> c;
        for (int k = 0; k < cards; ++k) {
            ck(cudaSetDevice(k));
            c.push_back(std::make_unique<Card>(q, d, gate, cards));
            Card& b = *c.back();
            for (int w = 0; w < WINDOWS; ++w) b.kept.push_back(std::make_unique<Buf<float>>(size_t(MAXT) * D));
            for (size_t i = 0; i < at.size(); ++i) {
                b.own.push_back(std::make_unique<Buf<float>>(size_t(MAXT) * share)), b.d.push_back(std::make_unique<Buf<float>>(size_t(MAXT) * NB));
                b.q.push_back(std::make_unique<Buf<int8_t>>(size_t(MAXT) * IN)), b.words.push_back(std::make_unique<Buf<unsigned long long>>(ds41::engram_words(MAXT)));
                b.turns.push_back(std::make_unique<Buf<unsigned long long>>(size_t(ds41::TURN_PEERS)));
                ds41::EngramTask t;
                t.layer = at[i], t.rows = b.ple.p + i * IN, t.stride = 2 * IN, t.cols = IN;
                t.part = Q8S{b.wq.p + size_t(k) * share * IN, reinterpret_cast<uint16_t*>(b.wd.p) + size_t(k) * share * NB, nullptr};
                t.q = b.q.back()->p, t.d = b.d.back()->p, t.own = b.own.back()->p;
                t.share.card = k, t.share.count = cards, t.share.in = b.words.back()->p, t.share.err = b.err.p, t.share.turns.in = b.turns.back()->p, t.share.turns.tag = b.tag.p;
                ck(cudaEventCreate(&t.done));
                b.tasks.push_back(t);
            }
        }
        for (int k = 0; k < cards; ++k) {
            Card& b = *c[size_t(k)];
            b.ring.card = k, b.ring.count = cards, b.ring.in = b.in.p, b.ring.ag = b.ag.p, b.ring.err = b.err.p, b.ring.mode = ds41::RING_PAIRS;
            b.ring.next_in = c[size_t((k + 1) % cards)]->in.p, b.ring.next_ag = c[size_t((k + 1) % cards)]->ag.p;
            for (int p = 0; p < cards; ++p) {
                b.ring.peer_in[p] = c[size_t(p)]->in.p, b.ring.peer_ag[p] = c[size_t(p)]->ag.p;
                for (size_t i = 0; i < at.size(); ++i) b.tasks[i].share.peer[p] = c[size_t(p)]->words[i]->p, b.tasks[i].share.turns.peer[p] = c[size_t(p)]->turns[i]->p;
            }
        }
        for (const int T : {1, 6, 16}) {
            std::vector<std::vector<float>> ple, R;
            const auto mix = normals(size_t(T) * ds41::HC_MIX, .3f);
            for (int w = 0; w < WINDOWS; ++w) ple.push_back(normals(size_t(T) * 2 * IN)), R.push_back(normals(size_t(T) * D));
            std::vector<std::vector<float>> want;   // one card's own, window by window
            Card& one = *c[0];
            ck(cudaSetDevice(0)), one.mix.put(mix);
            for (int w = 0; w < WINDOWS; ++w) {
                one.ple.put(ple[size_t(w)]), one.R.put(R[size_t(w)]);
                for (size_t i = 0; i < at.size(); ++i) {
                    ds41::quantize_rows(one.ple.p + i * IN, 2 * IN, IN, nullptr, one.xq.p, one.xd.p, T, one.st);
                    const ds41::DenseSeg s{Q8S{one.wq.p, reinterpret_cast<uint16_t*>(one.wd.p), nullptr}, one.xq.p, one.xd.p, one.full.p, OUT, IN, IN, OUT};
                    ds41::dense_rows(&s, 1, T, one.st);
                    ds41::engram_gate(one.R.p, one.mix.p, {nullptr, N}, one.full.p, OUT, one.gate.p, T, EPS, one.st);
                }
                ck(cudaStreamSynchronize(one.st)), want.push_back(one.R.get());
            }
            std::vector<Locked> rows, streams, tags;
            for (int w = 0; w < WINDOWS; ++w) rows.emplace_back(ple[size_t(w)]), streams.emplace_back(R[size_t(w)]), tags.emplace_back(std::vector<float>{bits_of(++windows)});
            for (int k = 0; k < cards; ++k) {   // the first card is asked for all its windows before the last has begun
                Card& b = *c[size_t(k)];
                ck(cudaSetDevice(k)), b.mix.put(mix);
                for (int w = 0; w < WINDOWS; ++w) {
                    rows[size_t(w)].to(b.ple.p, b.st), streams[size_t(w)].to(b.R.p, b.st), tags[size_t(w)].to(reinterpret_cast<float*>(b.tag.p), b.st);
                    for (int l = lo; l < HI; ++l) {
                        for (const auto& t : b.tasks)
                            if (t.layer == l) ds41::engram_gate_shared(b.R.p, b.mix.p, {nullptr, N}, t, b.gate.p, T, EPS, b.st);
                        ds41::stage_sum(b.ring, b.sum.p, T, b.tag.p, 2 * l, b.st);
                        ck(cudaEventRecord(b.fork, b.st)), ck(cudaStreamWaitEvent(b.side, b.fork, 0));
                        k_slow<<<1, 32, 0, b.side>>>(600000);   // 0.4 ms: its gate would come long before the part, if it did not wait
                        ds41::engram_ahead(b.tasks.data(), int(b.tasks.size()), lo, l, T, b.side, w & 1);
                        ds41::stage_sum(b.ring, b.sum.p, T, b.tag.p, 2 * l + 1, b.st);
                    }
                    ck(cudaMemcpyAsync(b.kept[size_t(w)]->p, b.R.p, size_t(T) * D * 4, cudaMemcpyDeviceToDevice, b.st));
                }
            }
            for (int k = 0; k < cards; ++k) {
                Card& b = *c[size_t(k)];
                ck(cudaSetDevice(k)), ck(cudaStreamSynchronize(b.st)), ck(cudaStreamSynchronize(b.side));
                const std::string who = "Engram layers " + std::to_string(at[0]) + " and " + std::to_string(at[1]) + ", T=" + std::to_string(T) + ", card " + std::to_string(k);
                if (const unsigned e = b.err.get()[0]) throw std::runtime_error(who + ": error bits " + std::to_string(e));
                for (int w = 0; w < WINDOWS; ++w) {
                    ++checks;
                    const auto got = b.kept[size_t(w)]->get();
                    if (std::memcmp(got.data(), want[size_t(w)].data(), size_t(T) * D * 4)) throw std::runtime_error(who + ", window " + std::to_string(w) + ": other bits than one card's own");
                }
                for (const auto& w : b.words) for (const auto x : w->get()) if (x) throw std::runtime_error(who + ": a word was left");
            }
        }
        for (auto& b : c) { ck(cudaSetDevice(b->gate.dev)); for (auto& t : b->tasks) cudaEventDestroy(t.done); for (auto x : {b->st, b->side}) cudaStreamDestroy(x); cudaEventDestroy(b->fork); }
    }
    std::printf("  Engram in a stage's layers, %d cards: the right rows for the right layer and window\n", cards);
}
// ---- a boundary with the rounds of its mixes as a loop
void small_code(cudaStream_t st) {
    Buf<float> fn(normals(size_t(ds41::HC_MIX) * D, .02f)), scale(std::vector<float>{1.1f, .9f, 1.3f}), base(normals(ds41::HC_MIX, .5f)), norm(normals(N, .2f)), scratch(ds41::hc_scratch_floats(ROWS));
    Buf<unsigned> err(1);
    ds41::hc_prepare(scratch.p);
    for (const int T : {1, 2, 5, 12, 16, 32})
        for (int again = 0; again < 3; ++again) {
            const auto R = normals(size_t(T) * D), mix = normals(size_t(T) * ds41::HC_MIX, .3f), y = normals(size_t(T) * N);
            Buf<float> R0(R), R1(R), m0(mix), m1(mix), Y(y), x0(size_t(T) * N), x1(x0.n), d0(size_t(T) * N / 32), d1(d0.n);
            Buf<char> q0(size_t(T) * ds41::Q8_ROW), q1(q0.n);
            Buf<int8_t> t0(size_t(T) * N), t1(t0.n);
            const ds41::HcMix m{fn.p, scale.p, base.p}, once{fn.p, scale.p, base.p, true};   // (its matrix read once, FNX_DS41_WEIGHTS_ONCE)
            ds41::hc_boundary(R0.p, m0.p, {Y.p, N}, m, {norm.p, x0.p, q0.p, t0.p, d0.p}, nullptr, scratch.p, err.p, T, 1e-5f, 1e-8f, st);
            ds41::hc_boundary(R1.p, m1.p, {Y.p, N}, once, {norm.p, x1.p, q1.p, t1.p, d1.p}, nullptr, scratch.p, err.p, T, 1e-5f, 1e-8f, st, true);
            const std::string at = "a boundary with a loop, T=" + std::to_string(T) + ": ";
            same(R0, R1, at + "streams"), same(m0, m1, at + "mixing numbers"), same(x0, x1, at + "the row"), same(q0, q1, at + "its q8_1 blocks"), same(t0, t1, at + "codes"), same(d0, d1, at + "scales");
            if (err.get()[0]) throw std::runtime_error(at + "error bits");
        }
}
}  // namespace
int main() {
    try {
        int cards = 0;
        ck(cudaGetDeviceCount(&cards));
        da::init();
        da::set_fast(true), da::set_mma(true), da::set_pick(true);
        cudaStream_t st;
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        // a verdict for each part: what one of them trips over says nothing about the others
        bool failed = false;
        const auto part = [&](const char* name, auto&& run) {
            const int before = checks;
            try {
                run();
                std::printf("ds41_merge_test %s: PASS (%d checks)\n", name, checks - before);
            } catch (const std::exception& e) {
                std::printf("ds41_merge_test %s: FAILED: %s\n", name, e.what()), failed = true;
            }
        };
        part("layers", [&] { layers(st); });
        part("lean", [&] { struct Back { ~Back() { lean = false; } } back; lean = true, layers(st); });
        part("small", [&] { small_code(st); });
        if (cards == 2 || cards == 4) {
            part("engram", [&] { engram(cards), engram_in_layers(cards); });
        }
        part("gaps", [&] { ck(cudaSetDevice(0)), gaps(st); });
        ck(cudaStreamDestroy(st));
        std::printf("ds41_merge_test: %s (%d checks)\n", failed ? "FAILED" : "PASS", checks);
        if (failed) return 1;
        return 0;
    } catch (const std::exception& e) {
        std::printf("ds41_merge_test: FAILED: %s\n", e.what());
        return 1;
    }
}
