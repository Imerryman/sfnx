// FNX_DS41_MERGE against the kernels they stand for, without a model.
//
//   the first card: what stands between a layer's projections, for every kind of layer, by the separate kernels and by the merged ones, on two
//   copies of the same caches: every byte either leaves behind; then their times, and what a launch costs in a graph with and without a side stream.
#include "../src/ds41_attn.hpp"
#include "../src/ds41_kernels.hpp"
#include "../src/kernels.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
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

constexpr int SLOTS = 256, ROWS = 32, PAGES = 24, HEADS = 16, CTX = PAGES * da::PAGE, STRIDE = 16384, LANES = 3;
constexpr float EPS = 1e-5f;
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
        da::rope(s.q.p, s.rows.p, 512, HEADS, T, yarn, false, st);
        da::attention(s.q.p, w.sinks.p, s.rows.p, SLOTS, k.ratio, k.ratio ? s.picks.p : nullptr, s.part.p, s.att.p, HEADS / 8, T, st);
        da::output_input(s.att.p, s.rows.p, HEADS / 8, T, yarn, st);
        ds41::quantize_rows(s.att.p, HEADS * 512, HEADS * 512, nullptr, s.att_q.p, s.att_d.p, T, st);
    }
}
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
    if (steps & ATTENTION) da::attention_rows(s.q.p, w.sinks.p, s.rows.p, SLOTS, k.ratio, k.ratio ? s.picks.p : nullptr, s.part.p, s.att_q.p, s.att_d.p, HEADS / 8, T, st);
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
        }) / (LAYERS * EACH);
    };
    const double chain = run(0, false), forked = run(1, false), joined = run(1, true), later = run(2, false), later_joined = run(2, true);
    std::printf("a launch in a graph, nothing to do: %.2f us in a chain; with a side stream every %d, captured first, %.2f, and %.2f where it joins again; captured second, %.2f and %.2f\n", chain,
                EACH, forked, joined, later, later_joined);
    cudaEventDestroy(fork), cudaEventDestroy(join), cudaStreamDestroy(side);
}

}  // namespace
int main() {
    try {
        da::init();
        da::set_fast(true), da::set_mma(true), da::set_pick(true);
        cudaStream_t st;
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        layers(st);
        gaps(st);
        ck(cudaStreamDestroy(st));
        std::printf("ds41_merge_test: PASS (%d checks)\n", checks);
        return 0;
    } catch (const std::exception& e) {
        std::printf("ds41_merge_test: FAILED: %s\n", e.what());
        return 1;
    }
}
