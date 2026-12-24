// FNX_DS41_SCORE_SHARE against one card's own scores and picks, on a stage's two or four cards and without a model: a source layer's picks, layer 20's blocks
// and a later layer's picks among them, for windows whose rows see from none to 262,144 keys, side by side too, with keys that repeat by the hundred so that
// scores tie. The same ids in the same places on every card. Then the times.
//   ds41_pick_share_test 2|4     that many visible cards of one socket
#include "../src/ds41_attn.hpp"
#include "../src/model.hpp"
#include "ds41_turns_again.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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
    explicit Buf(size_t count) : n(count) { ck(cudaMalloc(&p, n * sizeof(T))), ck(cudaMemset(p, 0, n * sizeof(T))), ck(cudaDeviceSynchronize()); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    void put(const std::vector<T>& v) { ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)), ck(cudaDeviceSynchronize()); }
    std::vector<T> get(size_t count) const { std::vector<T> v(count); ck(cudaDeviceSynchronize()), ck(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
constexpr int CTX = 262144, CAND = 16384, ROWS = MAXT;
int compared = 0;
__global__ void k_window(unsigned* tag) { if (!threadIdx.x) ++*tag; }   // a graph that runs again is another window: its turns are new
struct Card {
    Buf<da::IndexKey> keys{size_t(CTX)};
    Buf<da::IndexKey*> pages{size_t(CTX / da::PAGE)};
    Buf<da::Row> rows{size_t(ROWS)};
    Buf<float> q{size_t(ROWS) * 4096}, w{size_t(ROWS) * 32}, scores{size_t(ROWS) * CTX}, among{size_t(ROWS) * CAND}, bs{size_t(ROWS) * CTX / 8};
    Buf<int> seen{size_t(ROWS)}, nb{size_t(ROWS)}, picks{size_t(ROWS) * 512}, blocks{size_t(ROWS) * 2048}, entries{size_t(ROWS) * CAND}, later{size_t(ROWS) * 512};
    Buf<unsigned long long> in{da::pick_share_words(ROWS)}, local{da::pick_share_local(ROWS)};
    Buf<unsigned> err{1}, tag{1};
    Buf<unsigned long long> turns{size_t(ds41::TURN_PEERS)};
    int use = 0;   // another one for each call
    Buf<char> room{size_t(ROWS) * da::PICK_SCRATCH};
    da::PickShare share;
    cudaStream_t st = nullptr;
    Card() { ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); }
};
using Cards = std::vector<std::unique_ptr<Card>>;
template <class F> void each(Cards& c, F f) { for (int k = 0; k < int(c.size()); ++k) ck(cudaSetDevice(k)), f(*c[size_t(k)], k); }
// a source layer; layer 20's choice of blocks (ratio 1); a later layer's picks among them
void source(Card& b, int ratio, int T, bool together, int set) {
    if (together) da::index_scores_share(b.q.p, b.w.p, b.rows.p, ratio, nullptr, nullptr, b.scores.p, CTX, T, b.share, b.st), da::top_share(b.scores.p, nullptr, b.seen.p, CTX, 512, b.picks.p, T, b.share, set, b.use++, false, b.st);
    else da::index_scores_raw(b.q.p, b.w.p, b.rows.p, ratio, nullptr, nullptr, b.scores.p, CTX, T, b.st), da::top(b.scores.p, nullptr, b.seen.p, CTX, 512, b.picks.p, T, b.st, false, b.room.p);
}
void choice(Card& b, int T, bool together, int set) {
    if (together) da::candidate_scores_share(b.scores.p, b.rows.p, b.bs.p, b.nb.p, CTX, CTX / 8, T, b.share, b.st), da::top_share(b.bs.p, nullptr, b.nb.p, CTX / 8, 2048, b.blocks.p, T, b.share, set, b.use++, true, b.st);
    else da::candidate_scores(b.scores.p, b.rows.p, b.bs.p, b.nb.p, CTX, CTX / 8, T, b.st), da::top(b.bs.p, nullptr, b.nb.p, CTX / 8, 2048, b.blocks.p, T, b.st, false, b.room.p);
    da::candidate_expand_wide(b.blocks.p, b.rows.p, b.entries.p, b.nb.p, T, b.st);
}
void later(Card& b, int T, bool together, int set) {
    if (together) da::index_scores_share(b.q.p, b.w.p, b.rows.p, 1, b.entries.p, b.nb.p, b.among.p, CAND, T, b.share, b.st), da::top_share(b.among.p, b.entries.p, b.nb.p, CAND, 512, b.later.p, T, b.share, set, b.use++, false, b.st);
    else da::index_scores_raw(b.q.p, b.w.p, b.rows.p, 1, b.entries.p, b.nb.p, b.among.p, CAND, T, b.st), da::top(b.among.p, b.entries.p, b.nb.p, CAND, 512, b.later.p, T, b.st);
}
void run(int cards) {
    std::mt19937 rng(20261223);
    std::normal_distribution<float> normal;
    Cards c;
    for (int k = 0; k < cards; ++k) {
        ck(cudaSetDevice(k));
        for (int p = 0; p < cards; ++p) if (p != k) { const auto e = cudaDeviceEnablePeerAccess(p, 0); if (e != cudaErrorPeerAccessAlreadyEnabled) ck(e); cudaGetLastError(); }
        da::init();
        c.push_back(std::make_unique<Card>());
    }
    da::set_fast(true), da::set_mma(true), da::set_pick(true);
    each(c, [&](Card& b, int k) {
        std::vector<da::IndexKey*> pages;
        for (int i = 0; i < CTX / da::PAGE; ++i) pages.push_back(b.keys.p + size_t(i) * da::PAGE);
        b.pages.put(pages);
        b.share.card = k, b.share.count = cards, b.share.rows = ROWS, b.share.in = b.in.p, b.share.local = b.local.p, b.share.err = b.err.p;
        b.share.turns.in = b.turns.p, b.share.turns.tag = b.tag.p;
        for (int p = 0; p < cards; ++p) b.share.peer[p] = c[size_t(p)]->in.p, b.share.turns.peer[p] = c[size_t(p)]->turns.p;
    });
    const auto keys = [&](int distinct) {   // distinct keys, then the same ones again
        std::vector<da::IndexKey> some(static_cast<size_t>(distinct)), all(static_cast<size_t>(CTX));
        for (auto& x : some) {
            for (auto& v : x.code) v = uint8_t(rng() >> 9);
            for (auto& v : x.scale) v = uint8_t(122 + rng() % 5);
        }
        for (int i = 0; i < CTX; ++i) all[size_t(i)] = some[size_t(i) < some.size() ? size_t(i) : rng() % some.size()];
        each(c, [&](Card& b, int) { b.keys.put(all); });
    };
    const auto draw = [&](const std::vector<int>& pos, int ratio) {
        const int T = int(pos.size());
        std::vector<float> q(size_t(T) * 4096), w(size_t(T) * 32);
        for (auto& x : q) x = normal(rng);
        for (auto& x : w) x = normal(rng);
        std::vector<int> seen;
        for (const int p : pos) seen.push_back((p + 1) / ratio);
        each(c, [&](Card& b, int) {
            std::vector<da::Row> rows;
            for (const int p : pos) rows.push_back({p, nullptr, nullptr, nullptr, nullptr, b.pages.p});
            b.rows.put(rows), b.q.put(q), b.w.put(w), b.seen.put(seen);
        });
    };
    int checks = 0;
    const auto compare = [&](const std::vector<int>& pos, int ratio, const std::string& what) {
        const int T = int(pos.size());
        draw(pos, ratio);
        ck(cudaSetDevice(0));
        Card& one = *c[0];
        source(one, ratio, T, false, 0);
        if (ratio == 1) choice(one, T, false, 1), later(one, T, false, 0);
        const auto picks = one.picks.get(size_t(T) * 512), blocks = one.blocks.get(size_t(T) * 2048), among = one.later.get(size_t(T) * 512);
        const std::vector<int> none(size_t(ROWS) * 2048, -7);
        each(c, [&](Card& b, int) { b.picks.put({none.begin(), none.begin() + ROWS * 512}), b.later.put({none.begin(), none.begin() + ROWS * 512}), b.blocks.put(none); });
        each(c, [&](Card& b, int) { source(b, ratio, T, true, 0); if (ratio == 1) choice(b, T, true, 1); });
        if (ratio == 1) {
            each(c, [](Card& b, int) { ck(cudaStreamSynchronize(b.st)); });   // (a layer's sums stand between two uses of a set)
            each(c, [&](Card& b, int) { later(b, T, true, 0); });
        }
        each(c, [&](Card& b, int k) {
            const std::string at = what + ", ratio " + std::to_string(ratio) + ", T=" + std::to_string(T) + ", card " + std::to_string(k) + ": ";
            ck(cudaStreamSynchronize(b.st));
            if (const unsigned e = b.err.get(1)[0]) throw std::runtime_error(at + "error bits " + std::to_string(e));
            const auto same = [&](const std::vector<int>& x, const std::vector<int>& y, const char* of) {
                ++checks;
                for (size_t i = 0; i < x.size(); ++i)
                    if (x[i] != y[i]) throw std::runtime_error(at + of + " differ, first in row " + std::to_string(i / (x.size() / size_t(T))) + " at " + std::to_string(i % (x.size() / size_t(T))) + ": " + std::to_string(y[i]) + " for " + std::to_string(x[i]));
            };
            same(picks, b.picks.get(picks.size()), "picks");
            if (ratio == 1) same(blocks, b.blocks.get(blocks.size()), "blocks"), same(among, b.later.get(among.size()), "picks among the blocks");
        });
    };
    for (const int distinct : {CTX, 1500, 1}) {
        keys(distinct);
        const std::string what = std::to_string(distinct) + " different keys";
        for (const int ratio : {1, 2}) {
            for (const int p : {0, 1, 100, 511, 4094, 4095, 4096, 4127, 8190, 8191, 8200, 16000, 16384, 66000, 131071, 133001, 262000, 262143}) compare({p}, ratio, what + ", row " + std::to_string(p));
            compare({133000, 133001, 133002, 133003, 133004, 133005}, ratio, what + ", six rows of a lane");
            compare({900, 133000}, ratio, what + ", a short lane and a long one"), compare({133000, 133001, 133002, 600, 601, 602, 603, 604}, ratio, what + ", drafts of both");
            compare({70000, 70001, 70002, 70003, 70004, 70005, 12, 13, 14, 5000, 5001}, ratio, what + ", three lanes");
            compare({5, 262100, 4095, 70000, 4096, 1023, 9000, 131000, 40000, 40001, 200000, 3, 16383, 16384, 65535, 65536}, ratio, what + ", sixteen lanes");
        }
    }
    {   // the tags begin again: the last comparison's picks had this tag and this use, too
        std::vector<turns_test::Peer> peers;
        for (auto& b : c) peers.push_back({b->share.turns, b->err.p, b->st});
        turns_test::again(peers, c[0]->use - 1, "picks"), ++checks;
        each(c, [](Card& b, int) { --b.use; });
        compare({5, 262100, 4095, 70000, 4096, 1023, 9000, 131000, 40000, 40001, 200000, 3, 16383, 16384, 65535, 65536}, 2, "the same turn again");
    }
    each(c, [](Card& b, int) { for (const auto* w : {&b.in, &b.local}) for (const auto x : w->get(w->n)) if (x) throw std::runtime_error("a word was left behind"); });
    std::printf("%d cards: %d comparisons, the same picks\n", cards, checks);
    compared = checks;
    // times in a graph, the slowest card's: a source layer, layer 20 whole, a later layer
    keys(CTX);
    for (const int p : {2100, 16000, 66000, 133000, 262000}) {
        std::string line;
        for (const int T : {1, 6, 12}) {
            std::vector<int> pos;
            for (int t = 0; t < T; ++t) pos.push_back(p + t);
            draw(pos, 1);
            double us[3][2];
            for (int layer = 0; layer < 3; ++layer)
                for (int way = 0; way < 2; ++way) {
                    constexpr int CALLS = 4, REPS = 12;
                    std::vector<cudaGraphExec_t> x(c.size());
                    std::vector<cudaEvent_t> a(c.size()), z(c.size());
                    each(c, [&](Card& b, int k) {
                        cudaGraph_t g;
                        ck(cudaStreamBeginCapture(b.st, cudaStreamCaptureModeThreadLocal));
                        k_window<<<1, 32, 0, b.st>>>(b.tag.p);
                        for (int i = 0; i < CALLS; ++i) {   // (each call the other set of words than the one before)
                            if (layer < 2) source(b, 1, T, way, layer == 1 ? 0 : i & 1);
                            if (layer == 1) choice(b, T, way, 1);
                            if (layer == 2) later(b, T, way, i & 1);
                        }
                        ck(cudaStreamEndCapture(b.st, &g)), ck(cudaGraphInstantiate(&x[size_t(k)], g, 0)), ck(cudaGraphDestroy(g));
                        ck(cudaEventCreate(&a[size_t(k)])), ck(cudaEventCreate(&z[size_t(k)]));
                    });
                    for (int i = -2; i < REPS; ++i) each(c, [&](Card& b, int k) { if (!i) ck(cudaEventRecord(a[size_t(k)], b.st)); ck(cudaGraphLaunch(x[size_t(k)], b.st)); });
                    float most = 0;
                    each(c, [&](Card& b, int k) {
                        float ms = 0;
                        ck(cudaEventRecord(z[size_t(k)], b.st)), ck(cudaEventSynchronize(z[size_t(k)])), ck(cudaEventElapsedTime(&ms, a[size_t(k)], z[size_t(k)]));
                        most = std::max(most, ms);
                        cudaEventDestroy(a[size_t(k)]), cudaEventDestroy(z[size_t(k)]), cudaGraphExecDestroy(x[size_t(k)]);
                        if (const unsigned e = b.err.get(1)[0]) throw std::runtime_error("times: error bits " + std::to_string(e));
                    });
                    us[layer][way] = 1000. * most / (CALLS * REPS);
                }
            char text[160];
            std::snprintf(text, sizeof text, "; T=%d: %.0f -> %.0f, layer 20 %.0f -> %.0f, among the blocks %.0f -> %.0f", T, us[0][0], us[0][1], us[1][0], us[1][1], us[2][0], us[2][1]);
            line += text;
        }
        std::printf("  %d cards, %6d rows seen, us%s\n", cards, p, line.c_str());
    }
    // ---- what must not go on. A score that is no number flags the card that made it; its list goes out without it, and nobody waits
    const std::vector<int> long_ones{133000, 133001, 133002, 133003, 133004, 133005};
    const auto flags = [&] { std::vector<unsigned> e; each(c, [&](Card& b, int) { ck(cudaStreamSynchronize(b.st)), e.push_back(b.err.get(1)[0]); }); return e; };
    draw(long_ones, 1);
    each(c, [&](Card& b, int k) {
        if (!k) { std::vector<float> w = b.w.get(b.w.n); w[size_t(2) * 32] = NAN; b.w.put(w); }   // (one weight of the third row, on the first card alone)
        source(b, 1, int(long_ones.size()), true, 0);
    });
    const auto odd = flags();
    if (odd[0] != 2u || std::any_of(odd.begin() + 1, odd.end(), [](unsigned e) { return e; })) throw std::runtime_error("a score that is no number: its card has to be flagged for it, and no other");
    each(c, [](Card& b, int) { b.err.put({0u}); for (auto* w : {&b.in, &b.local}) ck(cudaMemset(w->p, 0, w->n * sizeof(*w->p))); ck(cudaDeviceSynchronize()); });
    // One card stays away, before the longest lists there are: ten seconds once, not for every word or launch
    draw(long_ones, 1);
    const auto t0 = std::chrono::steady_clock::now();
    each(c, [&](Card& b, int k) {
        if (k + 1 == cards) return;
        source(b, 1, int(long_ones.size()), true, 0), choice(b, int(long_ones.size()), true, 1), later(b, int(long_ones.size()), true, 0);
    });
    const auto gone = flags();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    for (int k = 0; k + 1 < cards; ++k) if (!(gone[size_t(k)] & 1u)) throw std::runtime_error("card " + std::to_string(k) + " did not notice that one never came");
    if (s < 8 || s > 13) throw std::runtime_error("three picks without one card took " + std::to_string(s) + " s, not the 10 of one wait");
    // flagged for something else before it: nobody waits at all
    each(c, [](Card& b, int) { b.err.put({2u}); });
    const auto t1 = std::chrono::steady_clock::now();
    each(c, [&](Card& b, int k) { if (k + 1 < cards) source(b, 1, int(long_ones.size()), true, 0); });
    const auto known = flags();
    const double at_once = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    if (at_once > 1 || std::any_of(known.begin(), known.end(), [](unsigned e) { return e != 2u; })) throw std::runtime_error("flagged cards waited " + std::to_string(at_once) + " s for one that never comes");
    compared += 4;
    std::printf("  %d cards: one that never comes ends three picks after %.1f s, or at once where the cards are flagged already; a score that is no number flags its card\n", cards, s);
    each(c, [](Card& b, int) { cudaStreamDestroy(b.st); });
}
}  // namespace
int main(int argc, char** argv) {
    try {
        int devices = 0;
        ck(cudaGetDeviceCount(&devices));
        const int cards = argc == 2 ? std::atoi(argv[1]) : 0;
        if ((cards != 2 && cards != 4) || devices != cards) throw std::runtime_error("ds41_pick_share_test 2|4, with that many visible cards");
        run(cards);
        std::printf("ds41_pick_share_test: PASS (%d checks)\n", compared);
        return 0;
    } catch (const std::exception& e) {
        std::printf("ds41_pick_share_test: FAILED: %s\n", e.what());
        return 1;
    }
}
