// The last stage's own count of a window's kept words (FNX_DS41_CARD_DRAFT, src/ds41_card_count.cuh) on a stage's four cards, without a model: each card's best words in its own memory, the first card's kernel over
// them, and the host's walk over the same words (which tools/ds41_session_test.cpp holds to the decoder).
//   1. every stream's request the same, but for 1 in 1,000 at the most, where a last bit may decide (exp is not the host's): streams that draw at all kinds of temperatures and cuts, that take the best word, whose reply is given beforehand; level words on both sides of the cards' borders, and zeros of
//      both signs, which a card has in another order than the host
//   2. a count that is made wrong on purpose, one row too few, one too many or another word, and only that stream's
//   3. what a draft writes into its lanes' rings: put aside, and back for some of the lanes. Every byte of all rings as it has to be
//   4. us of the kernels, by rows
//   ds41_card_count_test [WINDOWS]     four visible cards of one socket
#include "../src/ds41_card_count.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
using namespace fnx;
using namespace fnx::ds41;
namespace {
void cu(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template <class T> T* dev(size_t n) { T* p = nullptr; cu(cudaMalloc(&p, n * sizeof(T))), cu(cudaMemset(p, 0, n * sizeof(T))); return p; }
constexpr int CARDS = 4, WORDS = VOCAB / CARDS;
struct Card { float* v; int* id; };
struct Window {
    CardCount c{};
    std::vector<std::pair<float, int>> best[CARDS][MAXT];   // each card's 64 of a row, in order
};
struct Test {
    std::mt19937_64 g{20261224};
    std::vector<Card> card;
    CardCount *ask = nullptr, *ask_host = nullptr;
    DsReq* out = nullptr;
    cudaStream_t st = nullptr;
    long windows = 0, streams = 0, drawn = 0, kept = 0, fewer = 0, more = 0, differ = 0;
    int below(int n) { return int(g() % uint64_t(n)); }
    double unit() { return double(g() >> 12) / 4503599627370496.0; }
    template <class... V> double pick(V... v) { const double all[] = {double(v)...}; return all[below(int(sizeof...(v)))]; }

    static bool before(const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); }
    static bool on_card(const std::pair<float, int>& a, const std::pair<float, int>& b) {   // as top_tokens orders them (topk.cuh): by their bits, so +0 before -0
        if (a.first == 0.f && b.first == 0.f && std::signbit(a.first) != std::signbit(b.first)) return !std::signbit(a.first);
        return before(a, b);
    }
    Window make(bool draws, int most_rows) {
        Window w;
        auto& c = w.c;
        c.lanes = 1 + below(DS_LANES);
        for (int l = 0; l < c.lanes; ++l) {
            auto& s = c.lane[l];
            s.lane = l, s.pos = below(100000), s.r0 = c.rows, s.rows = 1 + below(std::max(1, std::min(6, most_rows - c.rows - (c.lanes - l - 1))));
            s.temperature = draws ? float(pick(0, 0.3, 0.6, 1, 1, 1.7)) : 0.f, s.top_p = float(pick(1, 0.95, 0.3)), s.min_p = float(pick(0, 0, 0.05, 0.3)), s.top_k = int(pick(0, 0, 1, 5, 40, 64, 200));
            s.log_min_p = s.min_p > 0.f ? std::log(s.min_p) : 0.f;
            c.rows += s.rows;
        }
        for (int t = 0; t < c.rows; ++t) {
            const double steep = pick(0.2, 1, 3, 40), step = pick(0.125, 0.001);
            const bool zeros = below(5) == 0;
            for (int k = 0; k < CARDS; ++k) {
                auto& b = w.best[k][t];
                std::vector<int> ids;   // half of them at the card's border, where a level word on the next card stands beside it
                while (ids.size() < COUNT_BEST) {
                    const int id = k * WORDS + (below(2) ? below(WORDS) : below(2) ? below(40) : WORDS - 1 - below(40));
                    if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
                }
                // some rows have zeros of both signs among their best words: a few words above them, all others below. Fewer than 64 a row over all cards: where the last place falls among them, card and host may take others
                const int above = below(4), none = zeros ? below(10) : 0;
                for (int i = 0; i < int(ids.size()); ++i) {
                    float x = float(std::round(-steep * std::log(1.0 - unit()) / step) * step);
                    if (zeros) x = i < none ? (below(2) ? 0.f : -0.f) : i < none + above ? x + float(step) : -x - float(step);
                    b.emplace_back(x, ids[size_t(i)]);
                }
                std::sort(b.begin(), b.end(), on_card);
            }
            c.given[t] = -1, c.draw[t] = unit();
        }
        for (int l = 0; l < c.lanes; ++l) {
            const auto& s = c.lane[l];
            c.word[s.r0] = below(VOCAB);
            for (int a = 1; a < s.rows; ++a) c.word[s.r0 + a] = below(6) ? w.best[below(CARDS)][s.r0 + a - 1][size_t(below(2))].second : below(VOCAB);
            if (below(4) == 0)   // a reply given beforehand: its words, as many as it has left
                for (int a = 0, n = 1 + below(s.rows); a < n; ++a) c.given[s.r0 + a] = a + 1 < s.rows && below(4) ? c.word[s.r0 + a + 1] : below(VOCAB);
        }
        return w;
    }
    void put(const Window& w, int each) {
        for (int k = 0; k < CARDS; ++k) {
            std::vector<float> v(size_t(MAXT) * each);
            std::vector<int> id(v.size());
            for (int t = 0; t < w.c.rows; ++t)
                for (int i = 0; i < each; ++i) v[size_t(t) * each + size_t(i)] = w.best[k][t][size_t(i)].first, id[size_t(t) * each + size_t(i)] = w.best[k][t][size_t(i)].second;
            cu(cudaSetDevice(k)), cu(cudaMemcpy(card[size_t(k)].v, v.data(), v.size() * 4, cudaMemcpyHostToDevice)), cu(cudaMemcpy(card[size_t(k)].id, id.data(), id.size() * 4, cudaMemcpyHostToDevice)), cu(cudaDeviceSynchronize());
        }
        cu(cudaSetDevice(0)), *ask_host = w.c, cu(cudaMemcpy(ask, ask_host, sizeof(CardCount), cudaMemcpyHostToDevice)), cu(cudaDeviceSynchronize());
    }
    CardLists lists(int each) const {
        CardLists in;
        in.cards = CARDS, in.each = each;
        for (int k = 0; k < CARDS; ++k) in.v[k] = card[size_t(k)].v, in.id[k] = card[size_t(k)].id;
        return in;
    }
    std::vector<DsReq> host(const Window& w, int each) const {
        RowSays says[MAXT];
        std::vector<DsReq> r;
        for (const auto* s = w.c.lane; s < w.c.lane + w.c.lanes; ++s) {
            for (int a = 0; a < s->rows; ++a) {
                std::vector<std::pair<float, int>> all;
                for (int k = 0; k < CARDS; ++k) all.insert(all.end(), w.best[k][s->r0 + a].begin(), w.best[k][s->r0 + a].begin() + each);
                std::sort(all.begin(), all.end(), before);
                const int n = std::min(COUNT_BEST, CARDS * each);
                float v[COUNT_BEST];
                int id[COUNT_BEST];
                double e1[COUNT_BEST], e2[COUNT_BEST], p[COUNT_BEST];
                const double inv = 1.0 / s->temperature;
                for (int i = 0; i < n; ++i) v[i] = all[size_t(i)].first, id[i] = all[size_t(i)].second;
                for (int i = 0; i < n; ++i) e1[i] = std::exp((double) v[i] - v[0]), e2[i] = std::exp(v[i] * inv - v[0] * inv);
                says[s->r0 + a] = card_row(*s, v, id, n, a, w.c.word + s->r0, w.c.given + s->r0, w.c.draw + s->r0, e1, e2, p);
            }
            int word;
            const int n = card_kept(*s, says, &word);
            r.push_back({s->lane, s->pos + n - 1, word});
        }
        return r;
    }
    std::vector<DsReq> count(int each, int lanes) {
        card_count(ask, lists(each), out, st);
        std::vector<DsReq> r(static_cast<size_t>(lanes));
        cu(cudaStreamSynchronize(st)), cu(cudaMemcpy(r.data(), out, r.size() * sizeof(DsReq), cudaMemcpyDeviceToHost));
        return r;
    }
    // the rings of six lanes, full of anything: a draft's rows put aside, written over as a draft does, put back for some lanes
    void rings() {
        const size_t windows_in = size_t(DS_LANES) * DS_BLOCKS * DS_RING;
        std::vector<ds41_attn::Window> was(windows_in), got(windows_in);
        for (auto& w : was) for (size_t i = 0; i < sizeof w; i += 4) { const unsigned x = unsigned(g()); std::memcpy(reinterpret_cast<char*>(&w) + i, &x, 4); }
        auto* ring = dev<ds41_attn::Window>(windows_in);
        ds41_attn::Window* others[CARDS] = {ring};   // (the other cards' rings, for every second round: equal before a draft, and behind the kernel again)
        for (int k = 1; k < CARDS; ++k) cu(cudaSetDevice(k)), others[k] = dev<ds41_attn::Window>(windows_in);
        cu(cudaSetDevice(0));
        auto* lanes = dev<DsLane>(DS_LANES);
        const RingKeep keep{dev<ds41_attn::Window>(size_t(DS_LANES) * DS_BLOCKS * DS_BLOCK), dev<int>(DS_LANES)};
        std::vector<DsLane> at{size_t(DS_LANES)};
        for (int l = 0; l < DS_LANES; ++l) for (int b = 0; b < DS_BLOCKS; ++b) at[size_t(l)].ring[b] = ring + (l * DS_BLOCKS + b) * DS_RING;
        cu(cudaMemcpy(lanes, at.data(), at.size() * sizeof(DsLane), cudaMemcpyHostToDevice));
        long back = 0, stays = 0;
        std::vector<float> us[3];
        cudaEvent_t e0, e1;
        cu(cudaEventCreate(&e0)), cu(cudaEventCreate(&e1));
        for (int round = 0; round < 400; ++round) {
            std::vector<int> all{0, 1, 2, 3, 4, 5};
            std::shuffle(all.begin(), all.end(), g);
            const int L = 1 + below(DS_LANES);
            std::vector<DsReq> rq;
            for (int l = 0; l < L; ++l) rq.push_back({all[size_t(l)], round % 3 ? below(200000) : DS_RING * (1 + below(700)) - 1 - below(8), 5});   // (often across the ring's end)
            RingLanes which{};
            for (const auto& r : rq) if (below(2)) which.lane[which.n++] = r.lane;
            cu(cudaMemcpy(ring, was.data(), windows_in * sizeof(was[0]), cudaMemcpyHostToDevice)), cu(cudaMemcpy(out, rq.data(), rq.size() * sizeof(DsReq), cudaMemcpyHostToDevice)), cu(cudaDeviceSynchronize());
            float ms;
            cu(cudaEventRecord(e0, st)), ring_keep(lanes, out, L, keep, st), cu(cudaEventRecord(e1, st)), cu(cudaEventSynchronize(e1)), cu(cudaEventElapsedTime(&ms, e0, e1)), us[0].push_back(ms * 1000);
            RingCards on;
            on.cards = round % 2 ? CARDS : 1, std::copy(others, others + CARDS, on.rings);
            auto want = was, there = was;
            for (const auto& r : rq)
                for (int b = 0; b < DS_BLOCKS; ++b)
                    for (int i = 1; i <= DS_BLOCK; ++i) {   // the draft
                        const size_t w = size_t((r.lane * DS_BLOCKS + b) * DS_RING + (r.pos + i) % DS_RING);
                        cu(cudaMemsetAsync(ring + w, 0x5a, sizeof(was[0]), st));
                        std::memset(&there[w], 0x5a, sizeof(was[0]));
                        const bool put = std::find(which.lane, which.lane + which.n, r.lane) != which.lane + which.n;
                        if (!put) std::memset(&want[w], 0x5a, sizeof(was[0]));
                        back += put, stays += !put;
                    }
            for (int k = 1; k < on.cards; ++k)   // (a copy from ordinary memory comes back before it is all there: without the wait its end lands on top of what the kernel has put back)
                cu(cudaSetDevice(k)), cu(cudaMemcpy(others[k], there.data(), windows_in * sizeof(was[0]), cudaMemcpyHostToDevice)), cu(cudaDeviceSynchronize());
            cu(cudaSetDevice(0));
            const DsReq other{0, 0, 0};   // (by then another window's requests lie where these did)
            cu(cudaMemcpyAsync(out, &other, sizeof other, cudaMemcpyHostToDevice, st));
            cu(cudaEventRecord(e0, st)), ring_back(on, which, keep, st), cu(cudaEventRecord(e1, st)), cu(cudaEventSynchronize(e1)), cu(cudaEventElapsedTime(&ms, e0, e1));
            if (which.n) us[on.cards == 1 ? 1 : 2].push_back(ms * 1000);
            for (int k = 0; k < on.cards; ++k) {
            cu(cudaMemcpy(got.data(), others[k], windows_in * sizeof(was[0]), cudaMemcpyDeviceToHost));
            for (size_t w = 0; w < windows_in; ++w)
                if (std::memcmp(&got[w], &want[w], sizeof got[w])) throw std::runtime_error("rings, round " + std::to_string(round) + ", card " + std::to_string(k) + ": lane " + std::to_string(w / (DS_BLOCKS * DS_RING)) + ", block " + std::to_string(w / DS_RING % DS_BLOCKS) +
                                                                                           ", place " + std::to_string(w % DS_RING) + " is not what it has to be, but " + (!std::memcmp(&got[w], &there[w], sizeof got[w]) ? "as the draft left it" : !std::memcmp(&got[w], &was[w], sizeof got[w]) ? "as before it" : "neither that before the draft nor what it wrote"));
            }
        }
        for (auto& v : us) std::nth_element(v.begin(), v.begin() + long(v.size() / 2), v.end());
        std::printf("the lanes' rings: %ld rows put back behind a draft and %ld left as it wrote them, every byte of all others untouched; put aside in %.1f us, back in %.1f, on four cards in %.1f\n", back, stays, us[0][us[0].size() / 2], us[1][us[1].size() / 2], us[2][us[2].size() / 2]);
    }
    void run(int most) {
        int n = 0;
        cu(cudaGetDeviceCount(&n));
        if (n != CARDS) throw std::runtime_error("four visible cards of one socket");
        for (int k = 0; k < CARDS; ++k) {
            cu(cudaSetDevice(k));
            for (int p = 0; p < CARDS; ++p) if (p != k) { const auto e = cudaDeviceEnablePeerAccess(p, 0); if (e != cudaErrorPeerAccessAlreadyEnabled) cu(e); cudaGetLastError(); }
            card.push_back({dev<float>(size_t(MAXT) * COUNT_BEST), dev<int>(size_t(MAXT) * COUNT_BEST)});
        }
        cu(cudaSetDevice(0));
        ask = dev<CardCount>(1), out = dev<DsReq>(DS_LANES), cu(cudaHostAlloc(&ask_host, sizeof(CardCount), cudaHostAllocPortable)), cu(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        for (int i = 0; i < most; ++i) {
            const bool draws = i % 4 != 0;
            const int each = draws ? COUNT_BEST : 1;
            Window w = make(draws, MAXT);
            const bool wrong = i % 50 == 7;
            w.c.wrong = wrong ? 1 + i / 50 % 3 : CARD_RIGHT;
            put(w, each);
            const auto want = host(w, each), got = count(each, w.c.lanes);
            if (wrong) fewer += got[0].pos < want[0].pos, more += got[0].pos > want[0].pos;
            for (size_t l = 0; l < want.size(); ++l) {
                const bool same = want[l].lane == got[l].lane && want[l].pos == got[l].pos && want[l].anchor == got[l].anchor;
                if (same == (wrong && l == 0)) {
                    const std::string what = "window " + std::to_string(i) + ", stream " + std::to_string(l) + " of " + std::to_string(w.c.lanes) + ", temperature " + std::to_string(w.c.lane[l].temperature) + (wrong && l == 0 ? ", counted wrong on purpose" : "") +
                                             ": the card asks for " + std::to_string(got[l].pos) + " / " + std::to_string(got[l].anchor) + ", the host for " + std::to_string(want[l].pos) + " / " + std::to_string(want[l].anchor);
                    if (same || got[l].lane != want[l].lane) throw std::runtime_error(what);   // (a wrong count that is right, or another lane's: no last bit does that)
                    if (++differ <= 5) std::printf("  differs: %s\n", what.c_str());
                }
                ++streams, drawn += w.c.lane[l].temperature > 0.f, kept += want[l].pos - w.c.lane[l].pos;
            }
            ++windows;
        }
        std::printf("%ld windows, %ld streams (%ld that draw), %ld drafts kept: %ld requests are not the host's, but for those made wrong on purpose (%ld a row short, %ld a row over)\n", windows, streams, drawn, kept, differ, fewer, more);
        if (differ * 1000 >= streams) throw std::runtime_error(std::to_string(differ) + " of " + std::to_string(streams) + " requests differ: 1 in 1,000 is the limit");
        if (most >= 5000 && (!fewer || !more)) throw std::runtime_error("no count was made a row too short or too long");
        rings();
        cudaEvent_t a, b;
        cu(cudaEventCreate(&a)), cu(cudaEventCreate(&b));
        for (const bool draws : {true, false})
            for (const int rows : {2, 4, 6, 8, 12, 16}) {
                Window w;
                do w = make(draws, rows); while (w.c.rows != rows);
                put(w, draws ? COUNT_BEST : 1);
                std::vector<float> us;
                for (int i = 0; i < 60; ++i) {
                    float ms;
                    cu(cudaEventRecord(a, st)), card_count(ask, lists(draws ? COUNT_BEST : 1), out, st), cu(cudaEventRecord(b, st)), cu(cudaEventSynchronize(b)), cu(cudaEventElapsedTime(&ms, a, b)), us.push_back(ms * 1000);
                }
                std::nth_element(us.begin(), us.begin() + 30, us.end());
                std::printf("  %2d rows, %s: %.1f us\n", rows, draws ? "64 words a row and card" : "the best word alone", us[30]);
            }
        std::printf("ds41_card_count_test: PASS (%ld checks)\n", streams);
    }
};
}  // namespace
int main(int argc, char** argv) {
    try {
        Test().run(argc > 1 ? std::stoi(argv[1]) : 20000);
        return 0;
    } catch (const std::exception& e) {
        std::printf("ds41_card_count_test: FAILED: %s\n", e.what());
        return 1;
    }
}
