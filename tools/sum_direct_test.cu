// The sums straight to every card (src/sum_direct.hpp, FNX_RING_DIRECT=1) on NCARD cards, without a model:
//   values   plain rows and routed experts', any number of rows after any other on the same buffers: every card holds the
//            same bits, each the true sum within the rounding of its parts, and no error
//   range    a part past fp16's range, a sum past it whose parts are not, an inf, a NaN, on each card and in each card's
//            chunk: some card says so (error bit 2), none waits, and the buffers are fit for the next sum
//   lost     a card that does not take part: the others end in the words' time with error bit 1, and at once after that; its
//            own part coming late leaves words in their buffers, which a clear takes away: then the sums are right again
//   dealt    (FNX_PF_HC_ROWS, a prompt chunk's buffers) the sum in its two hops, whole sums between them at random: each card has the sums of its own rows and leaves the
//            others' alone; then everybody has every row as its card has it, bit for bit, and the experts picked for it; a value past fp16's range is said
// All of it with a window's buffers and with those of a short prompt chunk (SUM_PF_ROWS rows, FNX_PF_SUM).
// Exit 1 at the first that is not so.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/kernels.hpp"
#include "../src/sum_direct.hpp"

using namespace fnx;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
struct Card {
    cudaStream_t st = nullptr;
    SumDirect s;
    float *x = nullptr, *part = nullptr, *topw = nullptr, *logits = nullptr;
    unsigned short* xh = nullptr;   // rows of N as fp16
    int* topi = nullptr;
};
template <class T> T* dmake(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T)), "memset");
    return p;
}
std::vector<Card> cards;
int cap = MAXT;   // the rows the buffers hold
using Rows = std::vector<std::vector<float>>;   // a card's x

// what was copied or set outside the cards' streams is there: their kernels do not wait for the default stream
void there() { ck(cudaDeviceSynchronize(), "sync"); }

Rows draw(int T, std::mt19937& rng) {
    std::normal_distribution<float> d(0.f, 2.f);
    Rows v(NCARD, std::vector<float>((size_t) T * N));
    for (auto& c : v)
        for (float& f : c) f = d(rng);
    return v;
}
void put(int c, const std::vector<float>& x, int T, bool moe) {
    Card& k = cards[(size_t) c];
    ck(cudaSetDevice(c), "set");
    ck(cudaMemcpy(k.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    if (!moe) return there();
    // the same rows as one expert's of weight 1, the other nine and the shared one empty
    std::vector<float> part((size_t) T * (TOPK + 1) * N, 0.f), w((size_t) T * TOPK, 0.f), l((size_t) T * (NEXP + 1), 0.f);
    for (int t = 0; t < T; ++t) {
        const int e = (t + c) % TOPK;
        w[(size_t) t * TOPK + e] = 1.f;
        std::copy_n(&x[(size_t) t * N], N, &part[((size_t) t * TOPK + e) * N]);
    }
    ck(cudaMemcpy(k.part, part.data(), part.size() * 4, cudaMemcpyHostToDevice), "part");
    ck(cudaMemcpy(k.topw, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "weights");
    ck(cudaMemcpy(k.logits, l.data(), l.size() * 4, cudaMemcpyHostToDevice), "logits");
    ck(cudaMemset(k.x, 0, x.size() * 4), "x");
    there();
}
void launch(int c, int T, int call, bool moe) {
    Card& k = cards[(size_t) c];
    ck(cudaSetDevice(c), "set");
    sum_direct(k.s, k.x, T, call, k.st, moe ? RingMoe{k.part, k.topw, k.logits} : RingMoe{});
}
void wait(int c) {
    ck(cudaSetDevice(c), "set");
    ck(cudaStreamSynchronize(cards[(size_t) c].st), "sync");
}
unsigned err(int c) {
    unsigned e = 0;
    ck(cudaMemcpy(&e, cards[(size_t) c].s.err, 4, cudaMemcpyDeviceToHost), "err");
    return e;
}
unsigned errors() {
    unsigned e = 0;
    for (int c = 0; c < NCARD; ++c) e |= err(c);
    return e;
}
void no_errors() {
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(c), "set");
        ck(cudaMemset(cards[(size_t) c].s.err, 0, 4), "err");
        there();
    }
}
int calls = 0;
void sum(const Rows& in, int T, bool moe) {   // on every card
    for (int c = 0; c < NCARD; ++c) put(c, in[(size_t) c], T, moe);
    for (int c = 0; c < NCARD; ++c) launch(c, T, calls, moe);
    ++calls;
    for (int c = 0; c < NCARD; ++c) wait(c);
}
void right(const Rows& in, int T, bool moe, const std::string& when) {
    sum(in, T, moe);
    check(errors() == 0, "an error bit from a sum in range, " + when);
    std::vector<float> first((size_t) T * N), out(first.size());
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaMemcpy(out.data(), cards[(size_t) c].x, out.size() * 4, cudaMemcpyDeviceToHost), "x");
        if (c == 0) first = out;
        check(!std::memcmp(first.data(), out.data(), out.size() * 4), "two cards with other sums, " + when);
    }
    for (size_t i = 0; i < out.size(); ++i) {
        double s = 0, size = 0;
        for (int c = 0; c < NCARD; ++c) s += in[(size_t) c][i], size += std::fabs(in[(size_t) c][i]);
        check(std::fabs(first[i] - s) <= NCARD * size / 2048, "a wrong sum, " + when + ", value " + std::to_string(i));
    }
}
size_t words_left() {   // in the cards' buffers
    size_t n = 0;
    for (const Card& k : cards)
        for (const auto& b : {std::make_pair(k.s.in, sum_direct_in_words(cap)), std::make_pair(k.s.ag, sum_direct_ag_words(cap)), std::make_pair(k.s.pick, k.s.pick ? rows_pick_words(cap) : 0)}) {
            std::vector<unsigned long long> w(b.second);
            ck(cudaMemcpy(w.data(), b.first, w.size() * 8, cudaMemcpyDeviceToHost), "buffers");
            n += (size_t) std::count_if(w.begin(), w.end(), [](unsigned long long v) { return v != ~0ull; });
        }
    return n;
}

void values(std::mt19937& rng) {
    for (int k = 0; k < 400; ++k) {
        const int T = k < 2 * MAXT ? k / 2 + 1 : 1 + (int) (rng() % (unsigned) cap);
        right(draw(T, rng), T, rng() % 2, std::to_string(T) + " rows, sum " + std::to_string(k));
    }
    check(words_left() == 0, "words left behind by sums that are done");
    std::printf("values: 400 sums of 1 to %d rows after one another, plain and of experts: ok\n", cap);
}

void range(std::mt19937& rng) {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    int n = 0;
    for (const bool moe : {false, true})
        for (int c = 0; c < NCARD; ++c)
            for (int chunk = 0; chunk < NCARD; ++chunk)
                for (const float v : {70000.f, -70000.f, inf, nan, 40000.f}) {   // the last in range, its sum not
                    const int T = 1 + (int) (rng() % (unsigned) std::min(cap, 40)), i = (chunk * (N / 4) / NCARD) * 4 + (int) (rng() % 4), t = (int) (rng() % (unsigned) T);
                    Rows in = draw(T, rng);
                    in[(size_t) c][(size_t) t * N + i] = v;
                    if (v == 40000.f) in[(size_t) ((c + 1) % NCARD)][(size_t) t * N + i] = v;
                    const std::string what = std::to_string(v) + " on card " + std::to_string(c) + ", in card " + std::to_string(chunk) + "'s chunk";
                    const auto t0 = std::chrono::steady_clock::now();
                    sum(in, T, moe);
                    check(errors() == 2u, "no range error (bits " + std::to_string(errors()) + ") for " + what);
                    check(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1), "a card waited on " + what);
                    no_errors();
                    const int next = 1 + (int) (rng() % (unsigned) std::min(cap, 40));
                    right(draw(next, rng), next, moe, "after " + what);
                    ++n;
                }
    // the largest value there is, and sums that reach it
    Rows edge(NCARD, std::vector<float>(N, 0.f));
    for (int i = 0; i < N; ++i) edge[(size_t) (i % NCARD)][(size_t) i] = i % 2 ? RING_MAX : -RING_MAX;
    right(edge, 1, false, "fp16's largest values");
    std::printf("range: %d values past it, each said, each sum after them right; fp16's largest summed: ok\n", n);
}

void dealt(std::mt19937& rng) {
    int hops = 0;
    const auto each = [](const auto& f) {
        for (int c = 0; c < NCARD; ++c) ck(cudaSetDevice(c), "set"), f(c, cards[(size_t) c]);
    };
    for (int k = 0; k < 300; ++k) {
        const int T = k < 40 ? NCARD + k : NCARD + (int) (rng() % (unsigned) (cap - NCARD + 1));
        const std::string when = std::to_string(T) + " rows dealt out, " + std::to_string(k);
        const bool moe = rng() % 2;
        const Rows in = draw(T, rng);
        for (int c = 0; c < NCARD; ++c) put(c, in[(size_t) c], T, moe);
        each([&](int, Card& b) { rows_reduce(b.s, b.x, T, calls, b.st, moe ? RingMoe{b.part, b.topw, b.logits} : RingMoe{}); });
        ++calls;
        // behind it at once, as a chunk's layers run: every card's own rows of another content to everybody
        std::vector<unsigned short> rows((size_t) T * N);
        for (auto& v : rows) v = (unsigned short) (rng() % 0x7c00u | (rng() % 2 ? 0x8000u : 0u));   // any finite fp16
        for (auto& v : rows)
            if ((v & 0x7fffu) > 0x7bffu) v = 0x7bffu;
        const bool picks = rng() % 2;
        std::vector<int> ids((size_t) T * TOPK);
        std::vector<float> weights(ids.size()), gates((size_t) T);
        for (auto& v : ids) v = (int) (rng() % (unsigned) NEXP);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        for (auto& v : weights) v = u(rng);
        for (auto& v : gates) v = u(rng);
        each([&](int c, Card& b) {
            const int lo = row_lo(T, c), hi = row_lo(T, c + 1);
            std::vector<unsigned short> mine(rows.size(), 0x1234);   // what a card has of the others' rows: something else
            std::copy(rows.begin() + (long) lo * N, rows.begin() + (long) hi * N, mine.begin() + (long) lo * N);
            std::vector<int> i(ids.size(), -1);
            std::vector<float> w(ids.size(), 7.f), l((size_t) T * (NEXP + 1), 3.f);
            for (int t = lo; t < hi; ++t) {
                l[(size_t) t * (NEXP + 1) + NEXP] = gates[(size_t) t];
                for (int e = 0; e < TOPK; ++e) i[(size_t) t * TOPK + e] = ids[(size_t) t * TOPK + e], w[(size_t) t * TOPK + e] = weights[(size_t) t * TOPK + e];
            }
            ck(cudaStreamSynchronize(b.st), "sync");   // (the sum above has read the weights this writes over)
            ck(cudaMemcpy(b.xh, mine.data(), mine.size() * 2, cudaMemcpyHostToDevice), "xh");
            ck(cudaMemcpy(b.topi, i.data(), i.size() * 4, cudaMemcpyHostToDevice), "ids");
            if (picks) {
                ck(cudaMemcpy(b.topw, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "weights");
                ck(cudaMemcpy(b.logits, l.data(), l.size() * 4, cudaMemcpyHostToDevice), "logits");
            }
            there();
        });
        each([&](int, Card& b) { rows_gather(b.s, b.xh, T, calls, b.st, picks ? RowPicks{b.topi, b.topw, b.logits} : RowPicks{}); });
        ++calls;
        for (int c = 0; c < NCARD; ++c) wait(c);
        hops += 2;
        check(errors() == 0, "an error bit, " + when);
        each([&](int c, Card& b) {
            std::vector<float> x((size_t) T * N);
            ck(cudaMemcpy(x.data(), b.x, x.size() * 4, cudaMemcpyDeviceToHost), "x");
            const int lo = row_lo(T, c), hi = row_lo(T, c + 1);
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < N; ++i) {
                    const size_t at = (size_t) t * N + (size_t) i;
                    if (t < lo || t >= hi) {
                        check(x[at] == (moe ? 0.f : in[(size_t) c][at]), "another card's row written, " + when);
                        continue;
                    }
                    double sum = 0, size = 0;
                    for (int o = 0; o < NCARD; ++o) sum += in[(size_t) o][at], size += std::fabs(in[(size_t) o][at]);
                    check(std::fabs(x[at] - sum) <= NCARD * size / 2048, "a wrong sum of a card's own row, " + when);
                }
            std::vector<unsigned short> got(rows.size());
            ck(cudaMemcpy(got.data(), b.xh, got.size() * 2, cudaMemcpyDeviceToHost), "xh");
            check(got == rows, "other rows on card " + std::to_string(c) + " than on the cards that have them, " + when);
            if (!picks) return;
            std::vector<int> i(ids.size());
            std::vector<float> w(ids.size()), l((size_t) T * (NEXP + 1));
            ck(cudaMemcpy(i.data(), b.topi, i.size() * 4, cudaMemcpyDeviceToHost), "ids");
            ck(cudaMemcpy(w.data(), b.topw, w.size() * 4, cudaMemcpyDeviceToHost), "weights");
            ck(cudaMemcpy(l.data(), b.logits, l.size() * 4, cudaMemcpyDeviceToHost), "logits");
            check(i == ids && w == weights, "other experts, " + when);
            for (int t = 0; t < T; ++t) check(l[(size_t) t * (NEXP + 1) + NEXP] == gates[(size_t) t] && (t >= lo && t < hi ? true : l[(size_t) t * (NEXP + 1)] == 3.f), "another gate, or logits written, " + when);
        });
        if (rng() % 3 == 0) {   // the last layer's and the first ones' sums are whole
            const int n = 1 + (int) (rng() % (unsigned) std::min(cap, 40));
            right(draw(n, rng), n, rng() % 2, "behind " + when);
        }
    }
    check(words_left() == 0, "words left behind by hops that are done");
    // past fp16's range: said, and nobody waits
    for (int c = 0; c < NCARD; ++c) {
        const int T = 64;
        std::vector<unsigned short> bad((size_t) T * N, 0x3c00);
        bad[(size_t) row_lo(T, c) * N + 5] = 0x7c00;   // inf
        each([&](int, Card& b) { ck(cudaMemcpy(b.xh, bad.data(), bad.size() * 2, cudaMemcpyHostToDevice), "xh"), there(); });
        const auto t0 = std::chrono::steady_clock::now();
        each([&](int, Card& b) { rows_gather(b.s, b.xh, T, calls, b.st); });
        ++calls;
        for (int o = 0; o < NCARD; ++o) wait(o);
        check(errors() == 2u && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1), "an inf in a row of card " + std::to_string(c) + " passed on");
        no_errors();
    }
    std::printf("dealt: %d hops of %d to %d rows, whole sums between them: ok\n", hops, NCARD, cap);
}

void lost(std::mt19937& rng) {
    using clock = std::chrono::steady_clock;
    auto seconds = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };
    for (int gone = 0; gone < NCARD; gone += NCARD - 1) {
        const int T = 5;
        const Rows in = draw(T, rng);
        for (int c = 0; c < NCARD; ++c) put(c, in[(size_t) c], T, false);
        auto t0 = clock::now();
        for (int c = 0; c < NCARD; ++c)
            if (c != gone) launch(c, T, calls, false);
        for (int c = 0; c < NCARD; ++c)
            if (c != gone) wait(c), check(err(c) & 1u, "card " + std::to_string(c) + " does not say that card " + std::to_string(gone) + "'s words never came");
        const double first = seconds(t0);
        check(first < 20, "a lost card kept the others " + std::to_string(first) + " s");
        // the window's other sums, now that nothing in it can be right: not another wait each
        t0 = clock::now();
        for (int k = 1; k <= 20; ++k)
            for (int c = 0; c < NCARD; ++c)
                if (c != gone) launch(c, T, calls + k, false);
        for (int c = 0; c < NCARD; ++c)
            if (c != gone) wait(c);
        const double rest = seconds(t0);
        check(rest < 3, "20 more sums without it took " + std::to_string(rest) + " s");
        for (int k = 0; k <= 20; ++k) launch(gone, T, calls + k, false);   // it was only late
        wait(gone);
        calls += 21;
        check(words_left() > 0, "the late card's words are in nobody's buffer");
        check(errors() & 1u, "the error is gone before anybody cleared it");
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(c), "set");
            sum_direct_clear(cards[(size_t) c].s);
            there();
        }
        no_errors();
        check(words_left() == 0, "a clear leaves words");
        for (int k = 0; k < 8; ++k) {
            const int n = 1 + (int) (rng() % (unsigned) std::min(cap, 40));
            right(draw(n, rng), n, k % 2, "after card " + std::to_string(gone) + " was lost and the buffers cleared");
        }
        std::printf("lost: card %d not there: the others say so after %.1f s, 20 more sums in %.2f s, right again after a clear: ok\n", gone, first, rest);
    }
}

}  // namespace

int main() {
    try {
        int nd = 0;
        ck(cudaGetDeviceCount(&nd), "count");
        check(nd >= NCARD, std::to_string(nd) + " cards visible, " + std::to_string(NCARD) + " needed");
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(c), "set");
            for (int p = 0; p < NCARD; ++p)
                if (p != c) ck(cudaDeviceEnablePeerAccess(p, 0), "peer access");
        }
        std::mt19937 rng(17);
        for (const int rows : {MAXT, SUM_PF_ROWS}) {
            cap = rows;
            cards.assign(NCARD, Card{});
            for (int c = 0; c < NCARD; ++c) {
                Card& k = cards[(size_t) c];
                ck(cudaSetDevice(c), "set");
                ck(cudaStreamCreateWithFlags(&k.st, cudaStreamNonBlocking), "stream");
                k.s.card = c, k.s.rows = cap;
                k.s.in = dmake<unsigned long long>(sum_direct_in_words(cap));
                k.s.ag = dmake<unsigned long long>(sum_direct_ag_words(cap));
                k.s.err = dmake<unsigned>(1);
                if (cap == SUM_PF_ROWS) k.s.pick = dmake<unsigned long long>(rows_pick_words(cap)), k.xh = dmake<unsigned short>((size_t) cap * N), k.topi = dmake<int>((size_t) cap * TOPK);
                sum_direct_clear(k.s);
                there();
                k.x = dmake<float>((size_t) cap * N);
                k.part = dmake<float>((size_t) cap * (TOPK + 1) * N);
                k.topw = dmake<float>((size_t) cap * TOPK);
                k.logits = dmake<float>((size_t) cap * (NEXP + 1));
            }
            for (Card& k : cards)
                for (int c = 0; c < NCARD; ++c) k.s.peer_in[c] = cards[(size_t) c].s.in, k.s.peer_ag[c] = cards[(size_t) c].s.ag, k.s.peer_pick[c] = cards[(size_t) c].s.pick;
            values(rng);
            if (cap == SUM_PF_ROWS) dealt(rng);
            range(rng);
            lost(rng);
        }
        std::printf("sum_direct_test: %d cards: ok\n", NCARD);
    } catch (const std::exception& e) {
        std::printf("sum_direct_test: FAILED: %s\n", e.what());
        return 1;
    }
    return 0;
}
