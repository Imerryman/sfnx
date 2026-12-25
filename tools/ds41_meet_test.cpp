// The comparison between the cards of a stage in the drafter's chain (src/ds41_meet.cuh), its own text run without a card: four cards at once, every thread of every block a fiber, whichever goes on next drawn at random. So
// a card may be a whole step ahead of another, stop between two stores, or never come.
//   bin/ds41_meet_test [SEEDS]       make FNX_MODEL=ds41 bin/ds41_meet_test
#include <cuda_runtime.h>
#undef __global__
#undef __device__
#undef __forceinline__
#undef __launch_bounds__
#undef __shared__
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static __attribute__((section("on_block")))   // (one block's at a time: put away with the block it belongs to)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <ucontext.h>
#include <vector>

extern char __start_on_block[], __stop_on_block[];
namespace {
struct Block {
    int card = 0, x = 0, n = 0, left = 0, waiting = 0, turn = 0;
    struct Warp { unsigned long long in[32] = {}, out[32] = {}; int n = 0, turn = 0; };
    std::vector<Warp> warps;
    std::vector<char> shared;
};
struct Fiber { ucontext_t at; std::vector<char> stack; Block* block; int tid; bool done; };
ucontext_t home;
Fiber* me = nullptr;
Block* loaded = nullptr;
std::function<void()> body;
long long clock_now = 0, tick = 1000;   // the cards' clocks: every look at one takes a while
long loads = 0;
void yield() { swapcontext(&me->at, &home); }
void enter() { body(); me->done = true; --me->block->left; swapcontext(&me->at, &home); }
struct { unsigned x, y, z; } threadIdx, blockIdx;
long long clock64() { clock_now += tick; yield(); return clock_now; }
unsigned atomicOr(unsigned* p, unsigned v) { const unsigned was = *p; *p |= v; return was; }
unsigned long long shuffled(unsigned long long v, int with) {
    auto& w = me->block->warps[size_t(me->tid / 32)];
    const int turn = w.turn;
    w.in[me->tid & 31] = v;
    if (++w.n == 32) std::memcpy(w.out, w.in, sizeof w.out), w.n = 0, ++w.turn;
    else while (w.turn == turn) yield();
    return w.out[with];
}
unsigned long long __shfl_xor_sync(unsigned, unsigned long long v, int o) { return shuffled(v, (me->tid & 31) ^ o); }
void __threadfence_system() {}   // (one thread of the host's runs them all: everything is in order)
void __syncthreads() {
    auto& b = *me->block;
    const int turn = b.turn;
    if (++b.waiting == b.n) b.waiting = 0, ++b.turn;
    else while (b.turn == turn) yield();
}
inline unsigned long long max(unsigned long long a, unsigned long long b) { return a > b ? a : b; }
float bits(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
unsigned ubits(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
constexpr unsigned FULL = 0xffffffffu;
}  // namespace
#include "../src/ds41_draft_cards.hpp"
namespace fnx::ds41 {
#include "ds41_patience.inc"   // (Patience, as ds41_words.cuh has it: cut out by the Makefile)
float bf16f(uint16_t b) { return bits(unsigned(b) << 16); }
float wsum(float v) {
    for (int o = 16; o; o >>= 1) v += bits((unsigned) shuffled(ubits(v), (me->tid & 31) ^ o));
    return v;
}
#include "../src/ds41_meet.cuh"
}  // namespace fnx::ds41
using namespace fnx::ds41;
namespace {
int fails = 0;
long checks = 0;
void expect(bool ok, const std::string& what) { ++checks; if (!ok && ++fails <= 20) std::printf("FAIL: %s\n", what.c_str()); }

// a small drafter: `words` over `count` cards, L lanes, 5 steps
struct Case {
    int count, words, L;
    std::vector<int> from;                        // [count + 1]: the cards' borders
    std::vector<uint16_t> w1, w2;                 // [words][256]
    std::vector<float> z;                         // [L][5][words]
    std::vector<int> anchor;
    std::vector<float> conf, conf_h;
};
float score(const Case& c, int l, int i, int v, const uint16_t* e) {   // (as a step of the chain adds it up: any order will do that is the same everywhere)
    float s = 0;
    for (int k = 0; k < 256; ++k) s += bf16f(c.w2[size_t(v) * 256 + size_t(k)]) * bf16f(e[k]);
    return c.z[(size_t(l) * 5 + size_t(i)) * size_t(c.words) + size_t(v)] + s;
}
struct Out { std::vector<int> drafts; std::vector<float> conf; };
// as one card does it: the largest score, of equal ones the lowest number
Out alone(const Case& c) {
    Out o{std::vector<int>(size_t(c.L) * 5), std::vector<float>(size_t(c.L) * 5)};
    for (int l = 0; l < c.L; ++l) {
        int cur = c.anchor[size_t(l)];
        for (int i = 0; i < 5; ++i) {
            const uint16_t* e = &c.w1[size_t(cur) * 256];
            float lanes[32];
            for (int k = 0; k < 32; ++k) { lanes[k] = 0; for (int r = k; r < 256; r += 32) lanes[k] += c.conf[size_t(N + r)] * bf16f(e[r]); }
            for (int h = 16; h; h >>= 1) { float n[32]; for (int k = 0; k < 32; ++k) n[k] = lanes[k] + lanes[k ^ h]; std::memcpy(lanes, n, sizeof n); }
            o.conf[size_t(l * 5 + i)] = c.conf_h[size_t(l * 5 + i)] + lanes[0];
            int best = 0;
            float top = score(c, l, i, 0, e);
            for (int v = 1; v < c.words; ++v) {
                const float s = score(c, l, i, v, e);
                if (s > top || (s == top && std::signbit(top) && !std::signbit(s))) top = s, best = v;   // (+0 is above -0, as it always was: the scores go by their bits)
            }
            o.drafts[size_t(l * 5 + i)] = cur = best;
        }
    }
    return o;
}
struct Card {
    std::vector<uint16_t> e;
    std::vector<unsigned long long> box = std::vector<unsigned long long>(MEET_BOX);
    std::vector<unsigned long long> best;
    unsigned pass = 0, err = 0;
    int step = 0;
    std::vector<std::unique_ptr<Block>> blocks;
    std::vector<std::unique_ptr<Fiber>> fibers;
    int left = 0;
};
struct Stage { std::vector<Card> cards = std::vector<Card>(4); };
enum How { TOGETHER, ONE_LATE, ONE_SLOW, ONE_LOST, ONE_CUT };
constexpr int STEPS = 5, ALL_STEPS = STEPS + 1;   // (behind the five, the draft's end)
// a pass over the cards; who: the late, slow or lost one. The slow one goes on by a few threads while the others do a whole step, so theirs are ahead of what it still has to read. false: nobody could go on
// ONE_CUT: the row of the last step's winner, card `from`, does not reach card `who`; its three words before that do. early: at the moment the drafter's card was through, another card was not (the next draft may write there then)
bool cards(const Case& c, Stage& s, unsigned pass, std::mt19937& rng, How how, int who, Out& o, bool* early = nullptr, int from = -1) {
    std::vector<unsigned long long> aside(MEET_BOX);
    constexpr int KEYS = 7;   // blocks of keys a lane
    o = {std::vector<int>(size_t(c.L) * 5, -1), std::vector<float>(size_t(c.L) * 5, -1)};
    for (int k = 0; k < c.count; ++k) {
        auto& q = s.cards[size_t(k)];
        q.pass = pass, q.step = 0, q.left = 0, q.fibers.clear(), q.blocks.clear();
        if (!k) q.err = 0;   // (the drafter's card clears its own as a pass begins, no other does)
        q.e.resize(size_t(DS_LANES) * 256), q.best.assign(size_t(c.L) * KEYS, 0);
        for (int l = 0; l < c.L; ++l) std::copy_n(&c.w1[size_t(c.anchor[size_t(l)]) * 256], 256, &q.e[size_t(l) * 256]);
    }
    const auto begin = [&](int k) {   // card k's next step: its scores, which wait for nobody, and the comparison's fibers
        auto& q = s.cards[size_t(k)];
        const bool end = q.step == STEPS;
        std::fill(q.best.begin(), q.best.end(), 0ull);
        for (int l = 0; l < c.L && !end; ++l)
            for (int v = c.from[size_t(k)]; v < c.from[size_t(k) + 1]; ++v) {
                auto& b = q.best[size_t(l) * KEYS + size_t(v % KEYS)];
                b = std::max(b, draft_key(ubits(score(c, l, q.step, v, &q.e[size_t(l) * 256])), v));
            }
        q.fibers.clear(), q.blocks.clear();
        for (int l = 0; l < (end ? 1 : c.L); ++l) {
            q.blocks.push_back(std::make_unique<Block>());
            auto* b = q.blocks.back().get();
            b->card = k, b->x = l, b->n = b->left = end ? 32 : MEET_ROW, b->warps.resize(size_t(b->n) / 32), b->shared.resize(size_t(__stop_on_block - __start_on_block), char(0x7e));
            for (int t = 0; t < b->n; ++t) {
                q.fibers.push_back(std::make_unique<Fiber>());
                auto& f = *q.fibers.back();
                f.block = b, f.tid = t, f.done = false, f.stack.resize(24 << 10);
                getcontext(&f.at), f.at.uc_stack.ss_sp = f.stack.data(), f.at.uc_stack.ss_size = f.stack.size(), f.at.uc_link = &home, makecontext(&f.at, enter, 0);
            }
        }
        q.left = int(q.fibers.size());
    };
    body = [&] {
        const int k = me->block->card;
        auto& q = s.cards[size_t(k)];
        DsMeet m;
        m.card = k, m.count = c.count, m.v0 = c.from[size_t(k)], m.w1 = &c.w1[size_t(m.v0) * 256], m.e = q.e.data(), m.box = q.box.data(), m.pass = &q.pass, m.err = &q.err;
        for (int j = 0; j < c.count; ++j) m.peer[j] = s.cards[size_t(j)].box.data();
        if (q.step == STEPS) return k_ds_meet_end(m);
        if (how == ONE_CUT && k == from && q.step == STEPS - 1) m.peer[who] = aside.data();
        k_ds_meet(m, q.best.data(), KEYS, q.step, k ? nullptr : c.conf.data(), k ? nullptr : c.conf_h.data(), k ? nullptr : o.drafts.data(), k ? nullptr : o.conf.data());
    };
    for (long turn = 0;; ++turn) {
        std::vector<int> can;
        for (int k = 0; k < c.count; ++k) {
            auto& q = s.cards[size_t(k)];
            if (q.step == ALL_STEPS || (how == ONE_LOST && k == who) || (how == ONE_LATE && k == who && turn < 400)) continue;
            can.push_back(k);
        }
        if (how == ONE_SLOW && can.size() > 1 && rng() % 6) can.erase(std::remove(can.begin(), can.end(), who), can.end());
        if (can.empty()) return true;
        if (turn > 3000000) return false;
        const int k = can[rng() % can.size()];
        auto& q = s.cards[size_t(k)];
        if (q.fibers.empty()) begin(k);
        const int many = 1 + int(rng() % (how == ONE_SLOW && k == who ? 40u : 200u));   // so many threads of this card go on a little
        for (int j = 0; j < many && q.left; ++j) {
            auto& f = *q.fibers[rng() % q.fibers.size()];
            if (f.done) continue;
            if (loaded != f.block) {   // the shared memory of the block that ran goes back to it, this one's comes
                if (loaded) std::memcpy(loaded->shared.data(), __start_on_block, loaded->shared.size());
                loaded = f.block, std::memcpy(__start_on_block, loaded->shared.data(), loaded->shared.size());
            }
            me = &f, threadIdx = {unsigned(f.tid), 0, 0}, blockIdx = {unsigned(f.block->x), 0, 0}, ++loads;
            swapcontext(&home, &f.at);
            if (f.done) --q.left;
        }
        if (!q.left) {
            loaded = nullptr, q.fibers.clear(), q.blocks.clear(), ++q.step;
            if (early && !k && q.step == ALL_STEPS) for (int o2 = 1; o2 < c.count; ++o2) *early = *early || s.cards[size_t(o2)].step < STEPS;   // (its row, its number and its anchor may be written again)
        }
        if (how == ONE_CUT)
            for (int l = 0; l < c.L; ++l)
                for (size_t w = 0; w < 3; ++w) if (const size_t at = meet_at(STEPS - 1, l, from) + w; aside[at]) s.cards[size_t(who)].box[at] = aside[at];
    }
}
Case make(std::mt19937& rng, int kind) {
    Case c;
    c.count = kind % 3 ? 4 : 2, c.L = 1 + int(rng() % 3), c.words = 40 + int(rng() % 60);
    c.from = {0};
    for (int k = 1; k < c.count; ++k) c.from.push_back(c.from.back() + 1 + int(rng() % unsigned(c.words / c.count)));   // (uneven, down to one word)
    c.from.push_back(c.words);
    const auto small = [&](int n) { return float(int(rng() % unsigned(2 * n + 1)) - n); };
    const auto b16 = [](float f) { return uint16_t(ubits(f) >> 16); };
    c.w1.resize(size_t(c.words) * 256), c.w2.resize(size_t(c.words) * 256), c.z.resize(size_t(c.L) * 5 * size_t(c.words)), c.conf.resize(size_t(N) + 256), c.conf_h.resize(size_t(c.L) * 5);
    // whole small numbers, so that scores are equal again and again, over the borders, too; sometimes all of them are, or zeros of both signs
    const bool level = kind % 5 == 1, zeros = kind % 5 == 2;
    for (auto& x : c.w1) x = b16(level || zeros ? 0.f : rng() % 16 ? 0.f : small(1));
    for (auto& x : c.w2) x = b16(level || zeros ? 0.f : rng() % 16 ? 0.f : small(1));
    for (auto& x : c.z) x = level ? 3.f : zeros ? (rng() % 2 ? 0.f : -0.f) : small(2);
    for (auto& x : c.conf) x = small(9) / 7;
    for (auto& x : c.conf_h) x = small(9) / 5;
    for (int l = 0; l < c.L; ++l) c.anchor.push_back(int(rng() % unsigned(c.words)));
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    const int seeds = argc > 1 ? std::atoi(argv[1]) : 24;
    // the rule itself: whoever holds which words, the best of the cards' bests is the largest score's word, of equal ones the lowest
    std::mt19937 rng(5);
    for (int n = 0; n < 20000; ++n) {
        const int words = 1 + int(rng() % 40), cut = int(rng() % unsigned(words));
        std::vector<float> s(static_cast<size_t>(words));
        for (auto& x : s) x = std::array<float, 8>{-0.f, 0.f, 1.f, 1.f, -1.f, INFINITY, -INFINITY, 2.f}[rng() % 8];
        unsigned long long left = 0, right = 0;
        int want = 0;
        for (int v = 0; v < words; ++v) {
            auto& side = v < cut ? left : right;
            side = std::max(side, draft_key(ubits(s[size_t(v)]), v));
            if (s[size_t(v)] > s[size_t(want)] || (s[size_t(v)] == s[size_t(want)] && std::signbit(s[size_t(want)]) && !std::signbit(s[size_t(v)]))) want = v;
        }
        expect(draft_word(std::max(left, right)) == want, "the best of two halves is not the largest score's lowest word");
    }
    expect(draft_key(0x7fc00000u, 7) > draft_key(ubits(INFINITY), 0), "a NaN is not above everything, as it was on one card");
    expect(draft_key(ubits(-INFINITY), VOCAB - 1) != 0 && draft_word(draft_key(ubits(1.f), VOCAB - 1)) == VOCAB - 1, "a key is 0, or does not say its word");
    int ties = 0;
    Stage kept;   // the boxes stay from pass to pass, as on the cards
    unsigned pass = 0;
    for (int n = 0; n < seeds; ++n) {
        const Case c = make(rng, n);
        const Out want = alone(c);
        for (int l = 0; l < c.L; ++l)
            for (int i = 0; i < 5; ++i) {   // how many steps had their best score on more than one card
                const uint16_t* e = &c.w1[size_t(i ? want.drafts[size_t(l * 5 + i - 1)] : c.anchor[size_t(l)]) * 256];
                const float top = score(c, l, i, want.drafts[size_t(l * 5 + i)], e);
                int on = 0;
                for (int k = 0; k < c.count; ++k) { bool has = false; for (int v = c.from[size_t(k)]; v < c.from[size_t(k) + 1]; ++v) has = has || score(c, l, i, v, e) == top; on += has; }
                ties += on > 1;
            }
        for (const How how : {TOGETHER, ONE_LATE, ONE_SLOW}) {
            if (how == ONE_SLOW && c.L > 1) continue;   // (one lane shows it, and it takes the most turns)
            Out got;
            const int who = int(rng() % unsigned(c.count));
            bool early = false;
            const bool ended = cards(c, kept, ++pass, rng, how, who, got, &early);
            const std::string what = "case " + std::to_string(n) + (how == TOGETHER ? "" : ", card " + std::to_string(who) + (how == ONE_LATE ? " late" : " slow"));
            expect(ended, what + ": nobody goes on");
            expect(!early, what + ": the drafter's card is through before another one, and the next draft would write under its hands");
            expect(got.drafts == want.drafts, what + ": other words than one card's");
            expect(!std::memcmp(got.conf.data(), want.conf.data(), want.conf.size() * 4), what + ": other confidences");
            for (int k = 0; k < c.count; ++k) expect(kept.cards[size_t(k)].err == 0, what + ": an error flagged");
        }
    }
    expect(ties > seeds, "hardly a best score that two cards have");
    // a card that never comes: the others give it up after their patience, once, and their cards say so. The next pass fails at the drafter's card at once, though that one has cleared its flag and the lost card is back
    for (int who = 0; who < 4; ++who) {
        Case c = make(rng, 1);
        while (c.count != 4) c = make(rng, 1);
        Stage s;
        Out got;
        clock_now = 0, tick = 1000000;
        expect(cards(c, s, 1, rng, ONE_LOST, who, got), "a lost card: the others hang");
        const long long took = clock_now;
        for (int k = 0; k < 4; ++k)
            if (k != who) expect(s.cards[size_t(k)].err & 1u, "a lost card: card " + std::to_string(k) + " has not flagged it");
        expect(took > Patience::ALL && took < 2 * Patience::ALL, "a lost card: given up too soon, or waited for again at every step");
        clock_now = 0;
        expect(cards(c, s, 2, rng, TOGETHER, 0, got) && (s.cards[0].err & 1u), "behind a lost card: a draft that nobody calls wrong");
        expect(clock_now < Patience::ALL, "behind a lost card: waited for once more");
    }
    // the last step's row does not reach a card, which has already sent its three words and no error among them: nobody asks it again but the draft's end
    int cut = 0;
    for (int n = 0; n < 400 && cut < 6; ++n) {
        const Case c = make(rng, 1 + 3 * n);
        if (c.count != 4 || c.L != 1) continue;
        const Out want = alone(c);
        int from = 0;
        while (want.drafts[4] >= c.from[size_t(from) + 1]) ++from;
        if (!from) continue;
        const int who = from % 3 + 1;
        Stage s;
        Out got;
        clock_now = 0, tick = 100000;
        expect(cards(c, s, 1, rng, ONE_CUT, who, got, nullptr, from), "a row that does not come: the cards hang");
        expect(s.cards[size_t(who)].err & 1u, "a row that does not come: its card has not noticed");
        expect(!s.cards[size_t(6 - from - who)].err && !s.cards[size_t(from)].err, "a row that does not come: another card has flagged something, so this shows nothing");
        expect(s.cards[0].err & 1u, "a row that does not come to another card in the last step: the drafter's card returns the draft as if nothing were");
        ++cut;
    }
    expect(cut == 6, "too few last steps that a card other than the drafter's wins");
    std::printf("ds41_meet_test: %d steps with a best score on several cards, %ld turns of threads; %ld checks, %d failed\n", ties, loads, checks, fails);
    return fails != 0;
}
