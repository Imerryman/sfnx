// The prompt path's copy-engine ring plan (src/pf_ring_plan.hpp), on the CPU alone:
//   1. two and three cards: the plan is exactly the step sequence pf_ring_run (pf_common.cuh) runs for them, written
//      out below, for every card;
//   2. every count card_split.hpp allows: the n cards' plans run against each other for several sums in a row, over
//      the two buffer sets and the sequence-numbered flags the streams use, in many random interleavings: every sum's
//      parts hold every card's addend once, nothing is read on a card before the flag that covers it for that sum, no
//      slot is written twice in a sum or over a previous sum's contents before they were read, no deadlock, and no
//      more flags than PF_RING_STEPS holds;
//   3. pipeline stages (src/pipe.hpp, ds41 WP5): a stage's ring is its own cards (4 and 2 on the box's six), its plan
//      pf_ring_plan(n, the card's place in the stage) and its flags laid out as the build's ring's (pf_ring_run indexes
//      set * pf_ring_steps(NCARD) + step): every stage size this build can have runs as in 2, in that layout, and the
//      FNX_STAGES tables of the box (4+2 on six cards, 2+2 on four, 1+1 on two) give each stage's cards their places;
//   4. the round in its two halves (pf_deal_plan), whole rounds and halves after one another in a drawn order: as in 2, and a
//      card ends the first half with its own part finished, which it puts in the gathered rows' place before the second.
// Exit 0 when all pass; each failure printed.
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "../src/model.hpp"   // card_split.hpp: the supported counts
#include "../src/pf_ring_plan.hpp"
#include "../src/pipe.hpp"    // the stage table (ds41 WP5)

using fnx::PfRingOp;
using K = PfRingOp::Kind;

static int fails = 0;
static void fail(const std::string& m) {
    std::printf("FAIL: %s\n", m.c_str());
    ++fails;
}

static PfRingOp op(K k, int part = -1, int hop = -1, int step = -1, bool fin = false) {
    PfRingOp o{k, part, hop, step};
    o.fin = fin;
    return o;
}

// the ring as pf_common.cuh's pf_ring_run was written to run it for three cards (a = g, b = g - 1, c = g + 1) and two
// (c = b = the other)
static std::vector<PfRingOp> written(int n, int g) {
    const int a = g, b = (g + n - 1) % n, c = (g + 1) % n;
    std::vector<PfRingOp> v = {op(K::PACK, a), op(K::SEND, a, 0), op(K::SIGNAL, -1, -1, 0)};
    if (n == 2) {
        for (const PfRingOp& o : {op(K::WAIT, -1, -1, 0), op(K::ADD, c, 0, -1, true), op(K::PASS, c), op(K::SIGNAL, -1, -1, 1),
                                  op(K::WAIT, -1, -1, 1), op(K::OUT)})
            v.push_back(o);
        return v;
    }
    for (const PfRingOp& o : {op(K::WAIT, -1, -1, 0), op(K::ADD, b, 0), op(K::SEND, b, 1), op(K::SIGNAL, -1, -1, 1),
                              op(K::WAIT, -1, -1, 1), op(K::ADD, c, 1, -1, true), op(K::PASS, c), op(K::SIGNAL, -1, -1, 2),
                              op(K::WAIT, -1, -1, 2), op(K::PASS, a), op(K::SIGNAL, -1, -1, 3), op(K::WAIT, -1, -1, 3), op(K::OUT)})
        v.push_back(o);
    return v;
}

static void check_sequence_start() {
    constexpr unsigned start = 2147483636u, gather = 0x80000001u;
    unsigned ring[12] = {}, att[2][8] = {}, residual[4] = {};
    const auto fills = {std::make_pair(ring + 0, size_t{12}), std::make_pair(att[0] + 0, size_t{8}),
                        std::make_pair(att[1] + 0, size_t{8}), std::make_pair(residual + 0, size_t{4})};
    const auto fill = [](unsigned* dst, unsigned value, size_t words) { std::fill_n(dst, words, value); };
    // CUDA's GEQ wait passes when the signed difference is nonnegative.
    const auto ready = [](unsigned flag, unsigned seq) { return (flag - seq) < (1u << 31); };
    fnx::pf_seed_flags(start, fills, fill);
    if (ready(residual[1], gather)) fail("a residual wait passed before its peer sent the rows");
    residual[1] = gather;
    if (!ready(residual[1], gather)) fail("a residual wait missed its peer's signal");
    residual[1] = start;
    for (const auto& [dst, words] : fills)
        for (size_t k = 0; k < words; ++k)
            if (dst[k] != start) fail("a prompt flag did not start with the sequence counter");
    fnx::pf_seed_flags(0, fills, fill);
    for (const auto& [dst, words] : fills)
        for (size_t k = 0; k < words; ++k)
            if (ready(dst[k], 1)) fail("a prompt flag was still set after reset");
}

static void check_deal_order(int n) {
    std::vector<int> order(n, -1);
    for (int g = 0; g < n; ++g) {
        auto reduce = fnx::pf_deal_plan(n, g, false);
        for (const auto& o : reduce)
            if (o.part == 0 && (o.k == K::PACK || o.k == K::ADD)) order[o.hop + 1] = g;
        const auto gather = fnx::pf_deal_plan(n, g, true);
        if (gather.front().part != fnx::pf_ring_part(n, g)) fail("the dealt gather starts on the wrong card");
        reduce.insert(reduce.end(), gather.begin(), gather.end());
        if (reduce != fnx::pf_ring_plan(n, g))
            fail(std::to_string(n) + " cards, card " + std::to_string(g) + ": dealt halves changed the base ring's steps");
    }
    if (n != 4) return;
    // These integers are exact in fp16 within its range. Starting part 0 on card 1 makes
    // the first two addends total 65536, even though the base order stays in range.
    const int addend[] = {-32768, 32768, 32768, -16384};
    int sum = 0;
    for (int g : order) {
        if (g < 0) { fail("a dealt sum missed a card's addend"); return; }
        sum += addend[g];
        if (sum < -65504 || sum > 65504) { fail("part 0 left fp16 range in the dealt ring"); return; }
    }
    if (sum != 16384) fail("part 0's dealt sum is wrong");
}

// a buffer's contents in the simulation: the sum it belongs to (its sequence number), which part, whose addends (bit
// per card), the flag that publishes it on the card holding it (-1: written there by the card itself, -2: copied in,
// its flag not yet written), and whether this card is through reading it (a later sum may then write over it)
struct Slot {
    bool full = false;
    unsigned seq = 0;
    int part = -1;
    unsigned addends = 0;
    int step = -1;
    bool consumed = false;
};

// `sums` sums one after another on every card, as pf_ring runs them: sum seq (from 1, after pf_seq_reset's 0) uses buffer
// set seq & 1, a signal writes seq into the flag (cuStreamWriteValue32) and a wait passes once the flag is >= seq
// (CU_STREAM_WAIT_VALUE_GEQ). Each card's steps are one stream (in order); the cards interleave as the random order
// picks, so a card may run sums ahead of a slower one as far as the flags let it. Returns false after a failure.
// stride: the flags a set takes in memory (a stage's ring keeps the build's layout); 0: the ring's own count
// dealt: each of the `sums` exchanges is a whole round, its first half or its second, the same on every card
static bool simulate(int n, int sums, unsigned seed, int stride = 0, bool dealt = false) {
    const std::string tag = std::to_string(n) + " cards" + (stride ? " in a " + std::to_string(stride) + "-flag layout" : std::string()) +
                            (dealt ? ", halves" : "") + ", order " + std::to_string(seed) + ": ";
    const unsigned all = (1u << n) - 1;
    std::vector<std::vector<PfRingOp>> plan(n);
    for (int g = 0; g < n; ++g) plan[g] = fnx::pf_ring_plan(n, g);
    std::vector<std::vector<PfRingOp>> half[2];
    for (int g = 0; g < n; ++g) half[0].push_back(fnx::pf_deal_plan(n, g, false)), half[1].push_back(fnx::pf_deal_plan(n, g, true));
    std::vector<int> kind((size_t) sums + 1, 0);   // of exchange 1 .. sums: 0 whole, 1 the first half, 2 the second
    if (dealt) {
        std::mt19937 draw(seed + 77777u);
        for (int& k : kind) k = (int) (draw() % 3u);
    }
    auto steps_of = [&](int g, unsigned seq) -> const std::vector<PfRingOp>& { return kind[seq] ? half[kind[seq] - 1][(size_t) g] : plan[(size_t) g]; };
    const int own = fnx::pf_ring_steps(n);
    if (stride && own > stride) {
        fail(tag + "the ring's " + std::to_string(own) + " flags do not fit the layout's " + std::to_string(stride));
        return false;
    }
    const int steps = stride ? stride : own;
    struct Copied {
        bool ag;
        int i;
    };
    struct Card {
        size_t pc = 0;
        unsigned seq = 1;
        std::vector<unsigned> flag, waited;   // [set][step]: the flag's value; the sum that last waited on it
        std::vector<Slot> in, ag;             // [set][hop], [set][part]
        Slot send;
        std::vector<Copied> pending;          // copied into the next card since this card's last signal (this sum's set)
    };
    std::vector<Card> cd(n);
    for (Card& c : cd) {
        c.flag.assign(2 * steps, 0);
        c.waited.assign(2 * steps, 0);
        c.in.assign(2 * (n - 1), {});
        c.ag.assign(2 * n, {});
    }
    std::mt19937 rng(seed);
    auto readable = [&](const Card& c, const Slot& s, int set) {
        return s.full && s.seq == c.seq && (s.step == -1 || (s.step >= 0 && c.waited[(size_t) (set * steps + s.step)] == c.seq));
    };
    // a write into a slot: the sum before on this set must have been read out of it, and this sum not yet written
    auto writable = [&](const Slot& s, unsigned seq, const std::string& at, const char* what) {
        if (s.full && s.seq == seq) { fail(at + what + " written twice in one sum"); return false; }
        if (s.full && !s.consumed) {
            fail(at + what + " of sum " + std::to_string(s.seq) + " written over by sum " + std::to_string(seq) + " before it was read");
            return false;
        }
        return true;
    };
    for (;;) {
        std::vector<int> ready;
        bool left = false;
        for (int g = 0; g < n; ++g) {
            const Card& c = cd[g];
            if (c.seq > (unsigned) sums) continue;
            left = true;
            const PfRingOp& o = steps_of(g, c.seq)[c.pc];
            if (o.k == K::WAIT) {
                if (o.step < 0 || o.step >= own) { fail(tag + "a flag past PF_RING_STEPS"); return false; }
                if (c.flag[(size_t) ((c.seq & 1) * steps + o.step)] < c.seq) continue;
            }
            ready.push_back(g);
        }
        if (!left) break;
        if (ready.empty()) {
            for (int g = 0; g < n; ++g)
                if (cd[g].seq <= (unsigned) sums)
                    fail(tag + "card " + std::to_string(g) + " stuck in sum " + std::to_string(cd[g].seq) + " at op " + std::to_string(cd[g].pc));
            return false;
        }
        const int g = ready[rng() % ready.size()];
        Card& c = cd[g];
        Card& nx = cd[(g + 1) % n];
        const int set = (int) (c.seq & 1u);
        const PfRingOp& o = steps_of(g, c.seq)[c.pc];
        const std::string at = tag + "card " + std::to_string(g) + " sum " + std::to_string(c.seq) + " op " + std::to_string(c.pc) + ": ";
        if ((o.k == K::ADD || o.k == K::SEND) && (o.hop < 0 || o.hop >= n - 1)) { fail(at + "a receive slot past n - 1 hops"); return false; }
        auto in = [&](Card& k, int hop) -> Slot& { return k.in[(size_t) (set * (n - 1) + hop)]; };
        auto ag = [&](Card& k, int part) -> Slot& { return k.ag[(size_t) (set * n + part)]; };
        if (kind[c.seq] == 2 && c.pc == 0) {   // what it made of its own rows
            const int part = fnx::pf_ring_part(n, g);
            if (!writable(ag(c, part), c.seq, at, "its own gathered part")) return false;
            ag(c, part) = {true, c.seq, part, all, -1, false};
        }
        if (o.k == K::WAIT) {
            c.waited[(size_t) (set * steps + o.step)] = c.seq;
        } else if (o.k == K::PACK) {
            c.send = {true, c.seq, o.part, 1u << g, -1, false};
        } else if (o.k == K::ADD) {
            Slot& r = in(c, o.hop);
            if (!readable(c, r, set)) { fail(at + "adds a receive slot not yet covered by a flag it waited on"); return false; }
            if (r.part != o.part) fail(at + "the receive slot holds another part");
            if (r.addends & (1u << g)) fail(at + "adds its own addend twice");
            r.consumed = true;
            const Slot s{true, c.seq, o.part, r.addends | (1u << g), -1, false};
            if (o.fin) {
                if (s.addends != all) fail(at + "finishes a part without every card's addend");
                if (kind[c.seq] && o.part != fnx::pf_ring_part(n, g)) fail(at + "ends the first half with another card's part");
                if (!kind[c.seq]) {
                    if (!writable(ag(c, o.part), c.seq, at, "a gathered part")) return false;
                    ag(c, o.part) = s;
                }
            } else {
                c.send = s;
            }
        } else if (o.k == K::SEND) {
            if (!c.send.full || c.send.seq != c.seq || c.send.part != o.part) { fail(at + "sends what the send buffer does not hold"); return false; }
            if (!writable(in(nx, o.hop), c.seq, at, "the next card's receive slot")) return false;
            Slot s = c.send;
            s.step = -2;
            in(nx, o.hop) = s;
            c.pending.push_back({false, o.hop});
        } else if (o.k == K::PASS) {
            const Slot& f = ag(c, o.part);
            if (!readable(c, f, set)) { fail(at + "passes a part not here yet"); return false; }
            if (f.addends != all) fail(at + "passes an unfinished part");
            if (!writable(ag(nx, o.part), c.seq, at, "the next card's gathered part")) return false;
            Slot s = f;
            s.step = -2;
            s.consumed = false;
            ag(nx, o.part) = s;
            c.pending.push_back({true, o.part});
        } else if (o.k == K::SIGNAL) {
            if (o.step < 0 || o.step >= own) { fail(at + "a flag past PF_RING_STEPS"); return false; }
            nx.flag[(size_t) (set * steps + o.step)] = c.seq;
            for (const Copied& p : c.pending) (p.ag ? ag(nx, p.i) : in(nx, p.i)).step = o.step;
            c.pending.clear();
        } else if (o.k == K::OUT) {
            for (int k = 0; k < n; ++k) {
                Slot& s = ag(c, k);
                if (!readable(c, s, set) || s.addends != all) {
                    fail(at + "the sum read out without part " + std::to_string(k) + " finished and covered");
                    return false;
                }
                s.consumed = true;
            }
            if (!c.pending.empty()) { fail(at + "copied after its last flag"); return false; }
        } else {
            fail(at + "a step of unknown kind " + std::to_string((int) o.k));
            return false;
        }
        if (++c.pc == steps_of(g, c.seq).size()) {
            if (!c.pending.empty()) { fail(at + "copied after its last flag"); return false; }
            c.pc = 0;
            ++c.seq;
        }
    }
    return true;
}

int main() {
    check_sequence_start();
    for (int n : {2, 3})
        for (int g = 0; g < n; ++g)
            if (fnx::pf_ring_plan(n, g) != written(n, g))
                fail(std::to_string(n) + " cards, card " + std::to_string(g) + ": the plan is not the written sequence");
    for (const auto& [n, g] : std::vector<std::pair<int, int>>{{1, 0}, {0, 0}, {3, 3}, {3, -1}}) {
        try {
            fnx::pf_ring_plan(n, g);
            fail("pf_ring_plan(" + std::to_string(n) + ", " + std::to_string(g) + ") made a plan");
        } catch (const std::invalid_argument&) {
        }
        try {
            fnx::pf_deal_plan(n, g, false);
            fail("pf_deal_plan(" + std::to_string(n) + ", " + std::to_string(g) + ") made a plan");
        } catch (const std::invalid_argument&) {
        }
    }
    constexpr int SUMS = 8, ORDERS = 500;
    int counts = 0;
    for (int n = 2; n <= fnx::NCARD_MAX; ++n)
        if (fnx::ncard_ok(n)) {
            check_deal_order(n);
            for (unsigned seed = 0; seed < ORDERS; ++seed)
                if (!simulate(n, SUMS, seed)) break;
            for (unsigned seed = 0; seed < 4 * ORDERS; ++seed)
                if (!simulate(n, 2 * SUMS, seed, 0, true)) break;
            ++counts;
        }
    // pipeline stages: every stage size this build can have (2 to NCARD; a stage of one card has no ring), in the build's
    // flag layout, and the box's stage tables giving each card its stage, its place and the next card of its ring
    const int stride = fnx::pf_ring_steps(fnx::NCARD);
    int stage_sizes = 0;
    for (int n = 2; n <= fnx::NCARD; ++n) {
        for (unsigned seed = 0; seed < ORDERS / 5; ++seed)
            if (!simulate(n, SUMS, seed, stride)) break;
        ++stage_sizes;
    }
    struct Box {
        int ncard;
        const char* spec;
        std::vector<int> nc, pos, next;
    };
    const std::vector<Box> boxes = {{6, "0-3:0-30,4-5:30-40", {4, 4, 4, 4, 2, 2}, {0, 1, 2, 3, 0, 1}, {1, 2, 3, 0, 5, 4}},
                                    {4, "0-1:0-20,2-3:20-40", {2, 2, 2, 2}, {0, 1, 0, 1}, {1, 0, 3, 2}},
                                    {2, "0:0-20,1:20-40", {1, 1}, {0, 0}, {0, 1}}};
    for (const Box& b : boxes) {
        const fnx::StageTable t = fnx::parse_stages(b.spec, b.ncard, 40);
        for (int c = 0; c < b.ncard; ++c) {
            const fnx::Stage& s = t.of_card(c);
            const int pos = c - s.c0, next = s.c0 + (pos + 1) % s.nc;
            if (s.nc != b.nc[(size_t) c] || pos != b.pos[(size_t) c] || next != b.next[(size_t) c])
                fail(std::string(b.spec) + ": card " + std::to_string(c) + " is " + std::to_string(pos) + " of " + std::to_string(s.nc) +
                     ", next " + std::to_string(next));
            if (s.nc > 1 && fnx::pf_ring_plan(s.nc, pos).front().part != pos) fail(std::string(b.spec) + ": a stage plan starts off its card's part");
        }
    }
    if (fails) {
        std::printf("%d failures\n", fails);
        return 1;
    }
    std::printf("pf ring plan: two and three cards as written; %d counts (2 to %d): %d sums in a row over the two buffer "
                "sets complete, %d random orders each; pipeline stages: %d stage sizes (2 to %d) in the build's %d-flag layout, "
                "the box's stage tables (4+2, 2+2, 1+1) place every card; whole rounds and halves mixed: %d in a row, %d orders each\n",
                counts, fnx::NCARD_MAX, SUMS, ORDERS, stage_sizes, fnx::NCARD, stride, 2 * SUMS, 4 * ORDERS);
    return 0;
}
