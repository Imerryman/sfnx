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
//      card ends the first half with its own part finished, which it puts in the gathered rows' place before the second;
//   5. two chunks a pass whose halves of the round run beside each other's work (prefill.cu, behind): two streams a card, the
//      chunks' rounds in turn on one, their work on the other, which takes a round's rows when it gets to them. Nothing is
//      written over before it was taken and nobody waits for good, with a ring for each chunk; with one for both it is;
//   6. the same with the one thread that launches it all held at each card's own rows until that card is idle, as it is where a
//      product's kernel is not loaded yet: it gets through with every card's first half launched before, and with a card's
//      whole round launched at once it stands still.
// Exit 0 when all pass; each failure printed.
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "../src/model.hpp"   // card_split.hpp: the supported counts
#include "../src/pf_ring_plan.hpp"
#include "../src/prompt_passes.hpp"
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
    constexpr unsigned restart = 1u << 30;
    constexpr unsigned start = restart - 12, gather = restart + 1;
    unsigned ring[12] = {}, idle[12] = {}, att[2][8] = {}, residual[4] = {};
    const auto fills = {std::make_pair(ring + 0, size_t{12}), std::make_pair(idle + 0, size_t{12}), std::make_pair(att[0] + 0, size_t{8}),
                        std::make_pair(att[1] + 0, size_t{8}), std::make_pair(residual + 0, size_t{4})};
    const auto fill = [](unsigned* dst, unsigned value, size_t words) { std::fill_n(dst, words, value); };
    // CUDA's GEQ wait passes when the signed difference is nonnegative.
    const auto ready = [](unsigned flag, unsigned seq) { return (flag - seq) < (1u << 31); };
    if (fnx::pf_seq_needs_reset(start))
        fail("a sequence start just below the reset boundary did not run its first pass");
    fnx::pf_seed_flags(start, fills, fill);
    if (ready(residual[1], gather)) fail("a residual wait passed before its peer sent the rows");
    residual[1] = gather;
    if (!ready(residual[1], gather)) fail("a residual wait missed its peer's signal");
    residual[1] = start;
    for (const auto& [dst, words] : fills)
        for (size_t k = 0; k < words; ++k)
            if (dst[k] != start) fail("a prompt flag did not start with the sequence counter");
    // A ring can go unused from the beginning of the epoch through the pass that crosses the reset boundary.
    for (const auto& [dst, words] : fills) fill(dst, 0, words);
    unsigned seq = gather;
    fill(ring, seq, 12);
    if (fnx::pf_seq_needs_reset(seq)) {
        seq = 0;
        fnx::pf_seed_flags(seq, fills, fill);
    }
    if (seq != 0 || fnx::pf_seq_needs_reset(restart - 1) || !fnx::pf_seq_needs_reset(restart))
        fail("the pass did not reserve sequence headroom for idle flags");
    ++seq;   // the next pass's first signal
    for (const auto& [dst, words] : fills)
        for (size_t k = 0; k < words; ++k)
            if (ready(dst[k], seq) || dst[k] != 0) fail("a prompt flag was still set after reset");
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

// A pass of two chunks over `halves` halves of layers: per card a stream that works (for each half and chunk: wait for the chunk's finished rows, take them out, say that its
// output is there) and one for the rounds (wait for that output, the first half of the round, the card's own rows made and put in their place, the second half, say so).
// one_ring: both chunks' rounds in one ring's buffers. host: 0, everything is launched before the first step runs; else one thread launches meanwhile, and where a card's own rows are made
// (its products) it is held until that card is through with all it has; 1: it launches card by card a whole round, 2: every card's first half, then the rest. What went wrong, or nothing
static std::string beside(int n, int halves, unsigned seed, bool one_ring, int host = 0) {
    enum { STEP, GO, WAIT_GO, MADE, DONE, WAIT_DONE, TAKE };
    struct Op { int what; PfRingOp o; int j; unsigned seq; };
    const int steps = fnx::pf_ring_steps(n);
    const unsigned all = (1u << n) - 1;
    std::mt19937 draw(seed + 4242u), rng(seed);
    // the numbers in the order the host launches: before the first half a second half of the round alone; attention exchanges take numbers in between
    std::vector<std::vector<Op>> work((size_t) n), ring((size_t) n);
    std::vector<std::pair<int, int>> launches;   // card and stream (1: the rounds') of each step, as the thread comes to it
    unsigned seq = 0;
    const auto round = [&](int j, int h) {
        const unsigned skip = draw() % 3u, first = h ? seq += 1 + skip : 0u, second = h < halves ? ++seq : 0u;
        const auto sum = [&](int g) {
            auto& r = ring[(size_t) g];
            const size_t had = r.size();
            if (h) {
                r.push_back({WAIT_GO, {}, j, (unsigned) h});
                for (const PfRingOp& o : fnx::pf_deal_plan(n, g, false)) r.push_back({STEP, o, j, first});
            }
            launches.insert(launches.end(), r.size() - had, {g, 1});
        };
        const auto make = [&](int g) {
            if (h < halves) ring[(size_t) g].push_back({MADE, {}, j, second}), launches.push_back({g, 1});
        };
        const auto gather = [&](int g) {
            auto& r = ring[(size_t) g];
            const size_t had = r.size();
            if (h < halves) {
                for (const PfRingOp& o : fnx::pf_deal_plan(n, g, true))
                    if (o.k != K::OUT) r.push_back({STEP, o, j, second});
            }
            r.push_back({DONE, {}, j, 0});
            launches.insert(launches.end(), r.size() - had, {g, 1});
        };
        if (host == 1)
            for (int g = 0; g < n; ++g) sum(g), make(g), gather(g);
        else
            fnx::pf_beside_submit((size_t) n, sum, make, gather, [](int, bool) {});
        return second;
    };
    unsigned rows[2] = {};
    for (int j = 0; j < 2; ++j) rows[j] = round(j, 0);
    for (int h = 0; h < halves; ++h)
        for (int j = 0; j < 2; ++j) {
            for (int g = 0; g < n; ++g) {
                auto& w = work[(size_t) g];
                const auto emit = [&](Op op) { w.push_back(op); launches.push_back({g, 0}); };
                fnx::pf_beside_take([&] { emit({WAIT_DONE, {}, j, (unsigned) h + 1}); },
                                    [&] { emit({TAKE, {}, j, rows[j]}); });
                emit({GO, {}, j, 0});
            }
            rows[j] = round(j, h + 1);
        }
    struct Ring {
        std::vector<Slot> in, ag;             // [set][hop], [set][part]
        std::vector<unsigned> flag, waited;   // [set][step]
        Slot send;
    };
    struct Card {
        size_t at[2] = {}, launched[2] = {};
        unsigned go[2] = {}, done[2] = {};
        Ring r[2];
        bool finished[2] = {};   // this card's part of chunk j's sum
    };
    const std::pair<int, int> late{(int) (draw() % (unsigned) n), 0};   // one card's work comes far behind the others'
    std::vector<Card> cd((size_t) n);
    for (Card& c : cd)
        for (Ring& r : c.r) r.in.resize(2 * (size_t) (n - 1)), r.ag.resize(2 * (size_t) n), r.flag.assign(2 * (size_t) steps, 0), r.waited.assign(2 * (size_t) steps, 0);
    size_t next_launch = 0;
    for (; !host && next_launch < launches.size(); ++next_launch) ++cd[(size_t) launches[next_launch].first].launched[launches[next_launch].second];
    for (;;) {
        std::vector<std::pair<int, int>> ready;
        bool left = false;
        if (next_launch < launches.size()) {
            const auto [g, st] = launches[next_launch];
            const Card& c = cd[(size_t) g];
            left = true;
            if ((st ? ring : work)[(size_t) g][c.launched[st]].what != MADE || (c.at[0] == c.launched[0] && c.at[1] == c.launched[1])) ready.push_back({n, 0});
        }
        for (int g = 0; g < n; ++g)
            for (int st = 0; st < 2; ++st) {
                const Card& c = cd[(size_t) g];
                const auto& ops = (st ? ring : work)[(size_t) g];
                if (c.at[st] == ops.size()) continue;
                left = true;
                if (c.at[st] == c.launched[st]) continue;
                const Op& x = ops[c.at[st]];
                if (x.what == WAIT_GO && c.go[x.j] < x.seq) continue;
                if (x.what == WAIT_DONE && c.done[x.j] < x.seq) continue;
                if (x.what == STEP && x.o.k == K::WAIT && c.r[one_ring ? 0 : x.j].flag[(x.seq & 1u) * (size_t) steps + (size_t) x.o.step] < x.seq) continue;
                ready.push_back({g, st});
            }
        if (!left) return "";
        if (ready.empty()) return "nobody can go on";
        std::pair<int, int> now = ready[rng() % ready.size()];
        for (int k = 0; k < 8 && now == late && rng() % 32u; ++k) now = ready[rng() % ready.size()];
        const auto [g, st] = now;
        const int mine = fnx::pf_ring_part(n, g);   // the part whose rows this card makes
        if (g == n) {
            const auto [to, stream] = launches[next_launch++];
            ++cd[(size_t) to].launched[stream];
            continue;
        }
        Card& c = cd[(size_t) g];
        const Op x = (st ? ring : work)[(size_t) g][c.at[st]++];
        Ring &r = c.r[one_ring ? 0 : x.j], &next = cd[(size_t) ((g + 1) % n)].r[one_ring ? 0 : x.j];
        const size_t set = x.seq & 1u;
        const std::string at = "card " + std::to_string(g) + ", round " + std::to_string(x.seq) + ": ";
        const auto put = [&](Slot& to, const Slot& v) { const bool ok = !to.full || to.consumed; to = v; to.consumed = false; return ok; };
        const auto here = [&](const Slot& v) { return v.full && v.seq == x.seq && (v.step < 0 || r.waited[set * (size_t) steps + (size_t) v.step] == x.seq); };
        if (x.what == GO) ++c.go[x.j];
        else if (x.what == DONE) ++c.done[x.j];
        else if (x.what == MADE) {
            if (x.seq > 2 && !std::exchange(c.finished[x.j], false)) return at + "rows made before their sum was there";
            if (!put(r.ag[set * (size_t) n + (size_t) mine], {true, x.seq, mine, all, -1, false})) return at + "its own rows written over ones that nobody took";
        } else if (x.what == TAKE) {
            for (int k = 0; k < n; ++k) {
                Slot& v = r.ag[set * (size_t) n + (size_t) k];
                if (!here(v) || v.part != k || v.addends != all) return at + "part " + std::to_string(k) + " taken is not this round's";
                v.consumed = true;
            }
        } else if (x.what == STEP) {
            const PfRingOp& o = x.o;
            const size_t hop = set * (size_t) (n - 1) + (size_t) std::max(0, o.hop), part = set * (size_t) n + (size_t) std::max(0, o.part), flag = set * (size_t) steps + (size_t) std::max(0, o.step);
            if (o.k == K::PACK) r.send = {true, x.seq, o.part, 1u << g, -1, false};
            else if (o.k == K::ADD) {
                Slot& v = r.in[hop];
                if (!here(v) || v.part != o.part || (v.addends >> g & 1u)) return at + "adds to what is not here";
                v.consumed = true;
                const Slot sum{true, x.seq, o.part, v.addends | 1u << g, -1, false};
                if (o.fin && (sum.addends != all || o.part != mine)) return at + "ends without its own part";
                if (o.fin) c.finished[x.j] = true;
                else r.send = sum;
            } else if (o.k == K::SEND || o.k == K::PASS) {
                Slot v = o.k == K::SEND ? r.send : r.ag[part];
                if (!here(v) || v.part != o.part) return at + "sends on what is not here";
                v.step = o.k == K::SEND ? o.hop : n - 1 + (mine - o.part + n) % n;   // the flag that comes behind it
                if (!put(o.k == K::SEND ? next.in[hop] : next.ag[part], v)) return at + "written over on the next card before it was taken";
            } else if (o.k == K::SIGNAL) next.flag[flag] = x.seq;
            else if (o.k == K::WAIT) r.waited[flag] = x.seq;
        }
    }
}

static void check_beside_failure() {
    struct LaunchFailed {};
    for (int phase = 0; phase != 3; ++phase) {
        std::vector<std::pair<int, bool>> released;
        int published[3] = {};
        const auto launch = [&](int p, int card) {
            if (p == phase && card == 1) throw LaunchFailed{};
            ++published[p];
        };
        try {
            fnx::pf_beside_submit(3, [&](int c) { launch(0, c); }, [&](int c) { launch(1, c); }, [&](int c) { launch(2, c); },
                                  [&](int c, bool gather) { released.emplace_back(c, gather); });
            fail("a mode 3 launch error did not propagate");
        } catch (const LaunchFailed&) {
            std::vector<std::pair<int, bool>> want;
            if (phase != 1) want = {{1, phase == 2}, {2, phase == 2}};
            if (released != want || published[phase] != 1 || (phase < 2 && published[2]))
                fail("a partial mode 3 round left peers waiting or published a gather after a failed product");
        }
    }
}

static void check_pass_handoff() {
    constexpr int full = 256, short_rows = 16;
    struct Stop {};
    std::vector<int> tokens(3 * full + short_rows);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = (int) i;
    const fnx::PassCut cut{full, 2};
    int pos = 0, drafts = 0, writer_at = 0;
    int after[4] = {};
    std::vector<bool> modes;
    fnx::PassSteps steps;
    steps.embed = [](size_t, const auto&) {};
    steps.run = [&](const std::vector<fnx::PfChunk>& chunks, const std::function<void()>& between) {
        modes.push_back(fnx::pf_beside_pass(3, chunks, short_rows, false, true, false));
        between();
        int ready = 0;
        fnx::pf_draft_handoff(true, [&] { ready = 1; }, [&] {
            if (ready != 1) fail("the draft residual wait came before sends");
            ready = 2;
        });
        fnx::prompt_drafts<1>(chunks, pos, [](int) -> int* { return nullptr; }, [&](int k) { return &after[k]; },
            [&](int token, int cell, int* out) {
                if (token != cell) fail("wrong next token handed to the draft layer");
                *out = token;
            },
            [&](size_t j) {
                pos += (int) chunks[j].tokens.size();
                if (ready != 2 || after[chunks[j].set] != pos) fail("draft ran without its residual or next token");
                ++drafts;
            });
    };
    steps.report = [&](int done) {
        if (done != 2 * full || pos != done || drafts != 2) fail("stopped before the whole pass and draft were ready");
        throw Stop{};
    };
    try {
        fnx::prompt_passes(tokens, (int) tokens.size(), cut, steps);
        fail("prompt did not stop at its pass boundary");
    } catch (const Stop&) {
        // Another lane can take a window while these host sets are available for reuse.
        std::fill_n(after, 4, -1);
        ++writer_at;
    }
    const auto uneven = fnx::pass_plan(2 * full - 1, cut);
    const std::vector<fnx::PfChunk> uneven_chunks{{std::vector<int>((size_t) uneven[0][0])}, {std::vector<int>((size_t) uneven[0][1])}};
    if (!fnx::pf_beside_pass(3, uneven_chunks, short_rows, false, true, false))
        fail("an uneven final pair of long chunks did not use mode 3");
    steps.report = [](int) {};
    std::vector<int> rest(tokens.begin() + pos, tokens.end());
    fnx::prompt_passes(rest, (int) tokens.size(), cut, steps);
    if (writer_at != 1 || pos != (int) tokens.size() || drafts != 4 || modes != std::vector<bool>{true, false})
        fail("prompt did not resume after the writer with its short last chunk");
}

int main() {
    check_sequence_start();
    check_beside_failure();
    check_pass_handoff();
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
    int found = 0;
    for (int n = 2; n <= fnx::NCARD_MAX; ++n) {
        if (!fnx::ncard_ok(n)) continue;
        for (unsigned seed = 0; seed < 2 * ORDERS; ++seed)
            if (const std::string bad = beside(n, 9, seed, false); !bad.empty()) { fail(std::to_string(n) + " cards, two chunks beside each other, order " + std::to_string(seed) + ": " + bad); break; }
        bool one = false;
        for (unsigned seed = 0; seed < 2 * ORDERS && !one; ++seed) one = !beside(n, 9, seed, true).empty();
        found += one;
        for (unsigned seed = 0; seed < ORDERS; ++seed) {
            if (const std::string bad = beside(n, 9, seed, false, 2); !bad.empty()) { fail(std::to_string(n) + " cards, launched while they run, order " + std::to_string(seed) + ": " + bad); break; }
            if (beside(n, 9, seed, false, 1) != "nobody can go on") { fail(std::to_string(n) + " cards, a card's whole round at once behind held products, order " + std::to_string(seed) + ": it got through"); break; }
        }
    }
    if (found != counts) fail("both chunks in one ring's buffers: found wrong for " + std::to_string(found) + " of " + std::to_string(counts) + " counts");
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
                "the box's stage tables (4+2, 2+2, 1+1) place every card; whole rounds and halves mixed: %d in a row, %d orders each; "
                "two chunks' halves beside each other's work: %d orders each, and with one ring for both a fault at every count; "
                "with the thread held at every product: %d orders each, and with a card's whole round at once it stands still in all of them\n",
                counts, fnx::NCARD_MAX, SUMS, ORDERS, stage_sizes, fnx::NCARD, stride, 2 * SUMS, 4 * ORDERS, 2 * ORDERS, ORDERS);
    return 0;
}
