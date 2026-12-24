// The expert tier on the CPU alone (src/expert_tier.hpp, src/tier_dev.hpp, with the CPU pool of src/cpu_pool.hpp):
//   placement   DeepSeek's start (data/expert-routes-ds41.bin; where it comes from: data/ds41-start/README.md): the
//               file is whole and the one that was judged; the share its layers' first 5 .. 75% of experts have, and
//               what our stages hold of it on six cards and on eight, against figures worked out from the file apart
//               from this code; per byte with unequal experts; smoothing; ties; a budget that fits nothing
//   admission   the rule's cases: a lone cold pick never evicts, hysteresis, one swap a layer in flight, the cap, the
//               rotation, the decay, finish and cancel
//   replay      DeepSeek-shaped traffic (40 layers x 384 experts, 6 picks a row, windows of 6 rows), swaps landing a
//               window apart as the engine's two flips do, on six cards' stages with traffic from the start's scores:
//               a placement that takes a quarter of the experts for their neighbours (admission's gain); the start
//               itself (no loss); traffic whose hot set moves halfway through
//   mailbox     the cards' side (src/tier_dev.hpp, the publish and wait kernels' own functions, through FakeCard)
//               against the real pool and service at Nano's expert shape (768 -> 4096 -> 768, relu(16 tanh(x/16))^2),
//               two arena parts: windows' picks into entries (against a plain grouping: one entry a distinct cold expert
//               with every row that picked it, across lanes and draft rows), sequence numbers over tags, calls and
//               slots (a slot's last answer never passes for the next call), self-answered calls (the service never sees
//               them), the rows the card adds bit for bit against the scalar reference; the timeout (service held), the
//               late answer after it, aborts (an expert the arena lacks, abort_pending, stop) and the engine's restart
//               (the tag wrap: a zeroed mailbox, a new service, small numbers again; the largest tag's numbers)
// Exits 1 after reporting every failure.
//   bin/tier_test [placement] [admission] [replay] [mailbox]   (default: all)
// Utilities for the tier's runs on the cards (tools/tier_gpu.sh), no python needed there:
//   bin/tier_test cut REF.bin NP NS PROMPT.bin CONT.lgr   the first NP tokens as a prompt file, the next NS as the
//                                                         continuation fnx_run logits reads (an .lgr of tokens only)
//   bin/tier_test invert ROUTES.bin OUT.bin               a route profile with every block's ranking turned over
//                                                         (Nano's shape): placed by it, the hottest experts go to RAM
//   bin/tier_test lgrcmp REF.lgr OTHER.lgr [MAX_KL MIN_TOP1]   ref/lgrcmp.py's top-1 agreement and KL(ref || other)
//                                                         over both top-64s; with the bars, exit 1 past them
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../src/cpu_mailbox.hpp"
#include "../src/cpu_mx_ref.hpp"
#include "../src/cpu_pool.hpp"
#include "../src/expert_tier.hpp"
#include "../src/numa_arena.hpp"
#include "../src/tier_dev.hpp"
#include "ref_tokens.hpp"

#ifndef FNX_DIR
#error "FNX_DIR is unset: build through the Makefile (make bin/tier_test)"
#endif

using namespace fnx;

namespace {

int fails = 0;
void fail(const std::string& m) {
    std::printf("FAIL: %s\n", m.c_str());
    ++fails;
}
void ok(const std::string& m) { std::printf("ok: %s\n", m.c_str()); }
void check(bool c, const std::string& m) { c ? ok(m) : fail(m); }
std::string f4(double x) {
    char b[32];
    std::snprintf(b, sizeof b, "%.4f", x);
    return b;
}
std::string f1(double x) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f", x);
    return b;
}

uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull) {}
    uint32_t u32() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t) (s >> 32);
    }
    double u01() { return ((double) (u32() >> 5) * 67108864.0 + (double) (u32() >> 6)) * (1.0 / 9007199254740992.0); }
    float uni() { return (float) (u32() >> 8) * (1.0f / 16777216.0f); }
    float normal() {
        const float a = std::max(uni(), 1e-7f), b = uni();
        return std::sqrt(-2.0f * std::log(a)) * std::cos(6.28318531f * b);
    }
    int below(int n) { return (int) (u32() % (uint32_t) n); }
};

// ---------------------------------------------------------------- DeepSeek's start (40 layers x 384 experts)
constexpr int DS_NL = 40, DS_NE = 384, DS_K = 6;
const char* const START = FNX_DIR "/data/expert-routes-ds41.bin";
using Counts = std::vector<std::vector<double>>;   // [layer][expert]

Counts decode_counts(const std::string& path) {
    const std::vector<uint32_t> p = tier::read_profile(path, DS_NL, DS_NE);
    Counts c((size_t) DS_NL, std::vector<double>((size_t) DS_NE));
    for (int l = 0; l < DS_NL; ++l)
        for (int e = 0; e < DS_NE; ++e) c[(size_t) l][(size_t) e] = p[(size_t) l * DS_NE + e];
    return c;
}

// The start's scores as traffic. What a layer's scores lack of 2^31 lies on its first expert (data/ds41-start), which is
// picked about as often as the second.
Counts as_traffic(Counts c) {
    for (std::vector<double>& x : c) {
        const auto first = std::max_element(x.begin(), x.end());
        *first = 0;
        *first = *std::max_element(x.begin(), x.end());
    }
    return c;
}

double topk_cover(const std::vector<double>& c, double frac) {
    std::vector<double> s(c);
    std::sort(s.begin(), s.end(), std::greater<double>());
    const int k = (int) std::lround(frac * (double) s.size());
    double t = 0, kk = 0;
    for (size_t i = 0; i < s.size(); ++i) t += s[i], kk += i < (size_t) k ? s[i] : 0;
    return t > 0 ? kk / t : 0;
}

// Our stages: layers, and the experts their cards held in loads of 23 December 2026
struct Stage {
    int l0, l1, experts;
};
using Stages = std::vector<Stage>;
const Stages SIX = {{0, 27, 3856}, {27, 40, 1335}}, EIGHT = {{0, 20, 4351}, {20, 40, 3937}};

// placement by stage (every DeepSeek expert the same bytes: the budget counts experts)
std::vector<std::vector<char>> place_stages(const Counts& c, const Stages& stages) {
    std::vector<std::vector<char>> keep;
    for (const Stage& S : stages) {
        std::vector<tier::PlaceLayer> L;
        for (int l = S.l0; l < S.l1; ++l) L.push_back({1.0, c[(size_t) l]});
        for (std::vector<char>& k : tier::place(L, S.experts)) keep.push_back(std::move(k));
    }
    return keep;
}

void test_placement() {
    {   // damaged, or another file: that one needs its own figures here
        const std::vector<uint32_t> p = tier::read_profile(START, DS_NL, DS_NE);
        uint64_t sum = 0xcbf29ce484222325ull;   // FNV-1a over the file's bytes
        for (uint32_t x : p)
            for (int i = 0; i < 32; i += 8) sum = (sum ^ (x >> i & 255)) * 0x100000001b3ull;
        int whole = 0;
        for (int l = 0; l < DS_NL; ++l)
            whole += std::accumulate(p.begin() + l * DS_NE, p.begin() + (l + 1) * DS_NE, (uint64_t) 0) == 1ull << 31;
        check(whole == DS_NL, "the start's scores add up to 2^31 in " + std::to_string(whole) + " of 40 layers");
        check(sum == 0x69837ff0725f41daull, "the start is the file that was judged, byte for byte");
    }
    const Counts start = decode_counts(START), traffic = as_traffic(start);
    auto near = [](double x, double want) { return std::fabs(x - want) <= 0.00006; };
    {   // mean over layers of the share the top 5 .. 75% of a layer's experts take
        const double fr[7] = {0.05, 0.10, 0.20, 0.27, 0.37, 0.50, 0.75};
        const double want[7] = {0.3874, 0.5403, 0.7262, 0.8089, 0.8876, 0.9496, 0.9939};
        std::string got;
        bool good = true;
        for (int i = 0; i < 7; ++i) {
            double m = 0;
            for (const std::vector<double>& x : traffic) m += topk_cover(x, fr[i]) / DS_NL;
            got += " " + f4(m);
            good = good && near(m, want[i]);
        }
        check(good, "top-k coverage of the start's scores:" + got);
    }
    for (const bool eight : {false, true}) {   // what the stages hold
        const Stages& stages = eight ? EIGHT : SIX;
        const double want[2][2] = {{0.8811, 0.8421}, {0.9612, 0.9680}};
        const auto keep = place_stages(start, stages);
        std::string got;
        bool good = true, full = true;
        for (size_t s = 0; s < stages.size(); ++s) {
            double cov = 0;
            long n = 0;
            for (int l = stages[s].l0; l < stages[s].l1; ++l) {
                cov += tier::coverage(traffic[(size_t) l], keep[(size_t) l]) / (stages[s].l1 - stages[s].l0);
                n += std::count(keep[(size_t) l].begin(), keep[(size_t) l].end(), 1);
            }
            got += " " + f4(cov);
            good = good && near(cov, want[eight][s]);
            full = full && n == stages[s].experts;
        }
        const std::string cards = eight ? "eight cards" : "six cards";
        check(full, cards + ": every stage holds as many experts as it has room for");
        check(good, cards + ": the stages hold" + got + " of the start's scores");
    }
    {   // per byte: A's experts cost 2, B's 1; no smoothing
        std::vector<tier::PlaceLayer> L = {{2.0, {8, 4, 2, 1, 1}}, {1.0, {4, 4, 4, 2, 1}}};
        tier::PlaceOpts o;
        o.smooth = 0;
        auto k5 = tier::place(L, 5, o), k4 = tier::place(L, 4, o), k0 = tier::place(L, 0, o);
        const std::vector<char> a5 = {1, 0, 0, 0, 0}, b5 = {1, 1, 1, 0, 0}, a4 = {0, 0, 0, 0, 0}, b4 = {1, 1, 1, 1, 0}, z = {0, 0, 0, 0, 0};
        check(k5[0] == a5 && k5[1] == b5, "per byte: 5 bytes take B's three hottest (1 byte each) and A's hottest (2 bytes)");
        check(k4[0] == a4 && k4[1] == b4, "per byte: 4 bytes skip A's hottest (it no longer fits) and take B's fourth");
        check(k0[0] == z && k0[1] == z, "a budget of 0 keeps nothing");
    }
    {   // smoothing: price = ((1 - s) share + s / n) / bytes; a layer with no picks is spread evenly
        const tier::PlaceLayer A{2.0, {6, 2, 1, 1}}, Z{1.0, {0, 0, 0, 0}};
        const double pa = tier::price(A, 0), pz = tier::price(Z, 3);
        check(std::fabs(pa - (0.9 * 0.6 + 0.1 / 4) / 2.0) < 1e-12 && std::fabs(pz - 0.25) < 1e-12,
              "smoothed price per byte: 0.9 share + 0.1 / n, a layer with no picks at 1 / n");
        // ties: equal prices go to the lower layer first, then the higher count, then the lower id
        std::vector<tier::PlaceLayer> T = {{1.0, {1, 1, 1, 1}}, {1.0, {1, 1, 1, 1}}};
        const auto kt = tier::place(T, 3);
        const std::vector<char> t0 = {1, 1, 1, 0}, t1 = {0, 0, 0, 0};
        check(kt[0] == t0 && kt[1] == t1, "ties: the lower layer, then the lower expert id");
    }
}

// ---------------------------------------------------------------- admission's rule
void test_admission() {
    const int NE = 8;
    auto fresh = [&](int nl) {
        std::vector<std::vector<char>> r((size_t) nl, std::vector<char>((size_t) NE, 0));
        for (auto& x : r) std::fill(x.begin(), x.begin() + 4, 1);   // 0..3 in VRAM, 4..7 cold
        return r;
    };
    auto window = [&](tier::Admission& a, std::vector<std::pair<int, int>> picks, int rows, std::vector<uint32_t> each = {}) {
        std::vector<uint32_t> c((size_t) a.layers() * NE, 0);
        for (size_t i = 0; i < picks.size(); ++i) c[(size_t) picks[i].first * NE + picks[i].second] += each.empty() ? 1u : each[i];
        a.window(c.data(), rows);
    };
    auto is = [](const tier::Swap& s, int l, int in, int out) { return s.layer == l && s.in == in && s.out == out; };
    {
        tier::Admission a(fresh(2));
        window(a, {{0, 5}}, 1);
        check(a.tick().empty(), "a lone cold pick never evicts (heat 1 is not over 1.25 x 0 + 1)");
        window(a, {{0, 5}}, 1);
        auto s = a.tick();
        check(s.size() == 1 && is(s[0], 0, 5, 0), "a second pick swaps it in for the coldest resident (layer 0: 5 in, 0 out)");
        window(a, {{0, 6}, {0, 6}, {0, 6}}, 3);
        check(a.tick().empty() && a.inflight() == 1, "no second swap of a layer while its first is in flight");
        a.finish(s[0]);
        check(a.resident(0, 5) && !a.resident(0, 0) && a.inflight() == 0, "finish: the new expert resident, the old one cold");
        auto s2 = a.tick();
        check(s2.size() == 1 && is(s2[0], 0, 6, 1), "then the layer's next swap (6 in, 1 out)");
        a.cancel(s2[0]);
        check(!a.resident(0, 6) && a.resident(0, 1) && a.inflight() == 0 && a.cancelled == 1, "cancel leaves both where they were");
    }
    {   // hysteresis: residents at heat 10, a cold expert at 12 stays out (12 <= 13.5), at 14 comes in
        tier::Admission a(fresh(1));
        window(a, {{0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}}, 1, {10, 10, 10, 10, 12});
        check(a.tick().empty(), "hysteresis: 12 against residents at 10 stays out (needs over 1.25 x 10 + 1)");
        window(a, {{0, 4}}, 1, {2});
        auto s = a.tick();
        check(s.size() == 1 && s[0].in == 4, "hysteresis: at 14 it comes in");
    }
    {   // the cap and the rotation: three layers want a swap, two at once
        tier::HeatOpts o;
        o.inflight = 2;
        tier::Admission a(fresh(3), o);
        window(a, {{0, 4}, {1, 4}, {2, 4}}, 1, {3, 3, 3});
        auto s = a.tick();
        check(s.size() == 2 && s[0].layer == 0 && s[1].layer == 1, "the cap: two swaps of three wanted");
        window(a, {{0, 5}, {1, 5}, {2, 4}}, 1, {3, 3, 3});
        check(a.tick().empty(), "the cap holds while both are in flight");
        a.finish(s[0]);
        window(a, {{0, 5}, {1, 5}, {2, 4}}, 1, {3, 3, 3});
        auto s2 = a.tick();
        check(s2.size() == 1 && s2[0].layer == 2, "a freed place goes to the waiting layer (the tick's start rotates)");
    }
    {   // decay: every 256 rows every heat times 0.9
        tier::Admission a(fresh(1));
        window(a, {{0, 4}}, 100);
        window(a, {}, 156);
        check(std::fabs(a.heat(0, 4) - 0.9f) < 1e-6f, "decay: 1 pick, then 256 rows: heat 0.9");
    }
}

// ---------------------------------------------------------------- a replay of DeepSeek-shaped traffic
struct Dist {   // per layer: k distinct experts a row, each with its share of the layer's counts
    std::vector<std::vector<double>> cdf;
    explicit Dist(const Counts& c) {
        for (const auto& row : c) {
            std::vector<double> s(row.size());
            double t = 0;
            for (size_t e = 0; e < row.size(); ++e) s[e] = t += row[e];
            for (double& x : s) x /= t;
            cdf.push_back(std::move(s));
        }
    }
    void row(Rng& r, int l, int k, int* out) const {
        const std::vector<double>& c = cdf[(size_t) l];
        for (int j = 0; j < k;) {
            const int e = (int) (std::upper_bound(c.begin(), c.end(), r.u01()) - c.begin());
            if (e >= (int) c.size()) continue;
            bool dup = false;
            for (int q = 0; q < j; ++q) dup = dup || out[q] == e;
            if (!dup) out[j++] = e;
        }
    }
};

struct ReplayOut {
    double stat_all = 0, adm_all = 0, stat_late = 0, adm_late = 0;
    uint64_t swaps = 0;
};
// windows of `rows` rows; the traffic's distribution changes every phase_w windows (cycling through `phases`). A swap
// started at a window's end flips its new expert in before the next window and its old one out before the one after,
// as the engine's two flips do (the copy in, then the arena's fill)
ReplayOut replay(const std::vector<std::vector<char>>& place0, const std::vector<const Dist*>& phases, int phase_w, int windows, int rows,
                 const tier::HeatOpts& o, uint64_t seed) {
    tier::Admission adm(place0, o);
    std::vector<std::vector<char>> dev = place0;
    struct Ev {
        int at;
        tier::Swap s;
        int step;
    };
    std::deque<Ev> ev;
    std::vector<uint32_t> cnt((size_t) DS_NL * DS_NE);
    Rng rng(seed);
    uint64_t n_all = 0, hs_all = 0, ha_all = 0, n_late = 0, hs_late = 0, ha_late = 0;
    int picks[DS_K];
    for (int w = 0; w < windows; ++w) {
        while (!ev.empty() && ev.front().at <= w) {
            const Ev x = ev.front();
            ev.pop_front();
            if (x.step == 1) {
                dev[(size_t) x.s.layer][(size_t) x.s.in] = 1;
                ev.push_back({w + 1, x.s, 2});
            } else {
                dev[(size_t) x.s.layer][(size_t) x.s.out] = 0;
                adm.finish(x.s);
            }
        }
        const Dist& d = *phases[(size_t) (w / phase_w) % phases.size()];
        std::fill(cnt.begin(), cnt.end(), 0u);
        const bool late = w >= windows / 2;
        for (int r = 0; r < rows; ++r)
            for (int l = 0; l < DS_NL; ++l) {
                d.row(rng, l, DS_K, picks);
                for (int e : picks) {
                    ++cnt[(size_t) l * DS_NE + e];
                    const bool hs = place0[(size_t) l][(size_t) e], ha = dev[(size_t) l][(size_t) e];
                    ++n_all, hs_all += hs, ha_all += ha;
                    if (late) ++n_late, hs_late += hs, ha_late += ha;
                }
            }
        adm.window(cnt.data(), rows);
        for (const tier::Swap& s : adm.tick()) ev.push_back({w + 1, s, 1});
    }
    ReplayOut out;
    out.stat_all = (double) hs_all / n_all, out.adm_all = (double) ha_all / n_all;
    out.stat_late = (double) hs_late / n_late, out.adm_late = (double) ha_late / n_late;
    out.swaps = adm.started;
    return out;
}

void test_replay() {
    const Counts start = decode_counts(START), traffic = as_traffic(start);
    // moved: every layer's experts renumbered, the same skew with another hot set. mistaken: two of eight experts have
    // each other's scores
    Counts moved = traffic, mistaken = start;
    for (int l = 0; l < DS_NL; ++l) {
        for (int e = 0; e < DS_NE; ++e) moved[(size_t) l][(size_t) ((e + 192 + 37 * l) % DS_NE)] = traffic[(size_t) l][(size_t) e];
        for (int e = 0; e < DS_NE; e += 8) std::swap(mistaken[(size_t) l][(size_t) e], mistaken[(size_t) l][(size_t) e + 1]);
    }
    const Dist ours(traffic), dmoved(moved);
    const int W = 12000, ROWS = 6;
    const tier::HeatOpts o;
    const auto t0 = std::chrono::steady_clock::now();
    auto line = [](const char* what, const ReplayOut& r) {
        std::printf("   %s: hit static %s%% -> with admission %s%% (second half %s%% -> %s%%), %llu swaps\n", what, f1(100 * r.stat_all).c_str(),
                    f1(100 * r.adm_all).c_str(), f1(100 * r.stat_late).c_str(), f1(100 * r.adm_late).c_str(), (unsigned long long) r.swaps);
    };
    const ReplayOut a = replay(place_stages(mistaken, SIX), {&ours}, W, W, ROWS, o, 1);
    line("a quarter of the experts mistaken for their neighbours", a);
    check(a.adm_late - a.stat_late >= 0.01, "admission's gain: a quarter of the experts mistaken for their neighbours, +" +
                                                f1(100 * (a.adm_late - a.stat_late)) + " points of hit rate (second half, " + std::to_string(W) +
                                                " windows of 6 rows)");
    const ReplayOut b = replay(place_stages(start, SIX), {&ours}, W, W, ROWS, o, 2);
    line("placed by the start, its own traffic", b);
    check(b.adm_late - b.stat_late >= -0.003, "no loss on the placement's own traffic: " + f1(100 * (b.adm_late - b.stat_late)) + " points");
    const ReplayOut c = replay(place_stages(start, SIX), {&ours, &dmoved}, W / 2, W, ROWS, o, 3);
    line("placed by the start, the hot set moved halfway", c);
    check(c.adm_late - c.stat_late >= 0.10, "after the hot set moves, admission recovers " + f1(100 * (c.adm_late - c.stat_late)) +
                                                " points over the static placement");
    // not a check: Maya's margin swaps often on traffic that does not change (each swap a copy over PCIe); a stricter
    // rule's trade, for the window's tuning (FNX_TIER_MARGIN, FNX_TIER_PLUS)
    tier::HeatOpts strict;
    strict.margin = 2.0;
    strict.plus = 4.0;
    const ReplayOut a2 = replay(place_stages(mistaken, SIX), {&ours}, W, W, ROWS, strict, 1);
    line("margin 2 + 4: a quarter of the experts mistaken for their neighbours", a2);
    const ReplayOut b2 = replay(place_stages(start, SIX), {&ours}, W, W, ROWS, strict, 2);
    line("margin 2 + 4: placed by the start, its own traffic", b2);
    std::printf("   (replays took %.1f s)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

// ---------------------------------------------------------------- the cards' side of the mailbox
void rand_mx(std::vector<uint8_t>& v, size_t blocks, Rng& r) {
    v.resize(blocks * 17);
    for (size_t b = 0; b < blocks; ++b) {
        uint8_t* p = v.data() + b * 17;
        p[0] = (uint8_t) (118 + r.below(6));
        for (int j = 1; j < 17; ++j) p[j] = (uint8_t) r.u32();
    }
}

void test_mailbox() {
    using namespace fnx::cpu;
    const ExpertShape s{768, 4096, 768, 512, false, Act::RELU2};
    s.check();
    const float lim = 16.0f;   // Nano's tanh cap
    const int NLAY = 3, COLD = 24, CAND = 48, K = 10;
    Rng r(7);
    // each layer: 48 candidate experts, the first 24 cold (in the arena), the others in "VRAM"
    std::vector<std::vector<int>> cand((size_t) NLAY);
    std::vector<std::vector<char>> cold_of((size_t) NLAY, std::vector<char>((size_t) s.nexp, 0));
    struct Src {
        std::vector<uint8_t> up, down;
    };
    std::vector<std::vector<Src>> src((size_t) NLAY, std::vector<Src>((size_t) s.nexp));
    const Topology topo = topology();
    int node = -1;
    for (int n : topo.nodes)
        if (topo.mem_ok(n)) {
            node = n;
            break;
        }
    if (node < 0) {
        fail("mailbox: no NUMA node this process may run on and take memory from");
        return;
    }
    NumaArena A(s, {node, node}, std::vector<int>((size_t) NLAY, COLD));
    for (int l = 0; l < NLAY; ++l) {
        std::vector<int> ids((size_t) s.nexp);
        for (int e = 0; e < s.nexp; ++e) ids[(size_t) e] = e;
        for (int e = s.nexp - 1; e > 0; --e) std::swap(ids[(size_t) e], ids[(size_t) r.below(e + 1)]);
        cand[(size_t) l].assign(ids.begin(), ids.begin() + CAND);
        for (int i = 0; i < COLD; ++i) {
            const int e = cand[(size_t) l][(size_t) i];
            Src& x = src[(size_t) l][(size_t) e];
            rand_mx(x.up, (size_t) s.ff * s.kb(), r);
            rand_mx(x.down, (size_t) s.n_out * s.nb(), r);
            A.fill(l, i, nullptr, x.up.data(), x.down.data());
            A.set_slot(l, e, i);
            cold_of[(size_t) l][(size_t) e] = 1;
        }
    }
    PoolOpts po;
    po.threads = 2;
    po.spin_us = 200;
    CpuPool pool(A, po);
    const int b0[2] = {A.b0(0), A.b0(1)}, b1[2] = {A.b1(0), A.b1(1)};
    const std::string tag = "mailbox (Nano's experts, two parts on node " + std::to_string(node) + ")";

    for (int slots : {64, 8}) {
        const MbLayout L{s.k_in, s.n_out, 2, MB_ROWS * K, slots};
        const size_t bytes = (L.bytes() + 4095) / 4096 * 4096;
        void* box = std::aligned_alloc(4096, bytes);
        std::memset(box, 0, bytes);
        SvcOpts so;
        so.lim = {lim};
        so.idle_us = 2000;
        so.nap_us = 20;
        auto svc = std::make_unique<MbService>(pool, std::vector<MbService::Box>{{box, L}}, so);
        const tier::FakeCard card{L, box, K};
        int calls = 0, published = 0, self = 0, stale_bad = 0, ent_bad = 0, row_bad = 0, wait_bad = 0, svc_saw_self = 0;
        int multi = 0;   // entries with more than one row (batched across rows)
        std::vector<float> ref_out((size_t) 2 * MB_ROWS * L.part_row());
        const uint32_t tags = slots == 64 ? 16 : 8;   // (the scalar reference takes ~8 ms a row and expert)
        for (uint32_t t = 1; t <= tags; ++t)
            for (int l = 0; l < NLAY; ++l) {
                ++calls;
                const int T = t % 5 == 0 && l == 1 ? MB_ROWS : 1 + r.below(8);   // a full window now and then
                const bool vram_only = (t + (uint32_t) l) % 7 == 0;   // a window with no cold pick: answers itself
                std::vector<int> ex((size_t) T * K);
                std::vector<float> w((size_t) T * K);
                for (int row = 0; row < T; ++row)
                    for (int j = 0; j < K;) {
                        const int e = cand[(size_t) l][(size_t) (vram_only ? COLD + r.below(CAND - COLD) : r.below(CAND))];
                        bool dup = false;
                        for (int q = 0; q < j; ++q) dup = dup || ex[(size_t) row * K + q] == e;
                        if (dup) continue;
                        ex[(size_t) row * K + j] = e;
                        w[(size_t) row * K + j] = 0.05f + 0.4f * r.uni();
                        ++j;
                    }
                std::vector<uint8_t> q8((size_t) T * L.q8_row());
                std::vector<float> x((size_t) s.k_in);
                for (int row = 0; row < T; ++row) {
                    for (float& v : x) v = r.normal();
                    ref::q81_row(x.data(), s.k_in, q8.data() + (size_t) row * L.q8_row());
                }
                const uint32_t seq = tier::call_seq(t, l);
                const int sl = L.slot_of(seq);
                // the slot's last answer (another call's) must not pass for this one
                if (tier::wait_state(__atomic_load_n(&L.resp(box, sl)->seq, __ATOMIC_ACQUIRE), seq) != tier::W_PENDING) ++stale_bad;
                const uint64_t req0 = svc->stats().requests;
                auto cold = [&](int e) { return cold_of[(size_t) l][(size_t) e] != 0; };
                const int ne = card.publish(seq, l, T, ex.data(), w.data(), cold, q8.data());
                // the plain grouping: one entry a distinct cold expert in first-pick order, its rows ascending
                std::vector<MbEnt> want;
                std::map<int, int> at;
                for (int i = 0; i < T * K; ++i) {
                    if (!cold(ex[(size_t) i])) continue;
                    auto it = at.find(ex[(size_t) i]);
                    if (it == at.end()) {
                        it = at.emplace(ex[(size_t) i], (int) want.size()).first;
                        want.push_back(MbEnt{});
                        want.back().expert = ex[(size_t) i];
                    }
                    MbEnt& E = want[(size_t) it->second];
                    E.row[E.n] = (uint8_t) (i / K);
                    E.w[E.n] = w[(size_t) i];
                    ++E.n;
                }
                const int st = card.wait(seq, 10000000000ull, now_ns);
                if (st != tier::W_DONE) {
                    if (wait_bad++ < 3) fail(tag + ": call " + std::to_string(seq) + " not answered (" + std::to_string(st) + ")");
                    continue;
                }
                if (ne != (int) want.size()) {
                    if (ent_bad++ < 3) fail(tag + ": " + std::to_string(ne) + " entries published, " + std::to_string(want.size()) + " distinct cold experts");
                    continue;
                }
                if (ne == 0) {
                    ++self;
                    if (svc->stats().requests != req0) ++svc_saw_self;
                    continue;
                }
                ++published;
                MbReqHead* rq = L.req(box, sl);
                const MbEnt* got = L.ent(rq);
                bool same = rq->layer == l && rq->nrows == T && rq->nent == ne;
                for (int i = 0; i < ne && same; ++i) {
                    same = got[i].expert == want[(size_t) i].expert && got[i].n == want[(size_t) i].n;
                    for (int k = 0; k < got[i].n && same; ++k) same = got[i].row[k] == want[(size_t) i].row[k] && got[i].w[k] == want[(size_t) i].w[k];
                    multi += got[i].n > 1;
                }
                same = same && std::memcmp(L.q8(rq), q8.data(), q8.size()) == 0;
                if (!same && ent_bad++ < 3) fail(tag + ": call " + std::to_string(seq) + "'s request is not the plain grouping of its picks");
                // the rows the card adds: every part's partial of each row in resp.rows, against the scalar reference
                std::vector<ref::Expert> rex((size_t) ne);
                for (int i = 0; i < ne; ++i) {
                    const Src& x = src[(size_t) l][(size_t) want[(size_t) i].expert];
                    rex[(size_t) i] = ref::Expert{nullptr, x.up.data(), x.down.data()};
                }
                float* outs[2] = {ref_out.data(), ref_out.data() + (size_t) MB_ROWS * L.part_row()};
                const uint32_t mask = ref::batch(s, lim, 2, b0, b1, q8.data(), L.q8_row(), want.data(), ne, rex.data(), outs, L.part_row());
                MbRespHead* a = L.resp(box, sl);
                bool rows_same = a->rows == mask && a->parts == 2;
                for (int p = 0; p < 2 && rows_same; ++p)
                    for (int row = 0; row < T && rows_same; ++row)
                        if (mask >> row & 1)
                            rows_same = std::memcmp(L.part(a, p, row), outs[p] + (size_t) row * L.part_row(), (size_t) s.n_out * 4) == 0;
                if (!rows_same && row_bad++ < 3) fail(tag + ": call " + std::to_string(seq) + "'s rows differ from the scalar reference");
            }
        const std::string at = tag + ", " + std::to_string(slots) + " slots";
        if (!stale_bad && !ent_bad && !row_bad && !wait_bad && !svc_saw_self)
            ok(at + ": " + std::to_string(calls) + " calls over " + std::to_string(tags) + " tags x " + std::to_string(NLAY) + " layers: " + std::to_string(published) +
               " published, their entries the plain grouping (" + std::to_string(multi) + " entries of 2 or more rows) and the rows bit for bit the "
               "scalar reference's; " + std::to_string(self) + " answered themselves, unseen by the service; no slot's last answer passed for the next call");
        else
            fail(at + ": stale " + std::to_string(stale_bad) + ", entries " + std::to_string(ent_bad) + ", rows " + std::to_string(row_bad) + ", waits " +
                 std::to_string(wait_bad) + ", self-answers seen " + std::to_string(svc_saw_self));
        if (slots != 64) {
            svc.reset();
            std::free(box);
            continue;
        }

        // the failure paths, on the 64-slot mailbox (tags past the sequence's)
        auto one_call = [&](uint32_t t, int l, bool lacking = false) {
            // a single-row window with three cold picks (or, lacking: one the arena does not hold)
            std::vector<int> ex((size_t) K);
            std::vector<float> w((size_t) K, 0.1f);
            for (int j = 0; j < K; ++j) ex[(size_t) j] = cand[(size_t) l][(size_t) (j < 3 ? j : COLD + j)];
            if (lacking) ex[0] = cand[(size_t) l][(size_t) (COLD + 1)];   // a "VRAM" expert the card thinks cold
            std::vector<float> xf((size_t) s.k_in);
            for (float& v : xf) v = r.normal();
            std::vector<uint8_t> q8(L.q8_row());
            ref::q81_row(xf.data(), s.k_in, q8.data());
            auto cold = [&](int e) { return cold_of[(size_t) l][(size_t) e] != 0 || (lacking && e == ex[0]); };
            const uint32_t seq = tier::call_seq(t, l);
            card.publish(seq, l, 1, ex.data(), w.data(), cold, q8.data());
            return seq;
        };
        uint32_t err = 0;
        {   // the timeout: the service held, no answer within the card's limit; the engine's abort answers it
            svc->hold(true);
            const uint32_t seq = one_call(100, 0);
            const auto w0 = now_ns();
            const int st = card.wait(seq, 30000000ull, now_ns);
            const double ms = (now_ns() - w0) / 1e6;
            svc->abort_pending(MB_ERR_STOP);
            const int st2 = card.wait(seq, 5000000000ull, now_ns, &err);
            svc->hold(false);
            check(st == -1 && ms >= 30 && st2 == tier::W_ABORT && err == MB_ERR_STOP,
                  tag + ": the service held, the card's wait gives up after " + f1(ms) + " ms (limit 30); abort_pending then answers it aborted (STOP)");
        }
        {   // a late answer: held past the card's limit, then let go: the call is answered after all
            svc->hold(true);
            const uint32_t seq = one_call(101, 1);
            const int st = card.wait(seq, 20000000ull, now_ns);
            svc->hold(false);
            const int st2 = card.wait(seq, 5000000000ull, now_ns);
            check(st == -1 && st2 == tier::W_DONE, tag + ": held past the limit, the call is answered once the service goes on");
        }
        {   // a card that gave up on a call republishes its slot while the service may still be computing the abandoned
            // one: its body is overwritten with garbage (16 rows a entry, each row 255, past any window), then the slot's
            // next call is published. The service computes copies only (cpu_mailbox.hpp), so nothing is read out of
            // bounds, and the next call's rows come back bit for bit; the abandoned call is computed from its copy or
            // refused, its answer never read
            int bad = 0, served = 0;
            std::vector<float> ref_b((size_t) 2 * MB_ROWS * L.part_row());
            for (int rep = 0; rep < 6; ++rep) {
                const int l = rep % NLAY, TA = MB_ROWS;
                std::vector<int> ea((size_t) TA * K);
                std::vector<float> wa((size_t) TA * K, 0.2f);
                for (int row = 0; row < TA; ++row)   // every pick cold: the longest computation a window can ask
                    for (int j = 0; j < K; ++j) ea[(size_t) row * K + j] = cand[(size_t) l][(size_t) ((row + j) % COLD)];
                std::vector<uint8_t> qa((size_t) TA * L.q8_row());
                std::vector<float> xf((size_t) s.k_in);
                for (int row = 0; row < TA; ++row) {
                    for (float& v : xf) v = r.normal();
                    ref::q81_row(xf.data(), s.k_in, qa.data() + (size_t) row * L.q8_row());
                }
                auto cold = [&](int e) { return cold_of[(size_t) l][(size_t) e] != 0; };
                const uint32_t sa = tier::call_seq(300 + 2 * (uint32_t) rep, l);
                card.publish(sa, l, TA, ea.data(), wa.data(), cold, qa.data());
                std::this_thread::sleep_for(std::chrono::microseconds(400 * rep));   // before, while and after its copy
                MbReqHead* rq = L.req(box, L.slot_of(sa));
                MbEnt* E = L.ent(rq);
                for (int i = 0; i < L.max_ent; ++i) {
                    E[i].expert = r.below(s.nexp);
                    E[i].n = MB_ENT_ROWS;
                    for (int k = 0; k < MB_ENT_ROWS; ++k) E[i].row[k] = 255, E[i].w[k] = 3.0f;
                }
                std::memset(L.q8(rq), 0x7f, (size_t) MB_ROWS * L.q8_row());
                rq->nrows = MB_ROWS;
                rq->nent = (uint16_t) L.max_ent;
                // the slot's next call: a window of 1..8 rows, cold and VRAM picks
                const int TB = 1 + r.below(8);
                std::vector<int> eb((size_t) TB * K);
                std::vector<float> wb((size_t) TB * K);
                for (int row = 0; row < TB; ++row)
                    for (int j = 0; j < K;) {
                        const int e = cand[(size_t) l][(size_t) r.below(CAND)];
                        bool dup = false;
                        for (int q = 0; q < j; ++q) dup = dup || eb[(size_t) row * K + q] == e;
                        if (dup) continue;
                        eb[(size_t) row * K + j] = e;
                        wb[(size_t) row * K + j] = 0.05f + 0.4f * r.uni();
                        ++j;
                    }
                std::vector<uint8_t> qb((size_t) TB * L.q8_row());
                for (int row = 0; row < TB; ++row) {
                    for (float& v : xf) v = r.normal();
                    ref::q81_row(xf.data(), s.k_in, qb.data() + (size_t) row * L.q8_row());
                }
                const uint32_t sb = tier::call_seq(301 + 2 * (uint32_t) rep, l);
                const int ne = card.publish(sb, l, TB, eb.data(), wb.data(), cold, qb.data());
                const int st = card.wait(sb, 20000000000ull, now_ns);
                if (st != tier::W_DONE) {
                    if (bad++ < 3) fail(tag + ": the republished slot's call " + std::to_string(sb) + " was not answered (" + std::to_string(st) + ")");
                    continue;
                }
                if (ne == 0) continue;
                // the plain grouping of B's picks and the reference's parts
                std::vector<MbEnt> want;
                std::map<int, int> at;
                for (int i = 0; i < TB * K; ++i) {
                    if (!cold(eb[(size_t) i])) continue;
                    auto it = at.find(eb[(size_t) i]);
                    if (it == at.end()) {
                        it = at.emplace(eb[(size_t) i], (int) want.size()).first;
                        want.push_back(MbEnt{});
                        want.back().expert = eb[(size_t) i];
                    }
                    MbEnt& W = want[(size_t) it->second];
                    W.row[W.n] = (uint8_t) (i / K);
                    W.w[W.n] = wb[(size_t) i];
                    ++W.n;
                }
                std::vector<ref::Expert> rex;
                for (const MbEnt& W : want) {
                    const Src& x = src[(size_t) l][(size_t) W.expert];
                    rex.push_back(ref::Expert{nullptr, x.up.data(), x.down.data()});
                }
                float* outs[2] = {ref_b.data(), ref_b.data() + (size_t) MB_ROWS * L.part_row()};
                const uint32_t mask = ref::batch(s, lim, 2, b0, b1, qb.data(), L.q8_row(), want.data(), (int) want.size(), rex.data(), outs, L.part_row());
                MbRespHead* a = L.resp(box, L.slot_of(sb));
                bool same = a->rows == mask;
                for (int pp = 0; pp < 2 && same; ++pp)
                    for (int row = 0; row < TB && same; ++row)
                        if (mask >> row & 1) same = std::memcmp(L.part(a, pp, row), outs[pp] + (size_t) row * L.part_row(), (size_t) s.n_out * 4) == 0;
                if (!same && bad++ < 3) fail(tag + ": the republished slot's call " + std::to_string(sb) + " came back wrong");
                served += same;
            }
            check(!bad, tag + ": a call abandoned and its slot rewritten with garbage (rows 255) while the service may compute it, 6 times at 0 to 2 "
                              "ms: the slot's next call answered bit for bit each time (" + std::to_string(served) + " with cold experts), nothing "
                              "read out of bounds");
        }
        {   // the card's table says cold, the arena has no copy: refused (MB_ERR_COLD), the next call served
            const uint32_t seq = one_call(102, 2, true);
            const int st = card.wait(seq, 5000000000ull, now_ns, &err);
            const uint32_t seq2 = one_call(103, 2);
            const int st2 = card.wait(seq2, 5000000000ull, now_ns);
            check(st == tier::W_ABORT && err == MB_ERR_COLD && st2 == tier::W_DONE,
                  tag + ": an expert the arena lacks is refused (COLD) and the window's next call is served");
        }
        {   // stop with a call pending: answered aborted (STOP), no card left waiting out its limit
            svc->hold(true);
            const uint32_t seq = one_call(104, 0);
            svc->stop();
            const int st = card.wait(seq, 5000000000ull, now_ns, &err);
            check(st == tier::W_ABORT && err == MB_ERR_STOP, tag + ": stop() answers the pending call aborted (STOP)");
        }
        {   // the engine's tag wrap: a zeroed mailbox and a new service, the numbers small again; then the largest tag's
            svc.reset();
            std::memset(box, 0, bytes);
            svc = std::make_unique<MbService>(pool, std::vector<MbService::Box>{{box, L}}, so);
            const uint32_t seq = one_call(1, 0);
            const int st = card.wait(seq, 5000000000ull, now_ns);
            const uint32_t big = tier::call_seq((1u << 24) - 1, 63);
            const uint32_t seq2 = one_call((1u << 24) - 1, 1);
            const int st2 = card.wait(seq2, 5000000000ull, now_ns);
            check(st == tier::W_DONE && st2 == tier::W_DONE && big < MB_SEQ_END && (big ^ MB_ABORT) != big,
                  tag + ": restarted (zeroed, a new service), tag 1 is served again; the largest tag's numbers (to " + std::to_string(big) +
                      ") stay under MB_SEQ_END");
        }
        svc.reset();
        std::free(box);
    }
}

// ---------------------------------------------------------------- utilities for the runs on the cards
void put_tokens(const std::string& path, const std::vector<int>& t) {   // ref_tokens' format: a "tokens" record of floats
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error(path + ": cannot write");
    const uint32_t nl = 6, nd = 1;
    const int64_t ne = (int64_t) t.size();
    std::fwrite(&nl, 4, 1, f);
    std::fwrite("tokens", 1, 6, f);
    std::fwrite(&nd, 4, 1, f);
    std::fwrite(&ne, 8, 1, f);
    for (int x : t) {
        const float v = (float) x;
        std::fwrite(&v, 4, 1, f);
    }
    if (std::fclose(f) != 0) throw std::runtime_error(path + ": write failed");
}

int util_cut(int argc, char** argv) {
    if (argc != 7) throw std::runtime_error("cut REF.bin NP NS PROMPT.bin CONT.lgr");
    const std::vector<int> t = ref_tokens(argv[2]);
    const int np = std::atoi(argv[3]), ns = std::atoi(argv[4]);
    if (np < 1 || ns < 1 || (size_t) (np + ns) > t.size()) throw std::runtime_error("cut: " + std::to_string(t.size()) + " tokens in " + argv[2]);
    put_tokens(argv[5], std::vector<int>(t.begin(), t.begin() + np));
    std::FILE* f = std::fopen(argv[6], "wb");
    if (!f) throw std::runtime_error(std::string(argv[6]) + ": cannot write");
    const uint32_t k = 0;
    std::fwrite("LGR1", 1, 4, f);
    std::fwrite(&k, 4, 1, f);
    const int32_t n32 = np, s32 = ns;
    std::fwrite(&n32, 4, 1, f);
    for (int i = 0; i < np; ++i) {
        const int32_t v = t[(size_t) i];
        std::fwrite(&v, 4, 1, f);
    }
    std::fwrite(&s32, 4, 1, f);
    for (int i = 0; i < ns; ++i) {
        const int32_t v = t[(size_t) (np + i)];
        const float lse = 0;
        std::fwrite(&v, 4, 1, f);
        std::fwrite(&lse, 4, 1, f);
    }
    if (std::fclose(f) != 0) throw std::runtime_error(std::string(argv[6]) + ": write failed");
    std::printf("cut: %d prompt tokens to %s, the next %d to %s\n", np, argv[5], ns, argv[6]);
    return 0;
}

int util_invert(int argc, char** argv) {
    if (argc != 4) throw std::runtime_error("invert ROUTES.bin OUT.bin");
    const int NLN = 40, NEN = 512;   // Nano's [decode | prompt][40][512]
    std::vector<uint32_t> p = tier::read_profile(argv[2], NLN, NEN);
    for (int h = 0; h < 2; ++h)
        for (int l = 0; l < NLN; ++l) {
            uint32_t* row = &p[((size_t) h * NLN + l) * NEN];
            const uint32_t mx = *std::max_element(row, row + NEN);
            if (mx == 0) continue;
            for (int e = 0; e < NEN; ++e) row[e] = mx + 1 - row[e];
        }
    std::FILE* f = std::fopen(argv[3], "wb");
    if (!f || std::fwrite(p.data(), 4, p.size(), f) != p.size() || std::fclose(f) != 0) throw std::runtime_error(std::string(argv[3]) + ": write failed");
    std::printf("invert: %s with every block's ranking turned over to %s\n", argv[2], argv[3]);
    return 0;
}

struct Lgr {
    std::vector<int32_t> prompt;
    struct Step {
        int32_t taken;
        float lse;
        std::vector<int32_t> id;
        std::vector<float> v;
    };
    std::vector<Step> steps;
};
Lgr read_lgr(const char* path) {
    Lgr L;
    std::FILE* f = std::fopen(path, "rb");
    char magic[4];
    uint32_t k = 0;
    int32_t np = 0, ns = 0;
    auto bad = [&] {
        if (f) std::fclose(f);
        return std::runtime_error(std::string(path) + ": not a whole .lgr file");
    };
    if (!f || std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "LGR1", 4) || std::fread(&k, 4, 1, f) != 1 || std::fread(&np, 4, 1, f) != 1 || np < 0)
        throw bad();
    L.prompt.resize((size_t) np);
    if (std::fread(L.prompt.data(), 4, L.prompt.size(), f) != L.prompt.size() || std::fread(&ns, 4, 1, f) != 1 || ns < 0) throw bad();
    for (int i = 0; i < ns; ++i) {
        Lgr::Step s;
        if (std::fread(&s.taken, 4, 1, f) != 1 || std::fread(&s.lse, 4, 1, f) != 1) throw bad();
        s.id.resize(k);
        s.v.resize(k);
        for (uint32_t j = 0; j < k; ++j)
            if (std::fread(&s.id[j], 4, 1, f) != 1 || std::fread(&s.v[j], 4, 1, f) != 1) throw bad();
        L.steps.push_back(std::move(s));
    }
    std::fclose(f);
    return L;
}

int util_lgrcmp(int argc, char** argv) {
    if (argc != 4 && argc != 6) throw std::runtime_error("lgrcmp REF.lgr OTHER.lgr [MAX_KL MIN_TOP1]");
    const Lgr r = read_lgr(argv[2]), o = read_lgr(argv[3]);
    if (r.prompt != o.prompt) throw std::runtime_error("lgrcmp: different prompts");
    const size_t n = std::min(r.steps.size(), o.steps.size());
    if (n == 0 || r.steps[0].id.empty() || o.steps[0].id.empty()) throw std::runtime_error("lgrcmp: no steps with logits to compare");
    int agree = 0;
    std::vector<double> kls;
    for (size_t i = 0; i < n; ++i) {
        const Lgr::Step &a = r.steps[i], &b = o.steps[i];
        if (a.taken != b.taken) throw std::runtime_error("lgrcmp: step " + std::to_string(i) + ": the files took different tokens");
        agree += a.id[0] == b.id[0];
        std::map<int32_t, float> ma, mb;
        for (size_t j = 0; j < a.id.size(); ++j) ma[a.id[j]] = a.v[j];
        for (size_t j = 0; j < b.id.size(); ++j) mb[b.id[j]] = b.v[j];
        std::map<int32_t, char> all;
        for (const auto& x : ma) all[x.first] = 1;
        for (const auto& x : mb) all[x.first] = 1;
        double kl = 0;
        for (const auto& x : all) {
            const auto ia = ma.find(x.first), ib = mb.find(x.first);
            const double p = std::exp((double) (ia != ma.end() ? ia->second : a.v.back()) - a.lse);
            const double q = std::exp((double) (ib != mb.end() ? ib->second : b.v.back()) - b.lse);
            if (p > 0 && q > 0) kl += p * std::log(p / q);
        }
        kls.push_back(std::max(kl, 0.0));
    }
    double mean = 0;
    for (double k : kls) mean += k;
    mean /= (double) n;
    std::vector<double> s(kls);
    std::sort(s.begin(), s.end());
    std::printf("%zu steps: top-1 agrees at %d (%.2f%%); KL(ref||other) mean %.2e, median %.2e, max %.2e\n", n, agree, 100.0 * agree / n, mean, s[n / 2],
                s.back());
    if (argc == 6) {
        const double max_kl = std::atof(argv[4]), min_top1 = std::atof(argv[5]);
        if (mean > max_kl || 100.0 * agree / n < min_top1) {
            std::printf("BREACH: KL mean %.2e (bar %.2e), top-1 %.2f%% (bar %.2f%%)\n", mean, max_kl, 100.0 * agree / n, min_top1);
            return 1;
        }
        std::printf("within KL mean <= %.2e, top-1 >= %.2f%%\n", max_kl, min_top1);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "cut") return util_cut(argc, argv);
        if (argc > 1 && std::string(argv[1]) == "invert") return util_invert(argc, argv);
        if (argc > 1 && std::string(argv[1]) == "lgrcmp") return util_lgrcmp(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tier_test: %s\n", e.what());
        return 2;
    }
    std::vector<std::string> want(argv + 1, argv + argc);
    auto on = [&](const char* k) { return want.empty() || std::find(want.begin(), want.end(), k) != want.end(); };
    for (const std::string& w : want)
        if (w != "placement" && w != "admission" && w != "replay" && w != "mailbox") {
            std::fprintf(stderr, "usage: tier_test [placement] [admission] [replay] [mailbox]\n");
            return 2;
        }
    try {
        if (on("placement")) test_placement();
        if (on("admission")) test_admission();
        if (on("replay")) test_replay();
        if (on("mailbox")) test_mailbox();
    } catch (const std::exception& e) {
        fail(std::string("exception: ") + e.what());
    }
    if (fails) {
        std::printf("tier_test: %d FAILED\n", fails);
        return 1;
    }
    std::printf("tier_test: all passed\n");
    return 0;
}
