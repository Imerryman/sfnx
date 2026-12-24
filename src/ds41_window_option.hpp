// The settings that cut the card time of a decode window (docs/ds41-window.md), read in one place as an Engine is made and kept by its cards (CardBuf::win): a later
// change of the environment touches no Engine that is there. FNX_DS41_WINDOW_FAST=1 turns the first eight on (WIN_ALL), as they are to be served. Each has a switch of its own beside
// it, to take it back out (0, the ring's 1) or to try it alone. The six behind them (WIN_MORE) go with all eight, and are off unless their own switches say otherwise.
//
// They meet in the same kernels and launches, so only sets that have run together on the cards are let in, with today's tokens and scores: WINDOW_TRIED.
// FNX_DS41_WINDOW_FAST=2 is the lab's: it turns nothing on and takes any set that can work, and the server refuses it.
#pragma once
#include "env.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fnx::ds41 {
enum WindowBit : unsigned {
    WIN_RING = 1, WIN_ROUTER16 = 2, WIN_SMALL_CODE = 4, WIN_MERGE = 8, WIN_ENGRAM_SHARE = 16, WIN_SHARE = 32, WIN_SCORE_SHARE = 64, WIN_SUM_HALVES = 128, WIN_ALL = 255,
    WIN_WITNESS_APART = 256, WIN_SHARED_PLANES = 512, WIN_LOADS_FIRST = 1024, WIN_WEIGHTS_ONCE = 2048, WIN_SHARE_ONE = 4096, WIN_LEAN_ATTENTION = 8192, WIN_MORE = 16128,
    WIN_SHARED_FIRST = 16384, WIN_SUM_PARTS = 32768, WIN_SUM_QUADS = 65536, WIN_H_INSIDE = 131072, WIN_ASK_NARROW = 262144, WIN_ONE_FENCE = 524288, WIN_LAB = 1032192   // (a lab's: in no set that a server may have)
};
struct WindowSwitch { unsigned bit; const char* name; unsigned needs; };
constexpr WindowSwitch WINDOW_SWITCHES[] = {
    {WIN_RING, "FNX_DS41_RING", 0},   // (its 3; 0 to 2 are the older rings)
    {WIN_ROUTER16, "FNX_DS41_ROUTER16", 0},
    {WIN_SMALL_CODE, "FNX_DS41_SMALL_CODE", 0},
    {WIN_MERGE, "FNX_DS41_MERGE", 0},
    {WIN_ENGRAM_SHARE, "FNX_DS41_ENGRAM_SHARE", 0},
    {WIN_SHARE, "FNX_DS41_SHARE", WIN_RING | WIN_MERGE | WIN_ROUTER16},
    {WIN_SCORE_SHARE, "FNX_DS41_SCORE_SHARE", WIN_MERGE},
    {WIN_SUM_HALVES, "FNX_DS41_SUM_HALVES", 0},
    {WIN_WITNESS_APART, "FNX_DS41_WITNESS_APART", WIN_RING},       // the word that a launch releases and acquires in a block of its own (ds41_words.cuh)
    {WIN_SHARED_PLANES, "FNX_DS41_SHARED_PLANES", WIN_SUM_HALVES},  // the shared expert over split rows, a step's loads before its sums (ds41_mxs.cuh)
    {WIN_LOADS_FIRST, "FNX_DS41_LOADS_FIRST", WIN_SUM_HALVES},      // the projections the same way (ds41_dense.cuh)
    {WIN_WEIGHTS_ONCE, "FNX_DS41_WEIGHTS_ONCE", WIN_ROUTER16 | WIN_SMALL_CODE | WIN_LOADS_FIRST | WIN_SHARED_PLANES},   // weights leave the L2 first (ds41_weights.cuh)
    {WIN_SHARE_ONE, "FNX_DS41_SHARE_ONE", WIN_SHARE},               // one program for a layer's two boundaries (ds41_share.cuh)
    {WIN_LEAN_ATTENTION, "FNX_DS41_LEAN_ATTENTION", WIN_MERGE},     // the attention's tiles in less code, its inputs all at once (ds41_attn_mma.cuh)
    {WIN_SHARED_FIRST, "FNX_DS41_SHARED_FIRST", WIN_SHARED_PLANES}, // the shared expert on a stream of higher priority than the routed ones' (ds41_engine.cu, layer_route)
    {WIN_SUM_PARTS, "FNX_DS41_SUM_PARTS", WIN_RING},               // the experts' parts added up by the sum between the cards as it reads them (ds41_ring.cuh, pairs)
    {WIN_SUM_QUADS, "FNX_DS41_SUM_QUADS", WIN_RING},               // four rounded values a word between the cards, not two exact ones (ds41_ring.cuh, quads): other bits
    {WIN_ASK_NARROW, "FNX_DS41_ASK_NARROW", 0},                    // a narrow card asks the CPU, counts and guesses, not the first one, which the others wait for (ds41_tier.cu, pool_asker)
    {WIN_ONE_FENCE, "FNX_DS41_ONE_FENCE", 0},                      // a request to the CPU behind one release (ds41_kernels.hpp, Publish)
    {WIN_H_INSIDE, "FNX_DS41_H_INSIDE", WIN_SUM_HALVES},            // the routed experts' gate, up and h in one launch (ds41_guh.cuh)
};
constexpr const char* WINDOW_FAST = "FNX_DS41_WINDOW_FAST";
constexpr unsigned WINDOW_TRIED[] = {   // one by one on top of what each needs, on six cards and on eight; all, on both; all but one with what stands on it, on six (2026-12-23 and 24)
    0, WIN_RING, WIN_ROUTER16, WIN_SMALL_CODE, WIN_MERGE, WIN_ENGRAM_SHARE, WIN_SUM_HALVES, WIN_RING | WIN_MERGE | WIN_ROUTER16, WIN_RING | WIN_MERGE | WIN_ROUTER16 | WIN_SHARE, WIN_MERGE | WIN_SCORE_SHARE,
    WIN_ALL, WIN_ALL ^ WIN_SMALL_CODE, WIN_ALL ^ WIN_ENGRAM_SHARE, WIN_ALL ^ WIN_SHARE, WIN_ALL ^ WIN_SCORE_SHARE, WIN_ALL ^ WIN_SUM_HALVES, WIN_ALL ^ (WIN_RING | WIN_SHARE),
    WIN_ALL ^ (WIN_ROUTER16 | WIN_SHARE), WIN_ALL ^ (WIN_MERGE | WIN_SHARE | WIN_SCORE_SHARE),
    WIN_ALL | WIN_MORE,   // eight cards, 2026-12-24
};
// This branch alone, which is for the bench's served loads and merges nowhere: over all of the served set a server may have any of these, so one can be left out without another build. The bench runs the
// set that it serves in a lab first, all at once and token for token. Not WIN_SUM_QUADS, which has other bits.
constexpr unsigned WIN_BENCH = WIN_LAB ^ WIN_SUM_QUADS;
struct WindowOption {
    unsigned on = 0;
    int ring = 0;       // RingMode
    bool lab = false;   // FNX_DS41_WINDOW_FAST=2
    bool has(WindowBit b) const { return (on & b) != 0; }
};
inline std::string window_names(unsigned bits) {
    std::string s;
    for (const auto& w : WINDOW_SWITCHES)
        if (bits & w.bit) s += (s.empty() ? "" : ", ") + std::string(w.name);
    return s.empty() ? "none" : s;
}
// How many letters lie between two names: one left out, put in, changed, or two next to each other the wrong way round
inline int window_letters(const std::string& a, const std::string& b) {
    std::vector<std::vector<int>> d(a.size() + 1, std::vector<int>(b.size() + 1));
    for (size_t i = 0; i <= a.size(); ++i)
        for (size_t j = 0; j <= b.size(); ++j) {
            if (!i || !j) { d[i][j] = int(i + j); continue; }
            d[i][j] = std::min({d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1])});
            if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) d[i][j] = std::min(d[i][j], d[i - 2][j - 2] + 1);
        }
    return d[a.size()][b.size()];
}
// The window's setting that `name` was probably meant to be, or null. No other setting of the sources is this near to one (ds41_contract_test).
inline const char* window_slip(const std::string& name) {
    const size_t pre = std::strlen("FNX_DS41_");
    if (name.compare(0, pre, "FNX_DS41_")) return nullptr;
    const char* near = nullptr;
    const auto look = [&](const char* known) {
        const std::string rest = known + pre;
        const int off = window_letters(name.substr(pre), rest);
        if (off && off <= (rest.size() > 5 ? 2 : 1)) near = known;
        return off == 0;
    };
    for (const auto& w : WINDOW_SWITCHES)
        if (look(w.name)) return nullptr;
    return look(WINDOW_FAST) ? nullptr : near;
}
inline WindowOption window_option() {
    for (char** e = environ; e && *e; ++e) {
        const std::string name(*e, std::strcspn(*e, "="));
        if (const char* meant = window_slip(name)) throw std::runtime_error(name + ": no setting of this name; " + meant + "?");
    }
    const long long fast = env_int(WINDOW_FAST, 0);
    if (fast < 0 || fast > 2) throw std::runtime_error("FNX_DS41_WINDOW_FAST: 0, 1 or 2");
    WindowOption o;
    o.lab = fast == 2;
    for (const auto& w : WINDOW_SWITCHES) {
        const bool ring = w.bit == WIN_RING;
        const long long most = ring ? 3 : 1, v = env_int(w.name, fast == 1 && (w.bit & WIN_ALL) ? most : 0);
        if (v < 0 || v > most) throw std::runtime_error(std::string(w.name) + (ring ? ": 0 to 3" : ": 0 or 1"));
        if (v == most) o.on |= w.bit;
        if (ring) o.ring = int(v);
    }
    for (const auto& w : WINDOW_SWITCHES)
        if ((o.on & w.bit) && (o.on & w.needs) != w.needs)
            throw std::runtime_error(std::string(w.name) + " needs " + window_names(w.needs) + (w.needs & WIN_RING ? " (the ring's 3)" : ""));
    if (o.lab || !o.on) return o;
    bool tried = o.ring == 1 || o.ring == 3;
    const unsigned held = (o.on & ~WIN_BENCH) == (WIN_ALL | WIN_MORE) ? WIN_ALL | WIN_MORE : o.on;
    if (tried) tried = std::find(std::begin(WINDOW_TRIED), std::end(WINDOW_TRIED), held) != std::end(WINDOW_TRIED);
    if (!tried)
        throw std::runtime_error("FNX_DS41_RING=" + std::to_string(o.ring) + " with " + window_names(o.on & ~WIN_RING) + ": never run together (FNX_DS41_WINDOW_FAST=2 takes it, for a lab)");
    return o;
}
// A graph's key: the lanes it is for, and all that its kernels were chosen by. For the graphs of a row count, which are for any lanes (FNX_DS41_GRAPH_BY_ROWS), with their slot. These
// are recorded before the first request and looked for with every window: both ask here.
inline std::vector<int> window_graph_key(std::vector<int> lanes, const WindowOption& o) {
    lanes.push_back(int(o.on)), lanes.push_back(o.ring);
    return lanes;
}
inline std::vector<int> rows_graph_key(int slot, const WindowOption& o) {
    std::vector<int> key = window_graph_key({-1}, o);
    key.push_back(-2), key.push_back(slot);
    return key;
}
// The cards of a stage deal the work out among two or four; one alone has nothing to share.
inline void window_stage(const WindowOption& o, int cards) {
    if (o.on && cards != 1 && cards != 2 && cards != 4)
        throw std::runtime_error(window_names(o.on) + ": for stages of two or four cards, not " + std::to_string(cards));
}
// FNX_DS41_LATE_CARD=CARD,WINDOW, the lab's alone: that card begins its part of that window (a ticket, from 1) 12 s after the others. They have given up by then, and the windows
// behind it are queued: none of them may give a token. 0: this card is never late.
inline unsigned late_window(const WindowOption& o, int card) {
    const char* v = std::getenv("FNX_DS41_LATE_CARD");
    if (!v || !*v) return 0;
    const char* comma = std::strchr(v, ',');
    long long who = -1, window = 0;
    if (!comma || !parse_whole(std::string(v, comma).c_str(), who) || !parse_whole(comma + 1, window) || who < 0 || window < 1 || window > 1000000)
        throw std::runtime_error("FNX_DS41_LATE_CARD: CARD,WINDOW");
    if (!o.lab) throw std::runtime_error("FNX_DS41_LATE_CARD needs FNX_DS41_WINDOW_FAST=2: it makes a window fail");
    return who == card ? unsigned(window) : 0u;
}
}  // namespace fnx::ds41
