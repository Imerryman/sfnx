// The settings that cut the card time of a decode window (docs/ds41-window.md), read in one place. FNX_DS41_WINDOW_FAST=1 turns all of them on, as they are served. Each has a
// switch of its own beside it, to take it back out (0, the ring's 1) or to try it alone.
//
// They meet in the same kernels and launches, so only sets that have run together on the cards are let in, with today's tokens and scores: WINDOW_TRIED. FNX_DS41_WINDOW_FAST=2
// turns nothing on and takes any set that can work, for the lab that tries one.
#pragma once
#include "env.hpp"
#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string>

namespace fnx::ds41 {
enum WindowBit : unsigned {
    WIN_RING = 1, WIN_ROUTER16 = 2, WIN_SMALL_CODE = 4, WIN_MERGE = 8, WIN_ENGRAM_SHARE = 16, WIN_SHARE = 32, WIN_SCORE_SHARE = 64, WIN_ONE_FENCE = 128, WIN_SUM_HALVES = 256,
    WIN_ALL = 511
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
    {WIN_ONE_FENCE, "FNX_DS41_ONE_FENCE", 0},
    {WIN_SUM_HALVES, "FNX_DS41_SUM_HALVES", 0},
};
constexpr unsigned WINDOW_TRIED[] = {   // six cards, 2026-12-23
    0, WIN_RING, WIN_ROUTER16, WIN_SMALL_CODE, WIN_MERGE, WIN_ENGRAM_SHARE, WIN_ONE_FENCE, WIN_SUM_HALVES,
    WIN_RING | WIN_MERGE | WIN_ROUTER16, WIN_RING | WIN_MERGE | WIN_ROUTER16 | WIN_SHARE,
    WIN_ALL, WIN_ALL & ~WIN_SCORE_SHARE,   // (both with two more that were taken out since)
};
struct WindowOption {
    unsigned on = 0;
    int ring = 0;   // RingMode
    bool has(WindowBit b) const { return (on & b) != 0; }
};
inline std::string window_names(unsigned bits) {
    std::string s;
    for (const auto& w : WINDOW_SWITCHES)
        if (bits & w.bit) s += (s.empty() ? "" : ", ") + std::string(w.name);
    return s.empty() ? "none" : s;
}
inline WindowOption window_option() {
    const long long fast = env_int("FNX_DS41_WINDOW_FAST", 0);
    if (fast < 0 || fast > 2) throw std::runtime_error("FNX_DS41_WINDOW_FAST: 0, 1 or 2");
    WindowOption o;
    for (const auto& w : WINDOW_SWITCHES) {
        const bool ring = w.bit == WIN_RING;
        const long long most = ring ? 3 : 1, v = env_int(w.name, fast == 1 ? most : 0);
        if (v < 0 || v > most) throw std::runtime_error(std::string(w.name) + (ring ? ": 0 to 3" : ": 0 or 1"));
        if (v == most) o.on |= w.bit;
        if (ring) o.ring = int(v);
    }
    for (const auto& w : WINDOW_SWITCHES)
        if ((o.on & w.bit) && (o.on & w.needs) != w.needs)
            throw std::runtime_error(std::string(w.name) + " needs " + window_names(w.needs) + (w.needs & WIN_RING ? " (the ring's 3)" : ""));
    if (fast == 2 || !o.on) return o;
    bool tried = o.ring == 1 || o.ring == 3;
    if (tried) tried = std::find(std::begin(WINDOW_TRIED), std::end(WINDOW_TRIED), o.on) != std::end(WINDOW_TRIED);
    if (!tried)
        throw std::runtime_error("FNX_DS41_RING=" + std::to_string(o.ring) + " with " + window_names(o.on & ~WIN_RING) + ": never run together (FNX_DS41_WINDOW_FAST=2 takes it, for a lab)");
    return o;
}
}  // namespace fnx::ds41
