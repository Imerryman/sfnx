// What the settings of ds41_tries.hpp and FNX_DS41_H_INSIDE stand on, asked in one place as an Engine is made: of what it really has, as it was loaded, not of what the environment says. A setting whose
// partner is missing or off would do nothing and say nothing: it is refused, with the reason, for a lab too. A server gets only what has run together. The line that settings_told makes is what is on.
#pragma once
#include "ds41_tries.hpp"
#include "ds41_window_option.hpp"
#include "env.hpp"
#include <stdexcept>
#include <string>

namespace fnx::ds41 {
struct Stands {
    bool planes = false;       // the experts in VRAM lie in two planes (FNX_DS41_MX_SPLIT=1 as the Model was loaded)
    int bulk_rows = 0;         // a bulk read's longest chunk (FNX_DS41_BULK_ROWS); 0: prompts are read in windows
    bool bulk_tiles = true;    // a bulk read's attention on the tensor cores (FNX_DS41_BULK_ATTN, on unless it says 0)
    bool fast = false;         // FNX_DS41_ATTN_FAST
    WindowOption win;
};
inline Stands stands(bool planes, int bulk_rows) { return {planes, bulk_rows, env_int("FNX_DS41_BULK_ATTN", 1) != 0, env_int("FNX_DS41_ATTN_FAST", 0) == 1, window_option()}; }
inline void settings_fit(unsigned tries, int tile_rows, const Stands& s) {
    const auto needs = [](bool on, bool has, const char* what) { if (on && !has) throw std::runtime_error(what); };
    const bool inside = s.win.has(WIN_H_INSIDE), carry = tries & TRY_GRID_CARRY, once = tries & TRY_QUERY_ONCE, tile = tries & TRY_TILE_BY_KEY, jobs = tries & TRY_SHORT_JOBS;
    needs(inside, s.planes, "FNX_DS41_H_INSIDE=1 needs FNX_DS41_MX_SPLIT=1: its kernel reads the experts in planes");
    needs(carry, s.fast, "FNX_DS41_GRID_CARRY=1 needs FNX_DS41_ATTN_FAST=1: it is the fast attention's scales that it takes otherwise");
    needs(once, s.win.has(WIN_MERGE), "FNX_DS41_QUERY_ONCE=1 needs FNX_DS41_MERGE=1 (FNX_DS41_WINDOW_FAST=1 has it)");
    needs(jobs, s.planes, "FNX_DS41_SHORT_JOBS=1 needs FNX_DS41_MX_SPLIT=1: its kernels read the experts in planes");
    needs(jobs, s.bulk_rows > 0, "FNX_DS41_SHORT_JOBS=1 needs FNX_DS41_BULK_ROWS: it is a bulk read's");
    needs(tile, s.bulk_rows > 0, "FNX_DS41_TILE_BY_KEY needs FNX_DS41_BULK_ROWS: it is a bulk read's");
    needs(tile, s.bulk_tiles, "FNX_DS41_TILE_BY_KEY: not with FNX_DS41_BULK_ATTN=0, which has no tiles");
    needs(tile, tile_rows <= s.bulk_rows, "FNX_DS41_TILE_BY_KEY: from more rows on than a chunk has (FNX_DS41_BULK_ROWS), so in none");
    if (s.win.lab) return;
    needs(tries, false, "FNX_DS41_GRID_CARRY, _QUERY_ONCE, _SHORT_JOBS and _TILE_BY_KEY are a lab's (FNX_DS41_WINDOW_FAST=2)");
}
inline std::string settings_told(unsigned tries, int tile_rows, const Stands& s) {
    std::string on = s.win.has(WIN_H_INSIDE) ? "FNX_DS41_H_INSIDE" : "";
    for (const auto& t : TRIES)
        if (tries & t.bit) on += (on.empty() ? "" : ", ") + std::string(t.name) + (t.bit == TRY_TILE_BY_KEY ? " in chunks from " + std::to_string(tile_rows) + " rows on" : "");
    return "ds41 kernels in another shape: " + (on.empty() ? "none" : on) + "; experts in planes " + std::to_string(int(s.planes)) + ", bulk chunks of up to " + std::to_string(s.bulk_rows) + " rows";
}
}  // namespace fnx::ds41
