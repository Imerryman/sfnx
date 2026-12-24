// What the settings of ds41_tries.hpp, FNX_DS41_H_INSIDE and FNX_DS41_BULK_UNPACK stand on, asked in one place as an Engine is made: of what it really has, as it was loaded, not of what the environment says. A setting whose
// partner is missing or off would do nothing and say nothing: it is refused, with the reason, for a lab too. A server gets only what has run together. The line that settings_told makes is what is on.
#pragma once
#include "ds41_bulk_plan.hpp"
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
    int bulk_shared = 0;       // a chunk's rows beside somebody who writes (FNX_DS41_BULK_SHARED); 0: as long as alone
    int bulk_least = 0;        // shorter prompts are read in windows (FNX_DS41_BULK_LEAST)
    bool unpack = false;       // FNX_DS41_BULK_UNPACK
};
inline Stands stands(bool planes, int bulk_rows) { return {planes, bulk_rows, env_int("FNX_DS41_BULK_ATTN", 1) != 0, env_int("FNX_DS41_ATTN_FAST", 0) == 1, window_option(), int(env_int("FNX_DS41_BULK_SHARED", 0)), int(env_int("FNX_DS41_BULK_LEAST", BULK_LEAST)), bulk_unpack_option()}; }
// What a server may have of all these: this, whole, or none. It is what has been served together (1224-164528-arm8-best); a part of it, other chunks, other prompts in bulk or another number of rows have not
constexpr int SERVED_CHUNK = 4096, SERVED_BESIDE = 2048, SERVED_LEAST = 32, SERVED_TILE_ROWS = 2048;
inline bool served_whole(unsigned tries, int tile_rows, const Stands& s) {
    unsigned all = 0;
    for (const auto& t : TRIES) all |= t.bit;
    return tries == all && tile_rows == SERVED_TILE_ROWS && s.unpack && s.win.on == WIN_WHOLE && s.bulk_rows == SERVED_CHUNK && s.bulk_shared == SERVED_BESIDE && s.bulk_least == SERVED_LEAST;
}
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
    needs(s.unpack, s.bulk_rows > 0, "FNX_DS41_BULK_UNPACK=1 needs FNX_DS41_BULK_ROWS: it is a bulk read's");
    needs(tries & TRY_LIVE_SUMS, inside, "FNX_DS41_LIVE_SUMS=1 needs FNX_DS41_H_INSIDE=1: it is that kernel's");
    needs(tries & TRY_DOWN_REGS, s.planes && s.win.has(WIN_SUM_HALVES), "FNX_DS41_DOWN_REGS=1 needs FNX_DS41_MX_SPLIT=1 and FNX_DS41_SUM_HALVES=1");
    if (s.win.lab) return;
    for (const auto& t : WINDOW_TRIES) tries &= ~unsigned(t.bit);
    needs(tries || s.unpack || inside, served_whole(tries, tile_rows, s),
          "FNX_DS41_H_INSIDE, _GRID_CARRY, _QUERY_ONCE, _SHORT_JOBS, _BULK_UNPACK and _TILE_BY_KEY=2048 have run all together, over FNX_DS41_WINDOW_FAST=1 with the eight settings behind it, in chunks of "
          "FNX_DS41_BULK_ROWS=4096 and FNX_DS41_BULK_SHARED=2048 with FNX_DS41_BULK_LEAST=32: a server gets them so or not at all (FNX_DS41_WINDOW_FAST=2 takes others, for a lab)");
}
inline std::string settings_told(unsigned tries, int tile_rows, const Stands& s) {
    std::string on = s.win.has(WIN_H_INSIDE) ? "FNX_DS41_H_INSIDE" : "";
    for (const auto& t : TRIES)
        if (tries & t.bit) on += (on.empty() ? "" : ", ") + std::string(t.name) + (t.bit == TRY_TILE_BY_KEY ? " in chunks from " + std::to_string(tile_rows) + " rows on" : "");
    for (const auto& t : WINDOW_TRIES)
        if (tries & t.bit) on += (on.empty() ? "" : ", ") + std::string(t.name);
    if (s.unpack) on += std::string(on.empty() ? "" : ", ") + "FNX_DS41_BULK_UNPACK";
    return "ds41 kernels in another shape: " + (on.empty() ? "none" : on) + "; experts in planes " + std::to_string(int(s.planes)) + ", bulk chunks of up to " + std::to_string(s.bulk_rows) + " rows";
}
}  // namespace fnx::ds41
