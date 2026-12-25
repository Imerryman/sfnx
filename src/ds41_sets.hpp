// What the settings of ds41_tries.hpp, FNX_DS41_H_INSIDE and FNX_DS41_BULK_UNPACK stand on, asked in one place as an Engine is made: of what it really has, as it was loaded, not of what the environment says. A setting whose
// partner is missing or off would do nothing and say nothing: it is refused, with the reason, for a lab too. A server gets only what has run together. The line that settings_told makes is what is on.
#pragma once
#include "ds41_bulk_plan.hpp"
#include "ds41_tries.hpp"
#include "ds41_window_option.hpp"
#include "env.hpp"
#include <algorithm>
#include <iterator>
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
    bool draft_cards = false;  // the drafter's head and chain over the last stage's cards: they keep room for it (DraftPlacement::part as the Model was loaded; FNX_DS41_DRAFT_CARDS)
    BulkOption bulk;           // a bulk read's settings, of which the prices of an expert on the CPU are asked here (FNX_DS41_BULK_CPU_US)
    int line = 0;              // prompts one behind the other through the stages (FNX_DS41_READ_LINE)
};
inline Stands stands(bool planes, const BulkOption& bulk, bool draft_cards) {
    return {planes, bulk.rows, env_int("FNX_DS41_BULK_ATTN", 1) != 0, env_int("FNX_DS41_ATTN_FAST", 0) == 1, window_option(), int(env_int("FNX_DS41_BULK_SHARED", 0)), int(env_int("FNX_DS41_BULK_LEAST", BULK_LEAST)),
            bulk_unpack_option(), draft_cards, bulk, int(env_int("FNX_DS41_READ_LINE", 0))};
}
// What a server may have of all these: one set, whole, or none. It is that of serve/sfnx-ds41-8card.json, and these runs on eight cards stand behind it (all of 2026-12-24):
//   1224-164528-arm8-best, 1224-170244-arm8-best-omni   served to agents with every line of it, but for the read prices, which were 141,65,22.5,1024. A build before its parts came into main, with an older form of prompts in line
//   1224-223537-closing-win1   a lab, today's kernels and the drafter over four cards, on against off: the same tokens, bits and scores. Experts that stay, no prompts in line
//   1224-224633-gate-both      the read prices 0,80,10,8192 beside experts that have moved, on the older build as well: replies as near to those before as moved experts leave them. Not served with the rest yet
// A part of it, other chunks, other prompts in bulk, other prices or another number of rows have not run.
constexpr int SERVED_CHUNK = 4096, SERVED_BESIDE = 2048, SERVED_LEAST = 32, SERVED_TILE_ROWS = 2048;
struct ReadPrices { double least, each, row; int rows; };
constexpr ReadPrices SERVED_PRICES[] = {{0, 80, 10, 8192}, {141, 65, 22.5, 1024}};
inline bool served_prices(const BulkOption& o) {
    return std::any_of(std::begin(SERVED_PRICES), std::end(SERVED_PRICES), [&](const ReadPrices& p) { return o.cpu_least == p.least && o.cpu_each == p.each && o.cpu_row == p.row && o.cpu_rows == p.rows; });
}
inline bool served_whole(unsigned tries, int tile_rows, const Stands& s) {
    unsigned all = 0;
    for (const auto& t : TRIES) all |= t.bit;
    return tries == all && tile_rows == SERVED_TILE_ROWS && s.unpack && s.win.on == WIN_WHOLE && s.bulk_rows == SERVED_CHUNK && s.bulk_shared == SERVED_BESIDE && s.bulk_least == SERVED_LEAST &&
           s.draft_cards && served_prices(s.bulk) && (s.line == 0 || s.line == 2);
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
    if (s.win.lab) return;
    needs(tries || s.unpack || inside, served_whole(tries, tile_rows, s),
          "FNX_DS41_H_INSIDE, _GRID_CARRY, _QUERY_ONCE, _SHORT_JOBS, _BULK_UNPACK and _TILE_BY_KEY=2048 have run all together, over FNX_DS41_WINDOW_FAST=1 with the eight settings behind it, in chunks of "
          "FNX_DS41_BULK_ROWS=4096 and FNX_DS41_BULK_SHARED=2048 with FNX_DS41_BULK_LEAST=32, beside FNX_DS41_DRAFT_CARDS=1, FNX_DS41_BULK_CPU_US=0,80,10,8192 or 141,65,22.5,1024, and FNX_DS41_READ_LINE=2 or 0: "
          "a server gets them so or not at all (FNX_DS41_WINDOW_FAST=2 takes others, for a lab)");
}
inline std::string settings_told(unsigned tries, int tile_rows, const Stands& s) {
    std::string on = s.win.has(WIN_H_INSIDE) ? "FNX_DS41_H_INSIDE" : "";
    for (const auto& t : TRIES)
        if (tries & t.bit) on += (on.empty() ? "" : ", ") + std::string(t.name) + (t.bit == TRY_TILE_BY_KEY ? " in chunks from " + std::to_string(tile_rows) + " rows on" : "");
    if (s.unpack) on += std::string(on.empty() ? "" : ", ") + "FNX_DS41_BULK_UNPACK";
    return "ds41 kernels in another shape: " + (on.empty() ? "none" : on) + "; experts in planes " + std::to_string(int(s.planes)) + ", bulk chunks of up to " + std::to_string(s.bulk_rows) + " rows";
}
}  // namespace fnx::ds41
