// What the settings of ds41_tries.hpp, FNX_DS41_H_INSIDE and FNX_DS41_BULK_UNPACK stand on, asked in one place as an Engine is made: of what it really has, as it was loaded, not of what the environment says. A setting whose
// partner is missing or off would do nothing and say nothing: it is refused, with the reason, for a lab too. A server gets only what has run together. The line that settings_told makes is what is on.
#pragma once
#include "ds41_bulk_plan.hpp"
#include "ds41_tries.hpp"
#include "ds41_visits.hpp"
#include "ds41_window_option.hpp"
#include "env.hpp"
#include <stdexcept>
#include <string>
#include <utility>

namespace fnx::ds41 {
struct Stands {
    bool planes = false;       // the experts in VRAM lie in two planes (FNX_DS41_MX_SPLIT=1 as the Model was loaded)
    int bulk_rows = 0;         // a bulk read's longest chunk (FNX_DS41_BULK_ROWS); 0: prompts are read in windows
    bool bulk_tiles = true;    // a bulk read's attention on the tensor cores (FNX_DS41_BULK_ATTN, on unless it says 0)
    bool fast = false;         // FNX_DS41_ATTN_FAST
    WindowOption win;
    bool unpack = false;       // FNX_DS41_BULK_UNPACK
    BulkOption bulk;           // a bulk read as its settings were read: its chunks, and how its experts are dealt out between the cards and the CPU
    BulkShare share;           // its rows beside somebody who writes (FNX_DS41_BULK_SHARED)
    ReadLine line;             // prompts one behind the other through the stages (FNX_DS41_READ_LINE)
    int draft_cards = 1;       // so many cards have the drafter's head and chain (FNX_DS41_DRAFT_CARDS, where the loaded plan has room for it)
    int pool = 0;              // positions of all conversations on the cards, as planned (FNX_DS41_POOL_POSITIONS)
};
inline Stands stands(bool planes, const BulkOption& bulk, int draft_cards, int pool) {
    return {planes, bulk.rows, env_int("FNX_DS41_BULK_ATTN", 1) != 0, env_int("FNX_DS41_ATTN_FAST", 0) == 1, window_option(), bulk_unpack_option(), bulk, bulk.rows ? bulk_share_option(true) : BulkShare{},
            read_line_option(bulk.rows && bulk.beside), draft_cards, pool};
}
// What a server may have of all these: one set, whole, or none: the values that an Engine of serve/sfnx-ds41-8card.json has. These runs on eight cards stand behind it (2026-12-24 and 25):
//   1224-164528-arm8-best, 1224-170244-arm8-best-omni   served to agents with every line of it, but for the read prices, which were 141,65,22.5,1024. A build before its parts came into main, with an older form of prompts in line
//   1224-223537-closing-win1   a lab, today's kernels and the drafter over four cards, on against off: the same tokens, bits and scores. Experts that stay, no prompts in line
//   1224-234634-arm8-line-four3, 1225-000814-arm8-line-six3, 1225-003120-arm8-line-six4, 1225-004643-arm8-line-two3   today's prompts in line, on and off in turn with agents, over the first profile without these kernels
//   1224-224633-gate-both      the read prices 0,80,10,8192 beside experts that have moved, on the older build as well: replies as near to those before as moved experts leave them. Served with all the rest, each answer as when alone: 1225-044741-mixed-served2
// So two things may differ, those prices and no prompts in line, and the pool may be smaller, down to the first profile's. Returns the first value that is another one, null where all are as they ran.
inline const char* not_as_served(unsigned tries, int tile_rows, const Stands& s) {
    unsigned all = 0;
    for (const auto& t : TRIES) all |= t.bit;
    const auto& b = s.bulk;
    static_assert(sizeof(BulkOption) == 72, "a bulk read has a new value: which one has been served goes in here");
    const auto prices = [&](double least, double each, double row, int rows) { return b.cpu_least == least && b.cpu_each == each && b.cpu_row == row && b.cpu_rows == rows; };
    const std::pair<bool, const char*> values[] = {
        {tries == all && s.unpack && s.win.on == WIN_WHOLE, "one of these, or of the window's settings, is off"},
        {tile_rows == 2048, "FNX_DS41_TILE_BY_KEY is not 2048"},
        {b.rows == 4096 && b.least <= 129 && s.share.rows == 2048 && s.share.part == 1, "FNX_DS41_BULK_ROWS, _LEAST, _SHARED or _SHARED_PCT is another one"},
        {b.copy == 1 && b.skip == 1 && b.at_once == 1 && !b.ordered && b.quick == 7, "FNX_DS41_BULK_COPY, _SKIP, _AT_ONCE, _AGAINST or _QUICK is another one"},
        {b.beside == 8 && b.beside_from == 256, "FNX_DS41_BULK_BESIDE or _BESIDE_FROM is another one"},
        {prices(0, 80, 10, 8192) || prices(141, 65, 22.5, 1024), "FNX_DS41_BULK_CPU_US is neither 0,80,10,8192 nor 141,65,22.5,1024"},
        {!s.line.how || (s.line.how == 2 && s.line.rows == 2048 && s.line.stand_ms == 150), "FNX_DS41_READ_LINE is neither 2 nor off, or its _ROWS or _STAND_MS is another one"},
        {s.draft_cards == 4, "the drafter's head and chain are not on four cards (FNX_DS41_DRAFT_CARDS)"},
        {s.pool >= 983040 && s.pool <= 1179648, "FNX_DS41_POOL_POSITIONS is not between 983040 and 1179648"}};
    for (const auto& [as_served, what] : values)
        if (!as_served) return what;
    return nullptr;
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
    needs(s.bulk.window_jobs != 0, s.planes, "FNX_DS41_BULK_WINDOW_JOBS needs FNX_DS41_MX_SPLIT=1");
    needs(s.bulk.window_jobs != 0, !s.bulk.ordered, "FNX_DS41_BULK_WINDOW_JOBS is incompatible with FNX_DS41_BULK_AGAINST");
    needs(s.bulk.window_jobs != 0, s.win.lab, "FNX_DS41_BULK_WINDOW_JOBS needs FNX_DS41_WINDOW_FAST=2 for a lab");
    if (s.win.lab) return;
    if (const char* other = tries || s.unpack || inside ? not_as_served(tries, tile_rows, s) : nullptr)
        throw std::runtime_error(std::string("FNX_DS41_H_INSIDE, _GRID_CARRY, _QUERY_ONCE, _SHORT_JOBS, _BULK_UNPACK and _TILE_BY_KEY have run in a server only as serve/sfnx-ds41-8card.json has them, with the rest "
                                             "of its settings: a server gets them so or not at all, and here ") + other + " (FNX_DS41_WINDOW_FAST=2 takes other sets, for a lab)");
}
inline std::string settings_told(unsigned tries, int tile_rows, const Stands& s) {
    std::string on = s.win.has(WIN_H_INSIDE) ? "FNX_DS41_H_INSIDE" : "";
    for (const auto& t : TRIES)
        if (tries & t.bit) on += (on.empty() ? "" : ", ") + std::string(t.name) + (t.bit == TRY_TILE_BY_KEY ? " in chunks from " + std::to_string(tile_rows) + " rows on" : "");
    if (s.unpack) on += std::string(on.empty() ? "" : ", ") + "FNX_DS41_BULK_UNPACK";
    return "ds41 kernels in another shape: " + (on.empty() ? "none" : on) + "; experts in planes " + std::to_string(int(s.planes)) + ", bulk chunks of up to " + std::to_string(s.bulk_rows) + " rows";
}
}  // namespace fnx::ds41
