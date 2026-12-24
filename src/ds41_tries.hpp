// Settings of a lab's: kernels in another shape, one by one, each with the bits of the one it stands in for (tools/ds41_tries_attn_test.cu). Off, and a launch takes the kernel that it always took,
// whose code is what it was. Process-wide like ds41_attn::set_fast, read where an Engine is made (ds41_prefill.cu), which refuses
// them where they would do nothing (ds41_sets.hpp); a graph keeps the kernels that it was recorded with. "The bits of the one it stands in for": for finite numbers; what an infinity gives is as undefined as there.
//   FNX_DS41_TILE_BY_KEY    a bulk read's attention alone: the lanes that fill its tile of keys dealt out key by key, so neighbours store to eight groups of banks, not to one (ds41_attn_mma.cuh).
//                           A window's tiles got no shorter by it, and short reads got longer (48 rows 10 ms, 96 rows 6; up to 1,100 nothing gained; chunks of 4,096 rows -1.2%,
//                           2026-12-24). So it is =ROWS, 512 to 8192: in chunks of so many rows and more, and in no shorter one
//   FNX_DS41_GRID_CARRY     a power-of-two scale from the largest value's own bits by one addition, where a division and ilogbf stand (ds41_attn_fast.cuh)
//   FNX_DS41_QUERY_ONCE     an index query turned, rounded and packed by one launch for all the blocks that score keys with it, not by each of them again (ds41_attn_fast.cuh)
//   FNX_DS41_SHORT_JOBS     a bulk read's expert jobs of up to 8 and up to 16 rows in launches of their own, with a quarter and half of the tensor cores' work (ds41_moe_short.cuh)
// Two more, a window's, which have not been served yet, and which a server may have by themselves (WINDOW_TRIES):
//   FNX_DS41_LIVE_SUMS      gate, up and h of the experts, windows of three rows and more: a job of one row or two adds up those rows' sums, not the window's four or eight (ds41_guh.cuh)
//   FNX_DS41_DOWN_REGS      their down product, windows of four rows and more over 17 to 32 FF blocks a card: a job of one row keeps its h in registers, and nothing of it goes by shared memory (ds41_mxs.cuh)
#pragma once
#include "env.hpp"
#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace fnx::ds41 {
enum Try : unsigned { TRY_TILE_BY_KEY = 1, TRY_GRID_CARRY = 2, TRY_QUERY_ONCE = 32, TRY_SHORT_JOBS = 64, TRY_LIVE_SUMS = 128, TRY_DOWN_REGS = 256 };
struct TryName { unsigned bit; const char* name; };
constexpr TryName TRIES[] = {{TRY_TILE_BY_KEY, "FNX_DS41_TILE_BY_KEY"}, {TRY_GRID_CARRY, "FNX_DS41_GRID_CARRY"}, {TRY_QUERY_ONCE, "FNX_DS41_QUERY_ONCE"},
                             {TRY_SHORT_JOBS, "FNX_DS41_SHORT_JOBS"}};
constexpr TryName WINDOW_TRIES[] = {{TRY_LIVE_SUMS, "FNX_DS41_LIVE_SUMS"}, {TRY_DOWN_REGS, "FNX_DS41_DOWN_REGS"}};
inline std::atomic<unsigned> tries_on{0};
constexpr int TILE_ROWS_LEAST = 512;
inline std::atomic<int> tile_from{1};   // rows of a chunk from which on TRY_TILE_BY_KEY counts (1: in all, for the kernels' own test alone)
inline void set_tries(unsigned bits, int tile_rows = 1) { tile_from.store(tile_rows, std::memory_order_relaxed), tries_on.store(bits, std::memory_order_release); }
// They are the process's, not an Engine's, like the attention's own three (ds41_attn::set_fast, set_mma, set_pick): a launch that is in no graph looks here. So two Engines that are alive at once have the
// same ones, or the second is refused, and that before it has set any of them. What this returns, an Engine keeps
struct ProcessWide {
    unsigned tries = 0;
    int tile_rows = 1;
    bool fast = false, mma = false, pick = false;
    bool operator==(const ProcessWide& o) const { return tries == o.tries && tile_rows == o.tile_rows && fast == o.fast && mma == o.mma && pick == o.pick; }
};
inline std::shared_ptr<const ProcessWide> hold_tries(const ProcessWide& w) {
    static std::mutex mu;
    static std::weak_ptr<const ProcessWide> now;
    std::lock_guard<std::mutex> l(mu);
    auto held = now.lock();
    if (held && !(*held == w)) throw std::runtime_error("ds41: an Engine is alive with other settings of the attention or of ds41_tries.hpp, and they are the whole process's");
    if (!held) now = held = std::make_shared<const ProcessWide>(w);
    set_tries(w.tries, w.tile_rows);
    return held;
}
inline bool tried(Try t) { return (tries_on.load(std::memory_order_acquire) & t) != 0; }
inline bool tile_by_key(int rows) { return tried(TRY_TILE_BY_KEY) && rows >= tile_from.load(std::memory_order_relaxed); }
inline int tile_rows_option() {   // from how many rows on; 1 where it is off, too
    const long long v = env_int("FNX_DS41_TILE_BY_KEY", 0);
    if (v != 0 && (v < TILE_ROWS_LEAST || v > 8192)) throw std::runtime_error("FNX_DS41_TILE_BY_KEY: 0, or a chunk's rows from which on, 512 to 8192");
    return std::max(1, int(v));
}
inline unsigned tries_option() {
    tile_rows_option();
    unsigned on = 0;
    for (const auto& t : TRIES) {
        const long long v = env_int(t.name, 0);
        if (v != 0 && v != 1 && t.bit != TRY_TILE_BY_KEY) throw std::runtime_error(std::string(t.name) + ": 0 or 1");
        if (v) on |= t.bit;
    }
    for (const auto& t : WINDOW_TRIES) {
        const long long v = env_int(t.name, 0);
        if (v != 0 && v != 1) throw std::runtime_error(std::string(t.name) + ": 0 or 1");
        if (v) on |= t.bit;
    }
    return on;
}
}  // namespace fnx::ds41
