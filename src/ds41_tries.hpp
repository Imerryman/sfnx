// Settings of a lab's: kernels in another shape, one by one, each with the bits of the one it stands in for (tools/ds41_tries_attn_test.cu). Off, and a launch takes the kernel that it always took,
// whose code is what it was. Process-wide like ds41_attn::set_fast, read where an Engine is made (ds41_prefill.cu); a graph keeps the kernels that it was recorded with.
//   FNX_DS41_TILE_BY_KEY    a bulk read's attention alone: the lanes that fill its tile of keys dealt out key by key, so neighbours store to eight groups of banks, not to one (ds41_attn_mma.cuh).
//                           A window's tiles got no shorter by it (2026-12-24)
//   FNX_DS41_GRID_CARRY     a power-of-two scale from the largest value's own bits by one addition, where a division and ilogbf stand (ds41_attn_fast.cuh)
//   FNX_DS41_QUERY_ONCE     an index query turned, rounded and packed by one launch for all the blocks that score keys with it, not by each of them again (ds41_attn_fast.cuh)
//   FNX_DS41_SHORT_JOBS     a bulk read's expert jobs of up to 8 and up to 16 rows in launches of their own, with a quarter and half of the tensor cores' work (ds41_moe_short.cuh)
//   FNX_DS41_WHOLE_LINES    a bulk read's experts: how much of a matrix row a block fetches at once, and how many blocks an SM has (ds41_bulk_kernels.cu, Reading). Not from the review
#pragma once
#include "env.hpp"
#include <atomic>
#include <stdexcept>
#include <string>

namespace fnx::ds41 {
enum Try : unsigned { TRY_TILE_BY_KEY = 1, TRY_GRID_CARRY = 2, TRY_QUERY_ONCE = 32, TRY_SHORT_JOBS = 64, TRY_WHOLE_LINES = 256 };
struct TryName { unsigned bit; const char* name; };
constexpr TryName TRIES[] = {{TRY_TILE_BY_KEY, "FNX_DS41_TILE_BY_KEY"}, {TRY_GRID_CARRY, "FNX_DS41_GRID_CARRY"}, {TRY_QUERY_ONCE, "FNX_DS41_QUERY_ONCE"},
                             {TRY_SHORT_JOBS, "FNX_DS41_SHORT_JOBS"}, {TRY_WHOLE_LINES, "FNX_DS41_WHOLE_LINES"}};
inline std::atomic<unsigned> tries_on{0};
inline void set_tries(unsigned bits) { tries_on.store(bits, std::memory_order_release); }
inline bool tried(Try t) { return (tries_on.load(std::memory_order_acquire) & t) != 0; }
inline unsigned tries_option() {
    unsigned on = 0;
    for (const auto& t : TRIES) {
        const long long v = env_int(t.name, 0);
        if (v != 0 && v != 1) throw std::runtime_error(std::string(t.name) + ": 0 or 1");
        if (v) on |= t.bit;
    }
    return on;
}
}  // namespace fnx::ds41
