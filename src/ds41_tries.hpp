// Settings of a lab's: kernels in another shape, one by one, each with the bits of the one it stands in for (tools/ds41_tries_test.cu). Off, and a launch takes the kernel that it always took,
// whose code is what it was. Process-wide like ds41_attn::set_fast, read where an Engine is made (ds41_prefill.cu); a graph keeps the kernels that it was recorded with.
//   FNX_DS41_TILE_BY_KEY    a bulk read's attention alone: the lanes that fill its tile of keys dealt out key by key, so neighbours store to eight groups of banks, not to one (ds41_attn_mma.cuh).
//                           A window's tiles got no shorter by it (2026-12-24)
//   FNX_DS41_GRID_CARRY     a power-of-two scale from the largest value's own bits by one addition, where a division and ilogbf stand (ds41_attn_fast.cuh)
//   FNX_DS41_QUERY_ONCE     an index query turned, rounded and packed by one launch for all the blocks that score keys with it, not by each of them again (ds41_attn_fast.cuh)
//   FNX_DS41_NORM_PLANE     a boundary's 80 parts of z^2 side by side for the read, not 104 bytes apart (ds41_kernels.cu, k_hc)
//   FNX_DS41_HALF_TURN      the down products' activations in shared memory with the halves of every other four blocks changed over (ds41_mxs.cuh)
//   FNX_DS41_THREE_LOOKS    a sum of four cards looks for its three words before it waits for the first (ds41_ring.cuh)
#pragma once
#include "env.hpp"
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace fnx::ds41 {
enum Try : unsigned { TRY_TILE_BY_KEY = 1, TRY_GRID_CARRY = 2, TRY_NORM_PLANE = 4, TRY_HALF_TURN = 8, TRY_THREE_LOOKS = 16, TRY_QUERY_ONCE = 32 };
struct TryName { unsigned bit; const char* name; };
constexpr TryName TRIES[] = {{TRY_TILE_BY_KEY, "FNX_DS41_TILE_BY_KEY"}, {TRY_GRID_CARRY, "FNX_DS41_GRID_CARRY"}, {TRY_NORM_PLANE, "FNX_DS41_NORM_PLANE"},
                             {TRY_HALF_TURN, "FNX_DS41_HALF_TURN"}, {TRY_THREE_LOOKS, "FNX_DS41_THREE_LOOKS"}, {TRY_QUERY_ONCE, "FNX_DS41_QUERY_ONCE"}};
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
// The bench build's: with FNX_AB_DIR a setting that is 1 acts only while that folder has its file, looked for at every window and every chunk of a read. Off and on then share a load, a placement and
// the neighbours. "astra": GRID_CARRY and QUERY_ONCE, in the windows' graphs, of which there are two sets; "tile": TILE_BY_KEY, in the reads. Any other setting stays as it was asked for. The drafter's
// graphs are recorded once, with all of them off
constexpr unsigned AB_ASTRA = TRY_GRID_CARRY | TRY_QUERY_ONCE, AB_TILE = TRY_TILE_BY_KEY;
inline unsigned ab_asked = 0;   // tries_option()'s, where an Engine is made
inline const char* ab_dir() {
    static const char* const d = std::getenv("FNX_AB_DIR");
    return d && *d ? d : nullptr;
}
inline int ab_sets() { return ab_dir() && (tries_option() & AB_ASTRA) ? 2 : 1; }   // of window graphs
inline void ab_look() {
    if (!ab_dir()) return;
    static const std::string astra = std::string(ab_dir()) + "/astra", tile = std::string(ab_dir()) + "/tile";
    set_tries((ab_asked & ~(AB_ASTRA | AB_TILE)) | (access(astra.c_str(), F_OK) ? 0 : ab_asked & AB_ASTRA) | (access(tile.c_str(), F_OK) ? 0 : ab_asked & AB_TILE));
}
}  // namespace fnx::ds41
