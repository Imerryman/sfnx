// The staged prompt has its own width. Keep the verifier, GPU expert jobs,
// Engram readers, projection shapes and the public window API at MAXT.
#pragma once
#include "env.hpp"
#include "model.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace fnx::ds41 {
constexpr int WIDE_PROMPT = 2 * MAXT;
static_assert(WIDE_PROMPT == 32, "one warp of descriptors and head results");

inline int prompt_width_option(bool staged_pool) {
    const auto width = env_int("FNX_DS41_PROMPT_ROWS", MAXT);
    if (width == MAXT) return MAXT;
    const char* path = std::getenv("FNX_DS41_PREFILL");
    if (width != WIDE_PROMPT || !staged_pool || env_int("FNX_TIER_ADMIT", 1) != 0 ||
        env_int("FNX_DS41_ADMIT_OVERLAP", 0) != 0 || (path && std::strcmp(path, "simple")))
        throw std::runtime_error("FNX_DS41_PROMPT_ROWS: 16 or 32 (staged frozen CPU pool, ordinary prefill, no admission overlap)");
    return WIDE_PROMPT;
}

// Use just one extra graph shape. Even the 2047-row remainder is read
// in ordinary windows (16, 15). No padding, positions or invented tokens.
inline int prompt_chunk(size_t left, int width) {
    if (width != MAXT && width != WIDE_PROMPT) throw std::runtime_error("ds41: invalid prompt width");
    return left >= size_t(width) ? width : int(std::min<size_t>(left, MAXT));
}

// The positions a lane has pages for before `rows` more of a prompt are read into it: theirs and the next one. A body that ends at a page's edge leaves
// the reply's first token without a page otherwise, and by then the streams beside it may have taken the last.
inline int read_room(int pos, size_t rows, int context) { return int(std::min<size_t>(size_t(pos) + rows + 1, size_t(context))); }

// What the window graphs may come to take on a card. One took 9.2 MiB on a card with 27 of the 40 layers, 5 to 6 on one with 13. With
// FNX_DS41_GRAPH_BY_ROWS there is one for each of the 16 row counts and two slots, recorded as the engine starts, and a few for the prompt
// windows of 32 rows. Without, one is recorded whenever a window's lanes and row counts first come up, and FNX_GRAPH_SLOTS are kept for each of the 17
// sizes, for one lane and for several: a server with 1,024 MiB to spare died of the 80th. The driver takes 90 MiB beside them.
// windows: as many as can be in flight at once, each with the graphs of its own slot (FNX_STAGE_SLOTS).
inline bool graph_by_rows_option(int windows) {
    const auto on = env_int("FNX_DS41_GRAPH_BY_ROWS", 1);
    if (on != 0 && on != 1) throw std::runtime_error("FNX_DS41_GRAPH_BY_ROWS: 0 or 1");
    if (on && env_int("FNX_GRAPH_SLOTS", windows) < windows)
        throw std::runtime_error("FNX_GRAPH_SLOTS: FNX_DS41_GRAPH_BY_ROWS=1 has a graph of each size for each of the " + std::to_string(windows) + " windows FNX_STAGE_SLOTS allows at once: " +
                                 std::to_string(windows) + " or more");
    return on == 1;
}
inline int graph_room_mib(bool by_rows, int graph_slots) {
    return 90 + (by_rows ? 2 * MAXT + 4 : 2 * (MAXT + 1) * graph_slots) * 95 / 10;
}

// No zero-row graph exists. Its bucket in each solo graph set is reserved
// for the 32-row prompt. The graph key still includes the lane and link slot.
inline int prompt_bucket(int rows, bool wide, int capacity) {
    if (wide && rows == WIDE_PROMPT && capacity == WIDE_PROMPT) return 0;
    if (!wide && rows >= 1 && rows <= MAXT) return rows;
    throw std::runtime_error("ds41: invalid staged prompt shape");
}

template<class F>
inline void prompt_tiles(int rows, F f) {
    if (rows < 1 || (rows > MAXT && rows != WIDE_PROMPT))
        throw std::runtime_error("ds41: invalid projection or embedding width");
    f(0, std::min(rows, MAXT));
    if (rows > MAXT) f(MAXT, MAXT);
}
} // namespace fnx::ds41
