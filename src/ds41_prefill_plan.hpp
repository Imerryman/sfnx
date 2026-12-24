// The staged prompt has its own width. Keep the verifier, GPU expert jobs,
// Engram readers, projection shapes and the public window API at MAXT.
#pragma once
#include "ds41_tier_admit.hpp"
#include "ds41_tries.hpp"
#include "env.hpp"
#include "model.hpp"
#include "pipe.hpp"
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
    if (width != WIDE_PROMPT || !staged_pool || tier_admit_option() ||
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

// windows: as many as can be in flight at once, each with the graphs of its own slot (FNX_STAGE_SLOTS).
inline bool graph_by_rows_option(int windows) {
    const auto on = env_int("FNX_DS41_GRAPH_BY_ROWS", 1);
    if (on != 0 && on != 1) throw std::runtime_error("FNX_DS41_GRAPH_BY_ROWS: 0 or 1");
    if (on && env_int("FNX_GRAPH_SLOTS", windows) < windows)
        throw std::runtime_error("FNX_GRAPH_SLOTS: FNX_DS41_GRAPH_BY_ROWS=1 has a graph of each size for each of the " + std::to_string(windows) + " windows FNX_STAGE_SLOTS allows at once: " +
                                 std::to_string(windows) + " or more");
    return on == 1;
}
// What the window graphs may come to take on a card. One took 9.2 MiB on a card with 27 of the 40 layers, 5 to 6 on one with 13: 2, and 0.28 a layer.
// With FNX_DS41_GRAPH_BY_ROWS there is one for each of the 16 row counts and each window that can be in flight, recorded as the engine starts, and a few
// for the prompt windows of 32 rows. Without, and with one stage, one is recorded whenever a window's lanes and row counts first come up, and `slots` are
// kept for each of the 17 sizes, for one lane and for several: a server with 1,024 MiB to spare died of the 80th. The driver takes 90 MiB beside them.
struct GraphRoom {
    bool by_rows;
    int slots, mib;
};
// The stages are an argument: who asks stages() before the loader has said which are the default ones (prompt_stage_table) settles it for good that there is one.
inline GraphRoom graph_room(const StageTable& stages, int windows) {
    GraphRoom r{stages.on() && graph_by_rows_option(windows), graph_slots(stages.on(), windows), 0};
    if (r.by_rows && r.slots < windows * ab_sets()) throw std::runtime_error("FNX_AB_DIR: two sets of window graphs, so FNX_GRAPH_SLOTS has to be twice FNX_STAGE_SLOTS");
    int layers = 0;
    for (int s = 0; s < stages.n; ++s) layers = std::max(layers, stages.st[s].hi - stages.st[s].lo);
    r.mib = 90 + (r.by_rows ? windows * MAXT * ab_sets() + r.slots : 2 * (MAXT + 1) * r.slots) * (200 + 28 * layers) / 100;
    return r;
}
// A load that would leave them too little is refused before it begins. moving: MiB for the slots of experts on the move (FNX_DS41_ADAPT_SWAPS)
inline void require_graph_room(const GraphRoom& r, int moving, long long headroom) {
    if (headroom >= r.mib + moving) return;
    throw std::runtime_error("FNX_DS41_HEADROOM_MIB: the window graphs (" + (r.by_rows ? std::string("one a row count and window in flight") : std::to_string(r.slots) + " for every size, FNX_GRAPH_SLOTS") +
                             ") and FNX_DS41_ADAPT_SWAPS' slots come to take " + std::to_string(r.mib + moving) + " MiB of a card, and it leaves " + std::to_string(headroom));
}

// What a server wants free on every card once all is there that requests need. Not under 16 MiB, whatever is asked for: the driver's own.
inline long reserve_option() {
    const auto mib = env_int("FNX_DS41_RESERVE_MIB", 128);
    if (mib < 16 || mib > 8192) throw std::runtime_error("FNX_DS41_RESERVE_MIB: 16 to 8192");
    return long(mib);
}

// What the cards have left once all is there that requests need. The server holds it to its reserve, and the lab fills the cards by it and wants nothing taken
// after it: whoever looked before the warm-up would find too much. engine: fnx::Engine, or a test's.
template <class E> auto warm_then_measure(E& engine) {
    engine.warm_graphs();
    return engine.vram_left();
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
