// The table by which one graph of T rows serves whatever lanes a window has and however its rows are split between them (FNX_GRAPH_BY_ROWS, Engine::stage_launch):
// the graph knows its address and nothing of a lane, and a window whose lanes or row counts are not the ones it holds brings a new one along. One piece of memory a
// graph and card, so one copy. No card is needed for what stands here: bin/lane_tables_test looks at every address in it.
#pragma once

#include "model.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx {

struct RowTable {
    // by row
    const int* pos[MAXT];       // where its position stands (CardBuf::row_pos, written for every window)
    const int* pt[MAXT];        // its lane's page table
    uint16_t* ring[NL][MAXT];   // its lane's raw indexer keys (attention layers)
    // by segment, a lane's rows: what is past the window's last one is empty, its count 0
    float *S[NL][MAXT], *hist[NL][MAXT];   // the recurrent state and its convolution's history
    const int* ctl[MAXT];       // the lane's position and tag
    float* ple[MAXT];           // the PLE convolution's history
    int row0[MAXT], count[MAXT];
};

// the key under which a row count's graph is recorded and found again: the lanes its launches have room for, and whether experts come from the cache (graph_key's last). No set of lanes has
// one that begins like it
inline std::vector<int> row_graph_key(int lanes, int cached) { return {-1, lanes, cached}; }

// t: for these lanes with so many rows each, in the window's order
template <class Card> void row_table(RowTable& t, const Card& b, const std::vector<int>& lanes, const std::vector<int>& counts) {
    if (lanes.empty() || lanes.size() > (size_t) MAXT || lanes.size() != counts.size()) throw std::runtime_error("row_table: a row count a lane, for 1 to " + std::to_string(MAXT));
    t = RowTable{};
    int r = 0;
    for (size_t s = 0; s < lanes.size(); ++s) {
        const auto& L = b.lanes[(size_t) lanes[s]];
        if (counts[s] < 1 || r + counts[s] > MAXT) throw std::runtime_error("row_table: " + std::to_string(counts[s]) + " rows behind " + std::to_string(r));
        t.ctl[s] = L.ctl, t.ple[s] = L.ple_hist, t.row0[s] = r, t.count[s] = counts[s];
        for (size_t l = 0; l < (size_t) NL; ++l) t.S[l][s] = L.S[l], t.hist[l][s] = L.chist[l];
        for (const int end = r + counts[s]; r < end; ++r) {
            t.pos[r] = b.row_pos + r, t.pt[r] = L.pt;
            for (size_t l = 0; l < (size_t) NL; ++l) t.ring[l][r] = L.ring[l];
        }
    }
}

}  // namespace fnx
