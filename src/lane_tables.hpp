// The tables by which a batched window's graph finds its lanes on a card (step and verify_rows in pipeline stages, Engine::stage_launch). The room they need is made
// here, where they are written: a caller has nothing to see to but the lanes. No card is needed for what this does itself, so bin/lane_tables_test looks at every address
// in them. Room: make(p, n), n values of p's kind on the card where p is null; put(p, values, what), copied there. LANE_ROW_COLS and lane_row_extra: engine_parts.hpp
#pragma once

#include "model.hpp"

#include <cstddef>
#include <vector>

namespace fnx {

// graph gi's, for T rows over these lanes. step: a row a lane, at its lane's position; else sg's rows (row_segs), each at a position of its own (row_pos, written for every window)
template <class Card, class Segs, class Room>
void lane_tables(Card& b, bool step, size_t gi, const std::vector<int>& lanes, const Segs& sg, int T, int cols, Room&& room) {
    if (!step) room.make(b.row_pos, MAXT);
    std::vector<const int*> rows((size_t) cols * MAXT, nullptr);
    for (int r = 0; r < T; ++r) {
        const auto& L = b.lanes[(size_t) lanes[(size_t) (step ? r : sg.row_lane[(size_t) r])]];
        rows[(size_t) r] = step ? L.ctl : b.row_pos + r;
        rows[(size_t) (MAXT + r)] = L.pt;
        lane_row_extra(rows.data(), r, L);
    }
    room.make(b.lane_rows[gi], rows.size());
    room.put(b.lane_rows[gi], rows, "lane rows");
    std::vector<float*> gdn((size_t) 2 * NL * MAXT, nullptr);
    std::vector<const int*> sctl((size_t) MAXT, nullptr);
    std::vector<int> srow0((size_t) MAXT, 0);
    for (int s = 0; s < (int) lanes.size(); ++s) {
        const int i = step ? s : sg.order[(size_t) s];
        const auto& L = b.lanes[(size_t) lanes[(size_t) i]];
        for (int l = 0; l < NL; ++l) {
            gdn[(size_t) l * MAXT + s] = L.S[(size_t) l];
            gdn[(size_t) (NL + l) * MAXT + s] = L.chist[(size_t) l];
        }
        sctl[(size_t) s] = L.ctl;
        srow0[(size_t) s] = step ? s : sg.r0[(size_t) i];
    }
    room.make(b.lane_gdn[gi], gdn.size());
    room.put(b.lane_gdn[gi], gdn, "lane recurrent rows");
    if (step) return;
    room.make(b.seg_ctl[gi], sctl.size());
    room.make(b.seg_row0[gi], srow0.size());
    room.put(b.seg_ctl[gi], sctl, "segment ctl");
    room.put(b.seg_row0[gi], srow0, "segment rows");
}

}  // namespace fnx
