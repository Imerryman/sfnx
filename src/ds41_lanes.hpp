#pragma once

#include <bitset>
#include <cstddef>

namespace fnx::ds41 {
constexpr int DS_MAX_LANES = 10;  // conversations with their own state
constexpr int DS_LANES = 6;       // requests in one DSpark pass
static_assert((DS_MAX_LANES + 1) / 2 <= DS_LANES, "each server group must fit a draft pass");

constexpr int draft_graph_lanes(int lanes) { return lanes < DS_LANES ? lanes : DS_LANES; }

using DraftLaneSet = std::bitset<DS_MAX_LANES>;
inline bool take_draft_lane(DraftLaneSet& seen, int lane, int lanes) {
    if (lane < 0 || lane >= lanes || seen.test(size_t(lane))) return false;
    seen.set(size_t(lane));
    return true;
}
}
