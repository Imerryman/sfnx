// Which lane a prompt is read into, and whether it goes on from a copy of one that is still decoding (sfnx.cpp), apart from the server so that a CPU test
// can ask.
//
// Measured on 4x RTX 3090s: the copy runs at ~100K tokens/s (153 ms for a 10K-token shared prefix, 1.34 s at 128K)
// against ~2K tokens/s for a cold re-prefill (64.8 s at 128K). MIN keeps the copy off shared prefixes too short for
// it to pay (~15 ms at 1K, which the read path's own checkpoint reuse serves); TAIL stops copying a donor whose
// history runs so far past the usable checkpoint that most of what would be copied is state the newcomer drops.
#pragma once
#include <cstddef>
#include <vector>

namespace sfnx {
// Of the free slots' lanes the one that begins with most of the prompt, its own slot's where no other has more. Never one in which a part read waits: its
// request gave way and comes back for it. Two agents with one system prompt took that lane from each other instead, back to where the two parted each time:
// 602 and 554 tokens were read for 170 s.
struct LaneOffer {
    bool free = false, waits = false;
    size_t shared = 0;   // so many tokens of the prompt it begins with
};
inline int lane_to_read_in(const std::vector<LaneOffer>& slots, int own) {
    int best = -1;
    for (int i = 0; i < (int) slots.size(); ++i) {
        const LaneOffer& s = slots[(size_t) i];
        if (!s.free || (s.waits && i != own)) continue;
        if (best < 0 || s.shared > slots[(size_t) best].shared || (s.shared == slots[(size_t) best].shared && i == own)) best = i;
    }
    return best;
}
// A lane that its slot's last request comes back for: it gave way (BYIELD), or ended to go on there with more of its own (BSTOP <slot> keep). Until its next prompt
// is there, or until one more BSTOP says that it has gone: cancelled, failed or at its end. stops: how many the slot has had.
class Owed {
    long at_ = -1;
public:
    void owe(long stops) { at_ = stops; }
    void settle() { at_ = -1; }
    bool due(long stops) const { return at_ >= 0 && at_ == stops; }
};
constexpr size_t LIVE_CLONE_MIN = 1024, LIVE_CLONE_TAIL = 4096;
// history: the donor's tokens, all of them copied. checkpoint: where the copy lands, its last one inside what the two share. own: what the prompt's
// own lane, or a better donor, would save it already.
constexpr bool clone_pays(size_t history, size_t checkpoint, size_t own) {
    return checkpoint >= LIVE_CLONE_MIN && history - checkpoint <= LIVE_CLONE_TAIL && checkpoint > own;
}
}  // namespace sfnx
