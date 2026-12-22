// Whether a prompt goes on from a copy of a lane that is still decoding (sfnx.cpp), apart from the server so that a CPU test can ask it.
//
// Measured on 4x RTX 3090s: the copy runs at ~100K tokens/s (153 ms for a 10K-token shared prefix, 1.34 s at 128K)
// against ~2K tokens/s for a cold re-prefill (64.8 s at 128K). MIN keeps the copy off shared prefixes too short for
// it to pay (~15 ms at 1K, which the read path's own checkpoint reuse serves); TAIL stops copying a donor whose
// history runs so far past the usable checkpoint that most of what would be copied is state the newcomer drops.
#pragma once
#include <cstddef>

namespace sfnx {
constexpr size_t LIVE_CLONE_MIN = 1024, LIVE_CLONE_TAIL = 4096;
// history: the donor's tokens, all of them copied. checkpoint: where the copy lands, its last one inside what the two share. own: what the prompt's
// own lane, or a better donor, would save it already.
constexpr bool clone_pays(size_t history, size_t checkpoint, size_t own) {
    return checkpoint >= LIVE_CLONE_MIN && history - checkpoint <= LIVE_CLONE_TAIL && checkpoint > own;
}
}  // namespace sfnx
