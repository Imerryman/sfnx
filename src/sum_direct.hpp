// A window's sums across the cards without the ring (FNX_RING_DIRECT=1): every card stores its part of a chunk straight on
// the chunk's card, and that one the finished chunk on every card. Two hops one after the other on any count of cards,
// where the ring (kernels.hpp Ring) takes 2 (n - 1). And half its bytes: a word is four fp16 values and no tag, because its
// reader puts the empty word back, which four finite values never are.
#pragma once

#include <cstddef>

#include "kernels.hpp"

namespace fnx {

constexpr int SUM_PF_ROWS = 256;   // the most rows of a prompt chunk's sum this way (FNX_PF_SUM)
struct SumDirect {
    int card = 0;
    int rows = MAXT;   // what its buffers hold: a window's, or SUM_PF_ROWS
    unsigned long long *in = nullptr, *ag = nullptr;                  // this card's (sum_direct_in_words, _ag_words)
    unsigned long long *peer_in[NCARD] = {}, *peer_ag[NCARD] = {};    // every card's
    unsigned* err = nullptr;   // the ring's bits: 1, a card's words never came; 2, a value past fp16's range
};
size_t sum_direct_in_words(int rows = MAXT);
size_t sum_direct_ag_words(int rows = MAXT);
// both filled with the empty word (the card current): before the first sum, and when the rings are cleared. A card that gave
// up on another's words (err's bit 1, which stays) finds them in its buffers when they come after all: no sum is right on
// them before a clear. By the default stream: a stream that does not wait for that one needs the card synchronized after
void sum_direct_clear(const SumDirect& s);

// x, T rows of N (at most s.rows), becomes the sum of every card's x (with m.part set, of their routed experts' weighted
// rows, as ring_sum's). call: the sum's number in its window. Its parity picks the buffer set, so consecutive sums must
// alternate: a card is through one only once every other has started it, done with the one before. A part is rounded to fp16
// once, the sum once; a value depends on nothing but the cards' own, whatever the window's rows
void sum_direct(const SumDirect& s, float* x, int T, int call, void* st, const RingMoe& m = {});

}  // namespace fnx
