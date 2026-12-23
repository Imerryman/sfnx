// A window's attention queries shared by the cards (FNX_Q_SHARE). The K/V cache is split by position, so every card needs q
// of every head for its own positions, and each made all of it: 34 MB of Q8_0 a layer, 52 us for one row. The gates beside
// q are read by a head's own card alone (k_att_merge). So a card makes q and gate of its own heads (qhead_lo), as the whole
// product would have made them, and q_swap writes that q into the other cards' rows and waits for theirs.
#pragma once

#include "kernels.hpp"

namespace fnx {

struct QShare {
    int card = 0;
    float* qg[NCARD] = {};         // every card's rows [T][NQH][q | gate, HD each]
    unsigned* flags[NCARD] = {};   // every card's [NCARD from], zeroed: a card's q is there; then the card's own block counter
    unsigned* err = nullptr;       // the ring's: bit 1, a card's q never came
};
// tag, call as ring_sum's. Two of these need a sum between them, as a window's layers have: a card is through that only once
// every other is done with the q before it
void q_swap(const QShare& s, int T, const unsigned* tag, int call, void* st);

}  // namespace fnx
