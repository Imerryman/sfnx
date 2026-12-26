// The hyper-connection read shared by the cards (FNX_HC_SHARE=1). Every card holds the same residual and the same weights, and
// made the whole read by itself (kernels.hpp hc_read). Of its two matrices the first, down to LR values a row, is shared out
// by those values: a card makes its blocks of 32 (a quantization block: each value is summed and rounded as it was, so the
// same bits) and stores them on every card, LR bytes a row. The second, up again, each card runs whole on all of them. The
// exchange takes the place of the read's second grid barrier.
#pragma once

#include <cstddef>

#include "kernels.hpp"

namespace fnx {

struct HcShare {
    int card = 0;
    unsigned long long* in = nullptr;             // this card's (hc_share_words, zeroed): the values, each word with its tag
    unsigned long long* peer[NCARD] = {};         // every card's
};
size_t hc_share_words();
bool hc_share_fits();   // the current card runs it: a block a SM for all of them (hc_prepare's grid)
// hc_read's arguments, then: tag, call as ring_sum's (another number for each read of a window). Two reads need a sum between
// them, as a window has: a card is through that only once every other is through the read before it
void hc_read_shared(float* R, const float* bo, const float* inj_prev, const float* w_norm, const Q8S& w_down, const Q8S& w_up, const uint16_t* w_inj,
                    bool inj_q8, float eps, float* mixed, float* inject, float* scratch, unsigned* err, int T, const HcShare& s, const unsigned* tag, int call,
                    void* st, void* q8 = nullptr);

}  // namespace fnx
