// How long a card's kernel waits for a word of another card's: every exchange between the cards inside a window meets this
// way. A word that does not come within ~2.9 s (the other card stopped, or its kernel was never launched) is given up on, and
// err's bit 1 says so. Nothing this card computes after that can be right, so each later wait ends once it has lasted ~1 ms: a
// thread waits for one word after another, and at the full time for each a window of Flash-Next's on four cards, one of them
// missing, takes some 40 minutes to fail. A wait shorter than that ms reads nothing but its word, as before.
#pragma once

namespace fnx {

constexpr long long WORD_CLOCKS = 4000000000LL, LOST_CLOCKS = 1400000LL;   // at a V100's 1.38 GHz

// asked over and over by a wait begun at t0 = clock64(): whether to end it
__device__ __forceinline__ bool word_lost(long long t0, unsigned* err) {
    const long long waited = clock64() - t0;
    if (waited <= LOST_CLOCKS) return false;
    if (waited <= WORD_CLOCKS && !(*(const volatile unsigned*) err & 1u)) return false;
    atomicOr(err, 1u);
    return true;
}

}  // namespace fnx
