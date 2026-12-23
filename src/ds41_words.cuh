// Words between a stage's cards without a tag: the sums of FNX_DS41_RING=3, and what the cards tell each other for FNX_DS41_SHARE, _SCORE_SHARE and _ENGRAM_SHARE.
//
// A word goes with its bits inverted, or so coded that neither of its halves is ever zero; cleared memory holds none. It is there when both halves are.
//
// 1. Whole or not at all. Each is one naturally aligned 8-byte volatile store to a peer's memory and one such load by that peer. PTX makes a volatile operation a relaxed one at
//    system scope, and two such operations on the same 8 bytes single-copy atomic (PTX ISA 8.4.2, 8.7, 8.10.3; the exception of 8.1.1 is for the host). The rings before this one
//    rely on the same for a value and its tag in one word. This one could do with less: half a word that came alone would not pass for the whole.
//
// 2. A word is never old. It has one writer, and the card it lies on clears it once it is read. An exchange is a launch on every card of the stage in which each takes words
//    from each of the others. Between the launch that clears a word and the launch that writes it again there is a whole exchange:
//      the writer is through that exchange, so it has a word from the home card's launch of it; so the home card had ended every launch before that one, the clear's among
//      them (the end of a launch comes before the start of the stream's next: PTX ISA 8.9.4); and when a launch has ended, its writes to its card's own memory are done.
//    The tagged rings do not need this order; it is what these words rely on beyond them. Every card runs a stage's windows in one order in one stream. By hand-over:
//      the ring's parts and sums   cleared in sum n, written again in sum n + 2; sum n + 1 lies between (two sets, by the parity of the call: 2 l, 2 l + 1, and so across windows)
//      SHARE, a sublayer's parts   the ring's words and sets: the attention's are cleared in the FFN's boundary (set 0), the FFN's in its own sum (set 1), each written again a layer on
//      SHARE, a row and logits     cleared in boundary n, written again in boundary n + 2 (two sets, attention 1, FFN 0); boundary n + 1 lies between
//      SHARE, z^2 and dots         cleared in the launch behind boundary n (share_mix), written again in boundary n + 2; boundary n + 1 lies between
//      SHARE, the streams          cleared in share_streams, written again in the next one; at least one sum lies between
//      SCORE_SHARE                 cleared as a layer picks, written again by a later layer's picks; the first one's sums lie between. Layer 20 picks twice in a row, a set each
//      ENGRAM_SHARE                cleared in a layer's gate, written again for the next window; the layer's own sums lie between. The writing launch is on a side stream, and waits
//                                  there for its window's main stream to come to it
//
// 3. A word that never comes. A thread waits 10 s in one launch, for all its words together, then flags the card (error bit 1) and goes on with zeros; once the card is flagged
//    nobody on it waits. That word may still come, and then pass for a later one: after an error nothing between the cards is right any more. So the flag is not cleared again
//    (CardBuf::err): the window that has it, every window queued behind it and every later one of this Engine fails before anything is taken from it.
//
// Values that are not finite cannot travel: the writer flags them (error bit 2) and sends zeros. That ends the Engine in the same way; no bits are promised there.
#pragma once
#include <cuda_runtime.h>

namespace fnx::ds41 {
// one thread's patience for one launch
struct Patience {
    unsigned* err;
    long long since = 0;   // the card's clock at the first word that was not there yet
    __device__ __forceinline__ explicit Patience(unsigned* e) : err(e) {}
    __device__ __forceinline__ bool out() {
        constexpr long long ALL = 14000000000LL, A_WHILE = 14000LL;   // 10 s; 10 us, before the flag is looked at
        const long long now = clock64();
        if (!since) since = now;
        if (now - since > ALL) atomicOr(err, 1u);
        else if (now - since < A_WHILE || !(*static_cast<const volatile unsigned*>(err) & 1u)) return false;
        return true;
    }
};
__device__ __forceinline__ bool whole_word(unsigned long long bits) { return unsigned(bits) != 0u && unsigned(bits >> 32) != 0u; }
// a word that others read too: seen, not cleared. 0: it never came
__device__ __forceinline__ unsigned long long peek_word(const unsigned long long* p, Patience& patience) {
    const volatile unsigned long long* word = p;
    unsigned long long bits = *word;
    while (!whole_word(bits)) {
        if (patience.out()) return 0ull;
        bits = *word;
    }
    return bits;
}
__device__ __forceinline__ unsigned long long take_word(unsigned long long* p, Patience& patience) {
    const unsigned long long bits = peek_word(p, patience);
    if (bits) *static_cast<volatile unsigned long long*>(p) = 0ull;
    return bits;
}
// two fp32 values a word
__device__ __forceinline__ void put_pair(unsigned long long* p, float a, float b, unsigned* err) {
    if (!isfinite(a) || !isfinite(b)) atomicOr(err, 2u), a = b = 0.f;
    *static_cast<volatile unsigned long long*>(p) = ~(static_cast<unsigned long long>(__float_as_uint(b)) << 32 | __float_as_uint(a));
}
__device__ __forceinline__ float2 pair_of(unsigned long long bits) {   // (0: zeros)
    if (!bits) return make_float2(0.f, 0.f);
    bits = ~bits;
    return make_float2(__uint_as_float(unsigned(bits)), __uint_as_float(unsigned(bits >> 32)));
}
__device__ __forceinline__ float2 take_pair(unsigned long long* p, Patience& patience) { return pair_of(take_word(p, patience)); }
}  // namespace fnx::ds41
