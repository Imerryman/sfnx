// Words between a stage's cards without a tag: the sums of FNX_DS41_RING=3, and what the cards tell each other for FNX_DS41_SHARE, _SCORE_SHARE and _ENGRAM_SHARE.
//
// A word goes with its bits inverted, or so coded that neither of its halves is ever zero; cleared memory holds none. It is there when both halves are.
//
// 1. Whole or not at all. Each is one naturally aligned 8-byte volatile store to a peer's memory and one such load by that peer. PTX makes a volatile operation a relaxed one at
//    system scope, and two such operations on the same 8 bytes single-copy atomic (PTX ISA 8.4.2, 8.7, 8.10.3; the exception of 8.1.1 is for the host). The rings before this one
//    rely on the same for a value and its tag in one word.
//
// 2. A word is never old. It has one writer, and its home card clears it once it is read. Before the writer may write it again, the clear has to be done:
//      WHO RELEASES   its home card, in a launch after the one that cleared it: st.release.sys on one word to the writer
//      WHO ACQUIRES   its writer, in a launch before the one that writes it again: ld.acquire.sys, by the thread that waits for that one word
//      WHICH SLOTS    all that the home card cleared in any launch before the release. The clear, the end of its launch, the start of the stream's next, the release; the acquire, the end of
//                     its launch, the start of the next, the new word: each step is in PTX's base causality order (program order; 8.8's release and acquire patterns; 8.9.4's streams), and
//                     that is transitive (8.9.5). So the clear comes before the new word in the word's own order too (8.10.1): it cannot take the new one away
//    The rule for every set of words, then: between the launch that clears it and the next that writes it there has to be a whole launch in which each card releases to every other and
//    acquires from it, a WITNESS. These are: a sum (the first word of each part), a boundary of SHARE (each card's first z^2), share_streams (each card's first word). What lies between:
//      a sum's parts and sums      cleared in sum n, written again in sum n + 2 (two sets, by the parity of the call, across windows too): sum n + 1; with SHARE a boundary
//      SHARE, attention's words    its row in its boundary, its z^2 and dots in the launch behind (share_mix), all written again in the next layer's: this layer's FFN boundary
//      SHARE, the FFN's words      its row, logits and parts in its boundary, z^2 and dots with this layer's sum or behind it, all written again in the next layer's: that layer's attention
//                                  boundary; where that is not shared, this layer's share_streams, which comes last
//      SHARE, the streams          cleared in share_streams, written again in the next one: a boundary
//    SCORE_SHARE and ENGRAM_SHARE may have an older ring's sums about them, which release nothing. They take turns: a launch that sends begins by releasing one word to every other card
//    (put_turns), and a block sends once it has acquired theirs (take_turns). Nobody clears a turn that has been seen. It is the window's tag and the use, so no old one passes for it (where the
//    tags begin again, turns_clear sees to that), and a card's next one goes out when that card has the words which the others sent behind its last.
//
// 3. A word that never comes. A thread waits about 10 s at full clock in one launch, for all its words together, then flags the card (error bit 1) and goes on with zeros; once the card is flagged, for
//    whatever reason, nobody on it waits. That word may still come, and then pass for a later one: after an error nothing between the cards is right any more. So the flag is not
//    cleared again (CardBuf::err): the window that has it, every window queued behind it and every later one of this Engine fails before anything is taken from it.
//
// Values that are not finite cannot travel: the writer flags them (error bit 2) and sends zeros. That ends the Engine in the same way; no bits are promised there.
#pragma once
#include "ds41_turns.hpp"
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <stdexcept>

namespace fnx::ds41 {
// one thread's patience for one launch
struct Patience {
    static constexpr long long ALL = 14000000000LL;   // of the SM's cycles: about 10 s at full clock, longer on a card that is slowed down
    unsigned* err;
    long long since = 0;   // the card's clock at the first word that was not there yet
    unsigned flag = 0;     // the card's error word a look ago: it is on its way while the word that is waited for is looked at again
    bool lost = false;     // a word did not come, or was not waited for
    __device__ __forceinline__ explicit Patience(unsigned* e) : err(e) {}
    __device__ __forceinline__ bool out() {
        const long long now = clock64();
        if (!since) since = now;
        if (now - since > ALL) atomicOr(err, 1u), flag = 1u;
        if (flag) return lost = true;
        flag = *static_cast<const volatile unsigned*>(err);
        return false;
    }
};
// Which hand-over a release or an acquire is for. It stands behind the instruction in the .ptx, where tools/ds41_words_ptx.py asks for each at its place
enum Site : int { PLAIN = 0, AT_SUM = 1, AT_BOUNDARY = 2, AT_STREAMS = 3, AT_TURN = 4, AT_REQUEST = 5 };
__device__ __forceinline__ bool whole_word(unsigned long long bits) { return unsigned(bits) != 0u && unsigned(bits >> 32) != 0u; }
// AT: a site, whose word is released and acquired where `witness` says that it is the one
template <Site AT = PLAIN>
__device__ __forceinline__ void put_word(unsigned long long* p, unsigned long long bits, bool witness = false) {
    if constexpr (AT != PLAIN)
        if (witness) {
            asm volatile("st.release.sys.global.u64 [%0], %1; // site %2" :: "l"(p), "l"(bits), "n"((int) AT) : "memory");
            return;
        }
    *static_cast<volatile unsigned long long*>(p) = bits;
}
// AGAIN: not the first look but one after it, and the word that is seen then needs its acquire no less: marked apart, so that neither stands for the other
template <Site AT = PLAIN, bool AGAIN = false>
__device__ __forceinline__ unsigned long long look(const unsigned long long* p, bool witness = false) {
    if constexpr (AT != PLAIN)
        if (witness) {
            unsigned long long bits;
            if constexpr (AGAIN) asm volatile("ld.acquire.sys.global.u64 %0, [%1]; // site %2 again" : "=l"(bits) : "l"(p), "n"((int) AT) : "memory");
            else asm volatile("ld.acquire.sys.global.u64 %0, [%1]; // site %2" : "=l"(bits) : "l"(p), "n"((int) AT) : "memory");
            return bits;
        }
    return *static_cast<const volatile unsigned long long*>(p);
}
// a word that others read too: seen, not cleared. 0: it never came. witness: the writer released it (put_word), and what follows here is behind that
template <Site AT = PLAIN>
__device__ __forceinline__ unsigned long long peek_word(const unsigned long long* p, Patience& patience, bool witness = false) {
    unsigned long long bits = look<AT>(p, witness);
    while (!whole_word(bits)) {
        if (patience.out()) return 0ull;
        bits = look<AT, true>(p, witness);
    }
    return bits;
}
template <Site AT = PLAIN>
__device__ __forceinline__ unsigned long long take_word(unsigned long long* p, Patience& patience, bool witness = false) {
    const unsigned long long bits = peek_word<AT>(p, patience, witness);
    if (bits) *static_cast<volatile unsigned long long*>(p) = 0ull;
    return bits;
}
// Turns: words that stand for "I have done all that came before", one for each pair of cards. use: other in every launch that has them, so none is mistaken for the one before
__device__ __forceinline__ unsigned long long turn_of(const Turns& t, int use) { return static_cast<unsigned long long>(*t.tag) << 32 | unsigned(use + 1); }
// by one block of the launch, before anything else: thread c for card c
__device__ __forceinline__ void put_turns(const Turns& t, int card, int count, int use) {
    const int c = threadIdx.x;
    if (c < count && c != card) put_word<AT_TURN>(t.peer[c] + card, turn_of(t, use), true);
}
// The tags begin again after 16.7 million windows (Engine::tags_room). A turn from before says the same then as the one that is waited for, and a card would send on top of words that nobody has taken yet:
// all cards' are cleared there, with nothing running. On the card whose they are; nothing where there are none. sets: of TURN_PEERS words (witness_apart has one for each kind of launch)
inline void turns_clear(const Turns& t, int sets = 1) {
    if (t.in && (cudaMemset(t.in, 0, sizeof(*t.in) * TURN_PEERS * size_t(sets)) != cudaSuccess || cudaStreamSynchronize(0) != cudaSuccess)) throw std::runtime_error("ds41 turns: clear");
}
// by every block that sends, before its first word: threads 0 .. count - 1 wait for the others' turns, and the barrier has the whole block behind them
__device__ __forceinline__ void take_turns(const Turns& t, int card, int count, int use, Patience& patience) {
    const int c = threadIdx.x;
    if (c < count && c != card && look<AT_TURN>(t.in + c, true) != turn_of(t, use))
        do {
            if (patience.out()) break;
        } while (look<AT_TURN, true>(t.in + c, true) != turn_of(t, use));
    __syncthreads();
}
// A launch's witness (2. above) in a block of its own (FNX_DS41_WITNESS_APART): released and acquired beside the data's words, not before the first of them. which: the kind of launch, each
// with words of its own, so that none is written over while it is still looked for (between two of a kind lies another whose data the other card sends only when it is through with the first)
__device__ __forceinline__ void witness_apart(Turns t, int card, int count, int which, int use, Patience& patience) {
    t.in += which * TURN_PEERS;
    for (int c = 0; c < count; ++c) t.peer[c] += which * TURN_PEERS;
    put_turns(t, card, count, use), take_turns(t, card, count, use, patience);
}
// two fp32 values a word
template <Site AT = PLAIN>
__device__ __forceinline__ void put_pair(unsigned long long* p, float a, float b, unsigned* err, bool witness = false) {
    if (!isfinite(a) || !isfinite(b)) atomicOr(err, 2u), a = b = 0.f;
    put_word<AT>(p, ~(static_cast<unsigned long long>(__float_as_uint(b)) << 32 | __float_as_uint(a)), witness);
}
__device__ __forceinline__ float2 pair_of(unsigned long long bits) {   // (0: zeros)
    if (!bits) return make_float2(0.f, 0.f);
    bits = ~bits;
    return make_float2(__uint_as_float(unsigned(bits)), __uint_as_float(unsigned(bits >> 32)));
}
template <Site AT = PLAIN>
__device__ __forceinline__ float2 take_pair(unsigned long long* p, Patience& patience, bool witness = false) { return pair_of(take_word<AT>(p, patience, witness)); }
// Four fp32 values a word, rounded (FNX_DS41_SUM_QUADS): each a whole number of 14 bits with its sign, counted in steps of 2^-13 of the power of two above the largest of the four. So the error is half a step at
// most (a whole one where rounding up would leave the range), 2^-13 of that largest value or less. The power is 2^-32 to 2^31, in six bits; the top bit of either half is always set, so no word has a half of
// zeros. The same numbers on the host (ds41_ring_test).
__host__ __device__ __forceinline__ float quad_power(int e) {   // 2^e, -126 <= e <= 127
#ifdef __CUDA_ARCH__
    return __uint_as_float(unsigned(e + 127) << 23);
#else
    const unsigned bits = unsigned(e + 127) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}
constexpr float QUAD_LIMIT = 2147483648.f;
__host__ __device__ __forceinline__ bool quad_holds(float4 v) { return fabsf(v.x) < QUAD_LIMIT && fabsf(v.y) < QUAD_LIMIT && fabsf(v.z) < QUAD_LIMIT && fabsf(v.w) < QUAD_LIMIT; }   // (no for what is not finite)
__host__ __device__ __forceinline__ unsigned long long quad_bits(float4 v) {   // of values that it holds
    const float most = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#ifdef __CUDA_ARCH__
    int e = int(__float_as_uint(most) >> 23) - 126;
#else
    unsigned bits;
    std::memcpy(&bits, &most, 4);
    int e = int(bits >> 23) - 126;
#endif
    if (e < -32) e = -32;   // most < 2^e
    const float up = quad_power(13 - e);
    const auto whole = [&](float f) { const int q = int(rintf(f * up)); return unsigned(q > 8191 ? 8191 : q < -8191 ? -8191 : q) & 0x3fffu; };   // (so a word that is read and written again stays as it is)
    const unsigned p = unsigned(e + 32), lo = whole(v.x) | whole(v.y) << 14 | (p & 7u) << 28 | 1u << 31, hi = whole(v.z) | whole(v.w) << 14 | (p >> 3) << 28 | 1u << 31;
    return static_cast<unsigned long long>(hi) << 32 | lo;
}
__host__ __device__ __forceinline__ float4 quad_of(unsigned long long bits) {   // (0: zeros)
    const unsigned lo = unsigned(bits), hi = unsigned(bits >> 32);
    const float step = quad_power(int((lo >> 28 & 7u) + (hi >> 28 & 7u) * 8u) - 45);
    const auto value = [&](unsigned half, int left) { return float(int(half << left) >> 18) * step; };
    float4 v;
    v.x = value(lo, 18), v.y = value(lo, 4), v.z = value(hi, 18), v.w = value(hi, 4);
    return v;
}
// what a word can carry of v, as every card will read it
template <Site AT = PLAIN>
__device__ __forceinline__ unsigned long long put_quad(unsigned long long* p, float4 v, unsigned* err, bool witness = false) {
    if (!quad_holds(v)) atomicOr(err, 2u), v.x = v.y = v.z = v.w = 0.f;
    const unsigned long long bits = quad_bits(v);
    put_word<AT>(p, bits, witness);
    return bits;
}
template <Site AT = PLAIN>
__device__ __forceinline__ float4 take_quad(unsigned long long* p, Patience& patience, bool witness = false) { return quad_of(take_word<AT>(p, patience, witness)); }
}  // namespace fnx::ds41
