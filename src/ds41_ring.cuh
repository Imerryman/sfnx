// Stage-local FP32 reduce-scatter / all-gather. Logical peers belong to one
// socket; their count is independent of FNX_NCARD (4+2 in a six-card build).
//
// Every word carries its own tag beside its value, so a word is complete when its tag shows and no word orders another.
// FNX_DS41_RING picks how the words move; every way adds a chunk's parts in one order (its first card's, then the next
// cards' around the ring), so the sums are the same bits:
//   0  a release store and an acquire load a word: a system membar before each store, an L1 invalidate after each load
//   1  the same ring with plain volatile words, as the other models' rings (s27_ring3.cuh)
//   2  volatile words, each part sent straight to its chunk's card and the sums straight back: two hops instead of
//      2 (count - 1), for a third more traffic between the switches of a four-card stage
//   3  the way of 2 with two values a word and no tag, half its bytes (the other models' sum_direct, in fp32)
#pragma once
#include "ds41_combine.cuh"
#include "ds41_model.hpp"
#include "ds41_window_option.hpp"
#include "ds41_words.cuh"
#include "model.hpp"
#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>

namespace fnx::ds41 {
enum RingMode : int { RING_ORDERED = 0, RING_VOLATILE = 1, RING_DIRECT = 2, RING_PAIRS = 3 };
constexpr int RING_PEERS = 4;
inline int ring_mode_option() { return window_option().ring; }
struct StageRing {
    int card = 0, count = 0;
    unsigned long long *in = nullptr, *ag = nullptr;
    unsigned long long *next_in = nullptr, *next_ag = nullptr;
    unsigned* err = nullptr;
    int pitch = MAXT;
    int mode = RING_ORDERED;
    unsigned long long *peer_in[RING_PEERS] = {}, *peer_ag[RING_PEERS] = {};   // RING_DIRECT, RING_PAIRS: every card's, this one's too
    Turns turns;          // RING_PAIRS with apart: [2][TURN_PEERS] words, by the parity of the call
    bool apart = false;   // the witness in a block of its own
    bool quads = false;   // RING_PAIRS: four rounded values a word (FNX_DS41_SUM_QUADS)
};
inline size_t ring_in_words(int count, int pitch = MAXT) { return size_t(2) * (count - 1) * pitch * ((N + count - 1) / count); }
inline size_t ring_ag_words(int pitch = MAXT) { return size_t(2) * pitch * N; }
// Tags come round (Engine::tags_room), and a word that still lies there from the last time one was used would pass for this time's: all cards' rings
// are cleared then, with nothing running. On the ring's card. The zeros are there on return: the streams the sums run on do not wait for the default
// one, and a zero that came late would take a word a peer has just put there.
inline void ring_clear(const StageRing& r) {
    if (cudaMemset(r.in, 0, ring_in_words(r.count, r.pitch) * 8) != cudaSuccess || cudaMemset(r.ag, 0, ring_ag_words(r.pitch) * 8) != cudaSuccess ||
        cudaStreamSynchronize(0) != cudaSuccess)
        throw std::runtime_error("ds41 ring: clear");
    turns_clear(r.turns, 2);
}

namespace ring_detail {
template <bool Ordered>
__device__ inline void put(unsigned long long* p, float x, unsigned tag, unsigned* err) {
    if (!isfinite(x)) atomicOr(err, 2u);
    const unsigned long long bits = (static_cast<unsigned long long>(tag) << 32) | __float_as_uint(x);
    if constexpr (Ordered) asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(bits) : "memory");
    else *static_cast<volatile unsigned long long*>(p) = bits;
}
template <bool Ordered>
__device__ __forceinline__ unsigned long long word(const unsigned long long* p) {
    if constexpr (Ordered) {
        unsigned long long bits;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(bits) : "l"(p) : "memory");
        return bits;
    } else {
        return *static_cast<const volatile unsigned long long*>(p);
    }
}
template <bool Ordered>
__device__ inline float take(const unsigned long long* p, unsigned tag, unsigned* err) {
    unsigned long long bits = word<Ordered>(p);
    if (unsigned(bits >> 32) == tag) return __uint_as_float(unsigned(bits));
    unsigned long long start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    for (;;) {
        __nanosleep(64);
        bits = word<Ordered>(p);
        if (unsigned(bits >> 32) == tag) return __uint_as_float(unsigned(bits));
        unsigned long long now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        // A card that has given up on a word does not wait for the next ones. With 10 s for each, eight a sum and 54 sums a window, it took more than an hour
        // before anybody heard of a card that never came.
        if (now - start > 1000000ull && (*static_cast<volatile unsigned*>(err) & 1u)) return 0.f;
        if (now - start > 10000000000ull) { atomicOr(err, 1u); return 0.f; }
    }
}
template <bool Ordered>
static __global__ void sum(StageRing r, float* x, int T, const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + unsigned(call) + 1u;
    const int chunk = (N + r.count - 1) / r.count, steps = r.count - 1;
    const size_t set = tag & 1u;
    const int pitch = r.pitch;
    auto* in = r.in + set * steps * pitch * chunk;
    auto* ni = r.next_in + set * steps * pitch * chunk;
    auto* ag = r.ag + set * pitch * N;
    auto* na = r.next_ag + set * pitch * N;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x, nt = gridDim.x * blockDim.x;
    auto slot = [&](unsigned long long* p, int s, int t, int j) { return p + (size_t(s) * pitch + t) * chunk + j; };
    for (int s = 0; s < r.count; ++s) {
        const int c = (r.card + r.count - s) % r.count, lo = c * N / r.count, len = (c + 1) * N / r.count - lo;
        for (int e = tid; e < T * len; e += nt) {
            const int t = e / len, j = e % len;
            float v = x[size_t(t) * N + lo + j];
            if (s) v += take<Ordered>(slot(in, s - 1, t, j), tag, r.err);
            if (s < steps) put<Ordered>(slot(ni, s, t, j), v, tag, r.err);
            else {
                put<Ordered>(ag + size_t(t) * N + lo + j, v, tag, r.err);
                put<Ordered>(na + size_t(t) * N + lo + j, v, tag, r.err);
            }
        }
    }
    for (int hop = 1; hop < steps; ++hop) {
        const int c = (r.card + r.count - hop + 1) % r.count, lo = c * N / r.count, len = (c + 1) * N / r.count - lo;
        for (int e = tid; e < T * len; e += nt) {
            const size_t at = size_t(e / len) * N + lo + e % len;
            put<Ordered>(na + at, take<Ordered>(ag + at, tag, r.err), tag, r.err);
        }
    }
    for (int e = tid; e < T * N; e += nt) x[e] = take<Ordered>(ag + e, tag, r.err);
}
// Card c owns chunk c. Card c + 1 + s puts its part in the owner's in-slot s; the owner adds them to its own in slot order
// (the ring's order around from c) and puts the sum in every card's gather buffer.
static __global__ void direct(StageRing r, float* x, int T, const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + unsigned(call) + 1u;
    const int chunk = (N + r.count - 1) / r.count, steps = r.count - 1;
    const size_t set = tag & 1u;
    const int pitch = r.pitch;
    const size_t in0 = set * steps * pitch * chunk, ag0 = set * pitch * N;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x, nt = gridDim.x * blockDim.x;
    auto slot = [&](unsigned long long* p, int s, int t, int j) { return p + in0 + (size_t(s) * pitch + t) * chunk + j; };
    for (int s = 0; s < steps; ++s) {   // the chunk of the card before first: it is the first the owners add
        const int c = (r.card + r.count - 1 - s) % r.count, lo = c * N / r.count, len = (c + 1) * N / r.count - lo;
        for (int e = tid; e < T * len; e += nt) {
            const int t = e / len, j = e % len;
            put<false>(slot(r.peer_in[c], s, t, j), x[size_t(t) * N + lo + j], tag, r.err);
        }
    }
    {
        const int lo = r.card * N / r.count, len = (r.card + 1) * N / r.count - lo;
        for (int e = tid; e < T * len; e += nt) {
            const int t = e / len, j = e % len;
            const size_t at = ag0 + size_t(t) * N + lo + j;
            float v = x[size_t(t) * N + lo + j];
            for (int s = 0; s < steps; ++s) v += take<false>(slot(r.in, s, t, j), tag, r.err);
            for (int k = 1; k <= r.count; ++k) put<false>(r.peer_ag[(r.card + k) % r.count] + at, v, tag, r.err);
        }
    }
    for (int e = tid; e < T * N; e += nt) x[e] = take<false>(r.ag + ag0 + e, tag, r.err);
}
// direct's sum, in its order, with a pair of columns a word (ds41_words.cuh has the rules).
// FROM: this card's values are not in x yet but as moe_combine finds them
template <int COUNT, bool FROM = false>
static __global__ void pairs(StageRing r, float* x, int T, int call, Combine f) {
    constexpr int WORDS = N / 2, LEN = WORDS / COUNT, STEPS = COUNT - 1;
    static_assert(N % (2 * COUNT) == 0, "a chunk is whole words");
    const size_t in0 = size_t(call & 1) * STEPS * r.pitch * LEN, ag0 = size_t(call & 1) * r.pitch * WORDS;
    const int data = gridDim.x - r.apart, tid = blockIdx.x * blockDim.x + threadIdx.x, nt = data * blockDim.x, lo = r.card * LEN;
    float2* v = reinterpret_cast<float2*>(x);
    const auto own = [&](int t, int w) {
        if constexpr (!FROM) return v[size_t(t) * WORDS + w];
        else return combined(f, t, w);
    };
    Patience patience(r.err);
    if ((int) blockIdx.x == data) return witness_apart(r.turns, r.card, COUNT, call & 1, call, patience);
    for (int e = tid; e < STEPS * T * LEN; e += nt) {   // my part of the others' chunks
        const int row = e / LEN, j = e - row * LEN, s = row / T, t = row - s * T, c = (r.card + STEPS - s) % COUNT;
        const float2 mine = own(t, c * LEN + j);
        put_pair<AT_SUM>(r.peer_in[c] + in0 + (size_t(s) * r.pitch + t) * LEN + j, mine.x, mine.y, r.err, !r.apart && !t && !j);   // (the first word of each part is the witness, ds41_words.cuh)
    }
    for (int e = tid; e < T * LEN; e += nt) {   // my chunk, for everybody
        const int t = e / LEN, j = e - t * LEN;
        const size_t at = size_t(t) * WORDS + lo + j;
        float2 sum = own(t, lo + j);
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            const float2 other = take_pair<AT_SUM>(r.in + in0 + (size_t(s) * r.pitch + t) * LEN + j, patience, !r.apart && !t && !j);
            sum.x += other.x, sum.y += other.y;
        }
        v[at] = sum;
#pragma unroll
        for (int k = 1; k < COUNT; ++k) put_pair(r.peer_ag[(r.card + k) % COUNT] + ag0 + at, sum.x, sum.y, r.err);
    }
    for (int e = tid; e < T * WORDS; e += nt) {   // a word is here once its card has had my part of it: x is free to take it
        const int j = e % WORDS;
        if (j < lo || j >= lo + LEN) v[e] = take_pair(r.ag + ag0 + e, patience);
    }
}
// The same exchange with four columns a word, rounded (ds41_words.cuh, quad_bits): half the bytes. A card's own part of its chunk is added as it is, the others' as they came; the sum is rounded once more, and
// every card takes that one, its owner too, so they all go on with the same numbers. The words of a set lie where pairs would have them, so a launch of the one kind may follow one of the other
template <int COUNT, bool FROM = false>
static __global__ void quads(StageRing r, float* x, int T, int call, Combine f) {
    constexpr int WORDS = N / 4, LEN = WORDS / COUNT, STEPS = COUNT - 1;
    static_assert(N % (4 * COUNT) == 0, "a chunk is whole words");
    const size_t in0 = size_t(call & 1) * STEPS * r.pitch * (2 * LEN), ag0 = size_t(call & 1) * r.pitch * (2 * WORDS);
    const int data = gridDim.x - r.apart, tid = blockIdx.x * blockDim.x + threadIdx.x, nt = data * blockDim.x, lo = r.card * LEN;
    float4* v = reinterpret_cast<float4*>(x);
    const auto own = [&](int t, int w) {
        if constexpr (!FROM) return v[size_t(t) * WORDS + w];
        else { const float2 a = combined(f, t, 2 * w), b = combined(f, t, 2 * w + 1); return make_float4(a.x, a.y, b.x, b.y); }
    };
    Patience patience(r.err);
    if ((int) blockIdx.x == data) return witness_apart(r.turns, r.card, COUNT, call & 1, call, patience);
    for (int e = tid; e < STEPS * T * LEN; e += nt) {   // my part of the others' chunks
        const int row = e / LEN, j = e - row * LEN, s = row / T, t = row - s * T, c = (r.card + STEPS - s) % COUNT;
        put_quad<AT_SUM>(r.peer_in[c] + in0 + (size_t(s) * r.pitch + t) * LEN + j, own(t, c * LEN + j), r.err, !r.apart && !t && !j);
    }
    for (int e = tid; e < T * LEN; e += nt) {   // my chunk, for everybody
        const int t = e / LEN, j = e - t * LEN;
        const size_t at = size_t(t) * WORDS + lo + j;
        float4 sum = own(t, lo + j);
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            const float4 other = take_quad<AT_SUM>(r.in + in0 + (size_t(s) * r.pitch + t) * LEN + j, patience, !r.apart && !t && !j);
            sum.x += other.x, sum.y += other.y, sum.z += other.z, sum.w += other.w;
        }
        unsigned long long bits = 0;
#pragma unroll
        for (int k = 1; k < COUNT; ++k) bits = put_quad(r.peer_ag[(r.card + k) % COUNT] + ag0 + at, sum, r.err);
        v[at] = quad_of(bits);
    }
    for (int e = tid; e < T * WORDS; e += nt) {   // a word is here once its card has had my part of it: x is free to take it
        const int j = e % WORDS;
        if (j < lo || j >= lo + LEN) v[e] = take_quad(r.ag + ag0 + e, patience);
    }
}
} // namespace ring_detail

// Call numbers are the layer's 2*l and 2*l+1: a stage's sums alternate between the two sets of buffers. Tags are nonzero and <=
// 0xffffff; clear both sets with all peers idle before restarting the tag.
// from: what moe_combine would have put into x first, for RING_PAIRS
inline void stage_sum(const StageRing& r, float* x, int T, const unsigned* tag, int call, cudaStream_t st, const Combine* from = nullptr) {
    if (from && (r.mode != RING_PAIRS || r.count < 2 || !from->part || !from->gmask || !from->sh || from->ps < N || from->ps % 2 || from->shs < N || from->shs % 2))
        throw std::runtime_error("ds41 stage ring: parts to add up on the way, with pairs of columns alone");
    // ds41 WP9d: one-card stages need no collective (pair3 range check).
    if(r.count==1 && r.card==0 && T>=1 && T<=r.pitch)return;
    if ((r.count != 2 && r.count != 4) || r.card < 0 || r.card >= r.count || T < 1 || T > r.pitch ||
        call < 0 || call >= 255 || !r.in || !r.ag || !r.next_in || !r.next_ag || !r.err || !tag || !x)
        throw std::runtime_error("ds41 stage ring: invalid geometry or buffers");
    if (r.mode == RING_DIRECT || r.mode == RING_PAIRS) {
        for (int c = 0; c < r.count; ++c)
            if (!r.peer_in[c] || !r.peer_ag[c]) throw std::runtime_error("ds41 stage ring: a peer's buffers missing");
        if (r.mode == RING_DIRECT) ring_detail::direct<<<40,256,0,st>>>(r, x, T, tag, call);
        else {
            const int blocks = std::min(40, T * (r.quads ? N / 4 : N / 2) / 256) + r.apart;
            StageRing q = r;
            q.turns.tag = tag;
            const Combine f = from ? *from : Combine{};
            if (r.quads) {
                if (r.count == 2 && from) ring_detail::quads<2, true><<<blocks,256,0,st>>>(q, x, T, call, f);
                else if (r.count == 2) ring_detail::quads<2><<<blocks,256,0,st>>>(q, x, T, call, f);
                else if (from) ring_detail::quads<4, true><<<blocks,256,0,st>>>(q, x, T, call, f);
                else ring_detail::quads<4><<<blocks,256,0,st>>>(q, x, T, call, f);
            } else if (r.count == 2 && from) ring_detail::pairs<2, true><<<blocks,256,0,st>>>(q, x, T, call, f);
            else if (r.count == 2) ring_detail::pairs<2><<<blocks,256,0,st>>>(q, x, T, call, f);
            else if (from) ring_detail::pairs<4, true><<<blocks,256,0,st>>>(q, x, T, call, f);
            else ring_detail::pairs<4><<<blocks,256,0,st>>>(q, x, T, call, f);
        }
    } else if (r.mode == RING_VOLATILE) ring_detail::sum<false><<<40,256,0,st>>>(r, x, T, tag, call);
    else ring_detail::sum<true><<<40,256,0,st>>>(r, x, T, tag, call);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
} // namespace fnx::ds41
