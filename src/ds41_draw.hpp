// Drawing DSpark's drafts: a token from the softmax of a row of logits at a request's temperature, the same function on the cards (ds41_draw.cu) and on the host, where its law is
// tested (tools/drawn_drafts_test.cpp).
//
// The draw is an exponential race: every token v gets a time e(v) / w(v), e(v) from the unit exponential distribution and w(v) = exp(heat * logit(v)), and the first one wins, with
// probability w(v) / sum w exactly. In logarithms, the largest heat * logit(v) - ln e(v). Each token's number comes from the lane's key, the place in the block and the token itself,
// with no state, so any split of the vocabulary over blocks, threads or cards draws the same token.
#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define DS41_DRAW_FN __host__ __device__ __forceinline__
#else
#define DS41_DRAW_FN inline
#endif

namespace fnx::ds41 {

// How a lane's drafts are chosen. heat: 1 / temperature; 0: the best token, as for a greedy request. key: new for every pass
struct Draw {
    float heat = 0;
    uint32_t key[2] = {0, 0};
};

// Philox 4x32 with ten rounds, written from its paper (Salmon, Moraes, Dror, Shaw: Parallel Random Numbers: As Easy as 1, 2, 3; SC 2011): four 32-bit numbers for a 128-bit counter
// and a 64-bit key
struct Four { uint32_t x[4]; };
DS41_DRAW_FN Four philox(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1) {
    for (int round = 0; round < 10; ++round) {
        const uint64_t a = (uint64_t) 0xD2511F53u * c0, b = (uint64_t) 0xCD9E8D57u * c2;
        const uint32_t n0 = (uint32_t) (b >> 32) ^ c1 ^ k0, n2 = (uint32_t) (a >> 32) ^ c3 ^ k1;
        c1 = (uint32_t) b, c3 = (uint32_t) a, c0 = n0, c2 = n2;
        k0 += 0x9E3779B9u, k1 += 0xBB67AE85u;
    }
    return {{c0, c1, c2, c3}};
}
// the numbers of the tokens 4 q .. 4 q + 3 at a place of the block
DS41_DRAW_FN Four draw_numbers(const uint32_t key[2], int place, uint32_t q) { return philox(q, (uint32_t) place, 0x44537061u, 0x726B2121u, key[0], key[1]); }

// a token's place in the race, the larger the better: heat * logit - ln(e). e = -ln(1 - u) with u in the middle of one of 2^32 steps, by log1p, so that the small e, which win, are
// exact to a float's last digits; the smallest is 2^-33, and one below that would come up once in 65,000 draws from the whole vocabulary
DS41_DRAW_FN float race(float logit, float heat, uint32_t number) {
    const float u = ((float) number + 0.5f) * 2.3283064365386963e-10f;   // (2^-32; a float rounds the largest up to 1: e is infinite then and the token loses)
    return heat * logit - logf(-log1pf(-u));
}

// A row's normalizer from its pieces: the largest exponent and the sum of the others relative to it, pieces put together in any order
struct Mass {
    float top = -HUGE_VALF;   // the piece's largest heat * logit
    float sum = 0;            // the piece's sum of exp(heat * logit - top)
};
// ln(sum over the row of exp(heat * logit))
inline double log_mass(const Mass* pieces, int n) {
    double top = -HUGE_VAL, sum = 0;
    for (int i = 0; i < n; ++i) top = std::fmax(top, (double) pieces[i].top);
    for (int i = 0; i < n; ++i)
        if (pieces[i].sum > 0) sum += (double) pieces[i].sum * std::exp((double) pieces[i].top - top);
    return top + std::log(sum);
}
// the drafter's probability of a token whose biased logit is known
inline double chance(float logit, float heat, double log_mass) { return std::exp((double) (heat * logit) - log_mass); }

}  // namespace fnx::ds41
