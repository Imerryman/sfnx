// Nano's sums across the cards: s27_ring3.cuh's ring (three fp16 values and a 16-bit tag a word), over rows of a width
// each call names (at most NANO_RW): the mixer's partial with the routed latent's beside it (N + LAT), or N. The
// buffers are sized for NANO_RW; a call's chunks follow its own width, the same on every card.
// A ring is a pipeline stage's cards (pipe.hpp; every card when there are no stages): the kernel is a template on the
// ring's card count NC, r.card the card's place in it. NC = NCARD is the one ring as it always was (the same steps,
// chunks and slots as the kernel before the template).
#pragma once

#include <cuda_fp16.h>

#include "kernels.hpp"
#include "model.hpp"
#include "nano_kernels.hpp"
#include "s27_ring3.cuh"

namespace fnx {

constexpr int NANO_RW = N + LAT;
constexpr int NR_NT = (NANO_RW + 2) / 3;
constexpr int NR_CH = NR_NT / NCARD + 1;
constexpr int NR_BLOCKS = 40;
// a ring of nc cards: a chunk's triples at most, and its buffers' words (rows of a call: a prompt chunk's at most).
// nc = NCARD gives NR_CH and the one ring's sizes
__host__ __device__ constexpr int nr_ch(int nc) { return NR_NT / nc + 1; }
inline size_t nr_in_words(int nc = NCARD) { return (size_t) 2 * (nc - 1) * NANO_PFR * nr_ch(nc); }
inline size_t nr_ag_words() { return (size_t) 2 * NANO_PFR * NR_NT; }

// x: T rows of `width` values at row stride `stride`; every card of the ring ends with the sum in place
template <int NC>
static __global__ void __launch_bounds__(256) k_nano_ring(R3 r, float* x, int width, int stride, int T, const unsigned* tagp, int call) {
    constexpr int STEPS = NC - 1, CH = nr_ch(NC);
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x, g = r.card, set = tag & 1;
    const int nt = (width + 2) / 3;
    auto lo_of = [&](int k) { return k * nt / NC; };
    auto xv = [&](int t, int i) { return i < width ? x[(size_t) t * stride + i] : 0.f; };
    const size_t in_set = (size_t) STEPS * NANO_PFR * CH, ag_set = (size_t) NANO_PFR * NR_NT;
    unsigned long long* in = r.in + set * in_set;
    unsigned long long* nin = r.next_in + set * in_set;
    unsigned long long* ag = r.ag + set * ag_set;
    unsigned long long* nag = r.next_ag + set * ag_set;
    auto slot = [&](unsigned long long* b, int s, int t, int i) { return b + ((size_t) s * NANO_PFR + t) * CH + i; };
    {
        const int lo = lo_of(g), len = lo_of(g + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, j = 3 * (lo + e % len);
            r3_put(slot(nin, 0, t, e % len), xv(t, j), xv(t, j + 1), xv(t, j + 2), tag, r.err);
        }
    }
#pragma unroll
    for (int s = 1; s < STEPS; ++s) {
        const int c = (g + NC - s) % NC, lo = lo_of(c), len = lo_of(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len, j = 3 * (lo + i);
            const float3 a = r3_take(slot(in, s - 1, t, i), tag, r.err);
            r3_put(slot(nin, s, t, i), a.x + xv(t, j), a.y + xv(t, j + 1), a.z + xv(t, j + 2), tag, r.err);
        }
    }
    {
        const int c = (g + 1) % NC, lo = lo_of(c), len = lo_of(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len, j = 3 * (lo + i);
            const float3 a = r3_take(slot(in, STEPS - 1, t, i), tag, r.err);
            const float v0 = a.x + xv(t, j), v1 = a.y + xv(t, j + 1), v2 = a.z + xv(t, j + 2);
            r3_put(ag + (size_t) t * NR_NT + lo + i, v0, v1, v2, tag, r.err);
            r3_put(nag + (size_t) t * NR_NT + lo + i, v0, v1, v2, tag, r.err);
        }
    }
#pragma unroll
    for (int f = 1; f < STEPS; ++f) {
        const int c = (g + NC - f + 1) % NC, lo = lo_of(c), len = lo_of(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            const float3 v = r3_take(ag + (size_t) t * NR_NT + lo + i, tag, r.err);
            r3_put(nag + (size_t) t * NR_NT + lo + i, v.x, v.y, v.z, tag, r.err);
        }
    }
    for (int e = tid; e < T * nt; e += n) {
        const int t = e / nt, j = 3 * (e % nt);
        const float3 v = r3_take(ag + (size_t) t * NR_NT + e % nt, tag, r.err);
        float* row = x + (size_t) t * stride;
        row[j] = v.x;
        if (j + 1 < width) row[j + 1] = v.y;
        if (j + 2 < width) row[j + 2] = v.z;
    }
}

// the ring kernel for a ring of nc cards (2..NCARD), on stream st; a ring of one card has nothing to sum: no launch. (A
// template, so the kernels are made only where it is called)
template <int MAX_NC = NCARD>
inline void nano_ring_launch(int nc, const R3& r, float* x, int width, int stride, int T, const unsigned* tagp, int call, cudaStream_t st) {
    switch (nc) {
#define NANO_RING_CASE(K)                                                                                           \
    case K:                                                                                                         \
        if constexpr (K <= MAX_NC) k_nano_ring<K><<<NR_BLOCKS, 256, 0, st>>>(r, x, width, stride, T, tagp, call); \
        break;
        NANO_RING_CASE(2)
        NANO_RING_CASE(3)
        NANO_RING_CASE(4)
        NANO_RING_CASE(5)
        NANO_RING_CASE(6)
        NANO_RING_CASE(7)
        NANO_RING_CASE(8)
#undef NANO_RING_CASE
        default: break;
    }
}

}  // namespace fnx
