#include "sum_direct.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace fnx {

namespace {

constexpr int VW = 3;                      // values a word: floats of 21 bits, a sign, 6 bits of exponent, 14 of mantissa
constexpr int NW = (N + VW - 1) / VW;      // words a row, the last padded
constexpr int CW = NW / NCARD + 1;         // room for a chunk's
constexpr unsigned long long EMPTY = ~0ull;

__device__ __forceinline__ int wlo(int c) { return c * NW / NCARD; }   // card c's chunk: words [wlo(c), wlo(c + 1))
__device__ __forceinline__ float gate(float x) { return 1.0f / (1.0f + __expf(-x)); }

// this card's part of element (t, i), as kernels.cu's ring_x
__device__ __forceinline__ float part_of(const float* x, const RingMoe& m, int T, int t, int i) {
    if (i >= N) return 0.f;
    if (!m.part) return x[(size_t) t * N + i];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) s = fmaf(m.topw[t * TOPK + k], m.part[((size_t) t * TOPK + k) * N + i], s);
    return fmaf(gate(m.logits[(size_t) t * (NEXP + 1) + NEXP]), m.part[((size_t) T * TOPK + t) * N + i], s);
}
// an fp32 value to 21 bits, rounded to nearest: its exponent's bias 31 in place of 127, below 2^-30 zero. 16 times as fine as
// fp16 and nowhere coarser: with four fp16 values a word 4 + 2 cards were past the exactness bar (docs/verification.md)
constexpr int REBIAS = (127 - 31) << 14;
__device__ __forceinline__ unsigned to21(float v) {
    const unsigned u = __float_as_uint(v) + (1u << 8);
    const int mag = (int) ((u & 0x7fffffffu) >> 9) - REBIAS;
    return mag < 1 << 14 ? 0u : (unsigned) mag | (u >> 31) << 20;
}
__device__ __forceinline__ float from21(unsigned b) {
    const unsigned mag = b & 0xfffffu;
    return mag ? __uint_as_float((mag + (unsigned) REBIAS) << 9 | (b >> 20 & 1u) << 31) : 0.f;
}
__device__ __forceinline__ unsigned long long pack(const float* v, unsigned* err) {
    unsigned long long w = 0;
    bool ok = true;
#pragma unroll
    for (int j = 0; j < VW; ++j) {
        ok = ok && fabsf(v[j]) <= RING_MAX;   // the ring's bound; false for a NaN too
        w |= (unsigned long long) to21(v[j]) << (21 * j);
    }
    if (ok) return w;   // its top bit clear: never the empty word
    atomicOr(err, 2u);
    return 0;
}
__device__ __forceinline__ float value(unsigned long long w, int j) { return from21((unsigned) (w >> (21 * j)) & 0x1fffffu); }
__device__ __forceinline__ void put(unsigned long long* p, unsigned long long w) { *(volatile unsigned long long*) p = w; }
__device__ __forceinline__ unsigned long long take(unsigned long long* p, unsigned* err) {
    const long long t0 = clock64();
    unsigned long long w;
    while ((w = *(const volatile unsigned long long*) p) == EMPTY)
        if (clock64() - t0 > 4000000000LL) {
            atomicOr(err, 1u);
            return 0;
        }
    put(p, EMPTY);
    return w;
}

__global__ void k_sum_direct(SumDirect s, float* x, int T, int call, RingMoe m) {
    const int n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x, g = s.card;
    const size_t in0 = (size_t) (call & 1) * (NCARD - 1) * MAXT * CW, ag0 = (size_t) (call & 1) * MAXT * NW;
    auto from = [&](int k, int t, int i) { return in0 + ((size_t) (k - 1) * MAXT + t) * CW + i; };   // the card k before this one's
    float v[VW];
    for (int e = tid; e < T * NW; e += n) {   // my part of the other cards' chunks
        const int t = e / NW, w = e % NW;
        int c = w * NCARD / NW;
        while (w < wlo(c)) --c;
        while (w >= wlo(c + 1)) ++c;
        if (c == g) continue;
#pragma unroll
        for (int j = 0; j < VW; ++j) v[j] = part_of(x, m, T, t, VW * w + j);
        put(s.peer_in[c] + from((c - g + NCARD) % NCARD, t, w - wlo(c)), pack(v, s.err));
    }
    const int lo = wlo(g), len = wlo(g + 1) - lo;
    for (int e = tid; e < T * len; e += n) {   // my chunk: mine and the others', to every card
        const int t = e / len, i = e % len;
#pragma unroll
        for (int j = 0; j < VW; ++j) v[j] = part_of(x, m, T, t, VW * (lo + i) + j);
#pragma unroll
        for (int k = 1; k < NCARD; ++k) {
            const unsigned long long o = take(s.in + from(k, t, i), s.err);
#pragma unroll
            for (int j = 0; j < VW; ++j) v[j] += value(o, j);
        }
        const unsigned long long sum = pack(v, s.err);
#pragma unroll
        for (int c = 0; c < NCARD; ++c) put(s.peer_ag[c] + ag0 + (size_t) t * NW + lo + i, sum);
    }
    for (int e = tid; e < T * NW; e += n) {   // a word is here once every card, this one too, has read its x
        const unsigned long long sum = take(s.ag + ag0 + e, s.err);
        float* row = x + (size_t) (e / NW) * N;
#pragma unroll
        for (int j = 0; j < VW; ++j)
            if (const int i = VW * (e % NW) + j; i < N) row[i] = value(sum, j);
    }
}

}  // namespace

size_t sum_direct_in_words() { return (size_t) 2 * (NCARD - 1) * MAXT * CW; }
size_t sum_direct_ag_words() { return (size_t) 2 * MAXT * NW; }

void sum_direct(const SumDirect& s, float* x, int T, int call, void* st, const RingMoe& m) {
    if (T < 1 || T > MAXT || call < 0) throw std::runtime_error("sum_direct: " + std::to_string(T) + " rows, call " + std::to_string(call));
    k_sum_direct<<<std::min(40, (T * NW + 255) / 256), 256, 0, (cudaStream_t) st>>>(s, x, T, call, m);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("sum_direct: ") + cudaGetErrorString(e));
}

}  // namespace fnx
