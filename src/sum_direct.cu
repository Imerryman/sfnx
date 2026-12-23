#include "sum_direct.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace fnx {

namespace {

static_assert(N % 4 == 0, "a row is whole words of four values");
constexpr int NW = N / 4;                  // words a row
constexpr int CW = NW / NCARD + 1;         // room for a chunk's
constexpr unsigned long long EMPTY = ~0ull;
// a word's wait in clocks (~2.9 s on a V100), and once one was given up on (err's bit 1), when nothing after it can be right:
// a window has dozens of sums, and a card that stopped would keep the others for minutes
constexpr long long WAIT = 4000000000LL, WAIT_LOST = 10000000LL;

__device__ __forceinline__ int wlo(int c) { return c * NW / NCARD; }   // card c's chunk: words [wlo(c), wlo(c + 1))
__device__ __forceinline__ float gate(float x) { return 1.0f / (1.0f + __expf(-x)); }

// this card's part of element (t, i), as kernels.cu's ring_x
__device__ __forceinline__ float part_of(const float* x, const RingMoe& m, int T, int t, int i) {
    if (!m.part) return x[(size_t) t * N + i];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) s = fmaf(m.topw[t * TOPK + k], m.part[((size_t) t * TOPK + k) * N + i], s);
    return fmaf(gate(m.logits[(size_t) t * (NEXP + 1) + NEXP]), m.part[((size_t) T * TOPK + t) * N + i], s);
}
__device__ __forceinline__ unsigned long long pack(const float* v, unsigned* err) {
    unsigned long long w = 0;
    bool ok = true;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ok = ok && fabsf(v[j]) <= RING_MAX;   // false for a NaN too
        w |= (unsigned long long) __half_as_ushort(__float2half_rn(v[j])) << (16 * j);
    }
    if (ok) return w;
    atomicOr(err, 2u);
    return 0;   // never the empty word: its reader would wait
}
__device__ __forceinline__ float value(unsigned long long w, int j) { return __half2float(__ushort_as_half((unsigned short) (w >> (16 * j)))); }
__device__ __forceinline__ void put(unsigned long long* p, unsigned long long w) { *(volatile unsigned long long*) p = w; }
__device__ __forceinline__ unsigned long long take(unsigned long long* p, unsigned* err) {
    const long long t0 = clock64();
    unsigned long long w;
    while ((w = *(const volatile unsigned long long*) p) == EMPTY) {
        const long long waited = clock64() - t0;
        if (waited > WAIT || (waited > WAIT_LOST && (*(const volatile unsigned*) err & 1u))) {
            atomicOr(err, 1u);
            return 0;
        }
    }
    put(p, EMPTY);
    return w;
}

// ROWS: s.rows. A block sends all it has to send before it waits for a word, so every block must fit on the card at once
template <int ROWS>
__global__ void k_sum_direct(SumDirect s, float* x, int T, int call, RingMoe m) {
    const int n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x, g = s.card;
    const size_t in0 = (size_t) (call & 1) * (NCARD - 1) * ROWS * CW, ag0 = (size_t) (call & 1) * ROWS * NW;
    auto from = [&](int k, int t, int i) { return in0 + ((size_t) (k - 1) * ROWS + t) * CW + i; };   // the card k before this one's
    float v[4];
    for (int e = tid; e < T * NW; e += n) {   // my part of the other cards' chunks
        const int t = e / NW, w = e % NW;
        int c = w * NCARD / NW;
        while (w < wlo(c)) --c;
        while (w >= wlo(c + 1)) ++c;
        if (c == g) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = part_of(x, m, T, t, 4 * w + j);
        put(s.peer_in[c] + from((c - g + NCARD) % NCARD, t, w - wlo(c)), pack(v, s.err));
    }
    const int lo = wlo(g), len = wlo(g + 1) - lo;
    for (int e = tid; e < T * len; e += n) {   // my chunk: mine and the others', to every card
        const int t = e / len, i = e % len;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = part_of(x, m, T, t, 4 * (lo + i) + j);
#pragma unroll
        for (int k = 1; k < NCARD; ++k) {
            const unsigned long long o = take(s.in + from(k, t, i), s.err);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] += value(o, j);
        }
        const unsigned long long sum = pack(v, s.err);
#pragma unroll
        for (int c = 0; c < NCARD; ++c) put(s.peer_ag[c] + ag0 + (size_t) t * NW + lo + i, sum);
    }
    for (int e = tid; e < T * NW; e += n) {   // a word is here once every card, this one too, has read its x
        const unsigned long long sum = take(s.ag + ag0 + e, s.err);
#pragma unroll
        for (int j = 0; j < 4; ++j) x[4 * (size_t) e + j] = value(sum, j);
    }
}

}  // namespace

size_t sum_direct_in_words(int rows) { return (size_t) 2 * (NCARD - 1) * rows * CW; }
size_t sum_direct_ag_words(int rows) { return (size_t) 2 * rows * NW; }

void sum_direct_clear(const SumDirect& s) {
    for (const cudaError_t e : {cudaMemset(s.in, 0xff, sum_direct_in_words(s.rows) * sizeof(EMPTY)), cudaMemset(s.ag, 0xff, sum_direct_ag_words(s.rows) * sizeof(EMPTY))})
        if (e != cudaSuccess) throw std::runtime_error(std::string("sum_direct_clear: ") + cudaGetErrorString(e));
}

void sum_direct(const SumDirect& s, float* x, int T, int call, void* st, const RingMoe& m) {
    if (T < 1 || T > s.rows || call < 0 || (s.rows != MAXT && s.rows != SUM_PF_ROWS))
        throw std::runtime_error("sum_direct: " + std::to_string(T) + " rows, call " + std::to_string(call));
    const int blocks = (T * NW + 255) / 256;
    if (s.rows == MAXT) k_sum_direct<MAXT><<<std::min(40, blocks), 256, 0, (cudaStream_t) st>>>(s, x, T, call, m);
    else k_sum_direct<SUM_PF_ROWS><<<std::min(80, blocks), 256, 0, (cudaStream_t) st>>>(s, x, T, call, m);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("sum_direct: ") + cudaGetErrorString(e));
}

}  // namespace fnx
