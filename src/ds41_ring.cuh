// Stage-local FP32 reduce-scatter / all-gather. Logical peers belong to one
// socket; their count is independent of FNX_NCARD (4+2 in a six-card build).
#pragma once
#include "ds41_model.hpp"
#include "model.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

namespace fnx::ds41 {
struct StageRing {
    int card = 0, count = 0;
    unsigned long long *in = nullptr, *ag = nullptr;
    unsigned long long *next_in = nullptr, *next_ag = nullptr;
    unsigned* err = nullptr;
    int pitch = MAXT;
};
inline size_t ring_in_words(int count, int pitch = MAXT) { return size_t(2) * (count - 1) * pitch * ((N + count - 1) / count); }
inline size_t ring_ag_words(int pitch = MAXT) { return size_t(2) * pitch * N; }

namespace ring_detail {
__device__ inline void put(unsigned long long* p, float x, unsigned tag, unsigned* err) {
    if (!isfinite(x)) atomicOr(err, 2u);
    const unsigned long long bits = (static_cast<unsigned long long>(tag) << 32) | __float_as_uint(x);
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(bits) : "memory");
}
__device__ inline float take(const unsigned long long* p, unsigned tag, unsigned* err) {
    unsigned long long start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    for (;;) {
        unsigned long long bits, now;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(bits) : "l"(p) : "memory");
        if (unsigned(bits >> 32) == tag) return __uint_as_float(unsigned(bits));
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - start > 10000000000ull) { atomicOr(err, 1u); return 0.f; }
        __nanosleep(64);
    }
}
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
            if (s) v += take(slot(in, s - 1, t, j), tag, r.err);
            if (s < steps) put(slot(ni, s, t, j), v, tag, r.err);
            else {
                put(ag + size_t(t) * N + lo + j, v, tag, r.err);
                put(na + size_t(t) * N + lo + j, v, tag, r.err);
            }
        }
    }
    for (int hop = 1; hop < steps; ++hop) {
        const int c = (r.card + r.count - hop + 1) % r.count, lo = c * N / r.count, len = (c + 1) * N / r.count - lo;
        for (int e = tid; e < T * len; e += nt) {
            const size_t at = size_t(e / len) * N + lo + e % len;
            put(na + at, take(ag + at, tag, r.err), tag, r.err);
        }
    }
    for (int e = tid; e < T * N; e += nt) x[e] = take(ag + e, tag, r.err);
}
} // namespace ring_detail

// Call numbers are the layer's 2*l and 2*l+1. Tags are nonzero and <=
// 0xffffff; clear both sets with all peers idle before restarting the tag.
inline void stage_sum(const StageRing& r, float* x, int T, const unsigned* tag, int call, cudaStream_t st) {
    // ds41 WP9d: one-card stages need no collective (pair3 range check).
    if(r.count==1 && r.card==0 && T>=1 && T<=r.pitch)return;
    if ((r.count != 2 && r.count != 4) || r.card < 0 || r.card >= r.count || T < 1 || T > r.pitch ||
        call < 0 || call >= 255 || !r.in || !r.ag || !r.next_in || !r.next_ag || !r.err || !tag || !x)
        throw std::runtime_error("ds41 stage ring: invalid geometry or buffers");
    ring_detail::sum<<<40,256,0,st>>>(r, x, T, tag, call);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
} // namespace fnx::ds41
