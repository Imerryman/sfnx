// The CPU pool's answer as rounded words (FNX_DS41_ANSWER_QUADS), for tier::k_tier_wait_add's place; included by ds41_tier.cu.
#pragma once
#include "ds41_tier.hpp"
#include "ds41_words.cuh"
#include "tier_kernels.cuh"

namespace fnx::ds41 {
// k_tier_wait_add's wait for the answer's number, by thread 0 of a block: its state, and *rows the window rows that have a part. The first block counts it
__device__ __forceinline__ int answer_awaited(const tier::CallDev& c, const cpu::MbRespHead* a, uint32_t seq, unsigned* err, unsigned long long limit_ns, uint32_t* rows) {
    using namespace tier;
    const bool counts = !blockIdx.x && c.stats;
    const unsigned long long t0 = tier_clock();
    int s = wait_state(ld_acquire_sys(&a->seq), seq);
    const bool waited = s == W_PENDING;
    while (s == W_PENDING) {
        __nanosleep(64);
        s = wait_state(ld_acquire_sys(&a->seq), seq);
        if (s == W_PENDING && (tier_clock() - t0 > limit_ns || *static_cast<const volatile unsigned*>(err))) s = -1;
    }
    if (s == W_DONE) *rows = *(volatile const uint32_t*) &a->rows;
    else {
        atomicOr(err, s == W_ABORT ? ERR_ABORT : ERR_TIMEOUT);
        if (counts) atomicExch(&c.stats[S_LAST_ERR], s == W_ABORT ? (unsigned long long) *(volatile const uint32_t*) &a->err : 0xffffull);
    }
    if (counts) {
        const unsigned long long dt = tier_clock() - t0;
        atomicAdd(&c.stats[S_WAIT_NS], dt);
        if (waited) atomicAdd(&c.stats[S_WAITS], 1ull);
        if (c.lstats) atomicAdd(&c.lstats[L_WAIT_NS], dt);
    }
    return s;
}
// The answer as rounded words (FNX_DS41_ANSWER_QUADS, SvcOpts::words): four values of the pool's sum each, 10 KB a row and not 20; the columns [first, first + columns) of it, or all (0). A word that is none
// says that the pool had a value which does not fit one: that flags the card as such a value between the cards does
__global__ void __launch_bounds__(tier::WAIT_THREADS) k_answer_words(tier::CallDev c, int T, float* out, unsigned* err, unsigned long long limit_ns, int first, int columns) {
    using namespace tier;
    __shared__ int st;
    __shared__ uint32_t rows;
    const int tid = threadIdx.x, b = blockIdx.x;
    if (*c.nent < 0 || T < 1 || T > cpu::MB_ROWS) {
        if (!tid && !b) atomicOr(err, ERR_ABORT);
        return;
    }
    if (*c.nent == 0) return;
    const uint32_t seq = call_seq((uint32_t) c.ctl[1], c.call);
    const cpu::MbRespHead* a = c.L.resp(c.box, c.L.slot_of(seq));
    if (!tid) st = answer_awaited(c, a, seq, err, limit_ns, &rows);
    __syncthreads();
    if (st != W_DONE) return;
    const int nq = (columns ? columns : c.L.n_out) / 8;
    for (int idx = b * WAIT_THREADS + tid; idx < T * nq; idx += gridDim.x * WAIT_THREADS) {
        const int row = idx / nq, j = first / 8 + idx - row * nq;
        if (!(rows >> row & 1u)) continue;
        const ulonglong2 q = __ldcv(reinterpret_cast<const ulonglong2*>(c.L.part(const_cast<cpu::MbRespHead*>(a), 0, row)) + j);
        if (!whole_word(q.x) || !whole_word(q.y)) { atomicOr(err, 2u); continue; }
        float4* to = reinterpret_cast<float4*>(out) + (size_t) row * (c.L.n_out / 4) + 2 * j;
        float4 v = to[0], w = to[1];
        const float4 x = quad_of(q.x), y = quad_of(q.y);
        v.x += x.x, v.y += x.y, v.z += x.z, v.w += x.w, w.x += y.x, w.y += y.y, w.z += y.z, w.w += y.w;
        to[0] = v, to[1] = w;
    }
}
inline void answer_words(const tier::CallDev& c, int T, float* out, unsigned* err, unsigned long long limit_ns, cudaStream_t st, int first = 0, int columns = 0) {
    if (!out || !err || c.L.n_out % 8 || first % 8 || columns % 8) throw std::runtime_error("ds41 answer: words hold four columns each");
    k_answer_words<<<tier::WAIT_BLOCKS, tier::WAIT_THREADS, 0, st>>>(c, T, out, err, limit_ns, first, columns);
}
}  // namespace fnx::ds41
