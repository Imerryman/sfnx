// The CPU pool's answer for two cards behind one switch, each half of the columns (FNX_DS41_ANSWER_HALVES=ROWS: for windows of so many rows and more; included by ds41_tier.cu).
//
// Every card of a stage adds the CPU's part to the same sum, and tier::k_tier_wait_add has each of them fetch the whole of it, two parts of 20 KB a row. Two cards share a line to the host, and at 11 GB/s it
// is full: 46 us for six rows. Here a card fetches half of the columns, adds them up and stores the sums on its neighbour too, through the switch and not over that line: 31 us (ds41_answer_test).
//
// The neighbour's row is written where it lies, so it has to be done with it first: two turns (ds41_words.cuh). A card says that its own sum of the layer is through, before anything else; the other stores
// there once it has seen that. And each block says when its columns are there; nobody goes on before. A card that gives up says both all the same: its flag fails the window, and nobody waits for it.
#pragma once
#include "ds41_tier.hpp"
#include "ds41_words.cuh"
#include "tier_kernels.cuh"

namespace fnx::ds41 {
static_assert(ANSWER_TURNS == 1 + tier::WAIT_BLOCKS);

__global__ void __launch_bounds__(tier::WAIT_THREADS) k_answer_halves(tier::CallDev c, int T, float* out, float* theirs, unsigned* err, unsigned long long limit_ns, Turns t, int card, int other, int use) {
    using namespace tier;
    __shared__ int st;
    __shared__ uint32_t rows;
    const int tid = threadIdx.x, b = blockIdx.x;
    if (*c.nent < 0 || T < 1 || T > cpu::MB_ROWS) {
        if (!tid && !b) atomicOr(err, ERR_ABORT);
        return;
    }
    if (*c.nent == 0) return;   // (on both alike)
    const uint32_t seq = call_seq((uint32_t) c.ctl[1], c.call);
    cpu::MbRespHead* a = c.L.resp(c.box, c.L.slot_of(seq));
    if (!tid) {
        if (!b) put_word<AT_TURN>(t.peer[other] + card, turn_of(t, use), true);
        const unsigned long long t0 = tier_clock();
        int s = wait_state(ld_acquire_sys(&a->seq), seq);
        const bool waited = s == W_PENDING;
        while (s == W_PENDING) {
            __nanosleep(64);
            s = wait_state(ld_acquire_sys(&a->seq), seq);
            if (s == W_PENDING && (tier_clock() - t0 > limit_ns || *static_cast<const volatile unsigned*>(err))) s = -1;
        }
        if (s == W_DONE) rows = *(volatile uint32_t*) &a->rows;
        else {
            atomicOr(err, s == W_ABORT ? ERR_ABORT : ERR_TIMEOUT);
            if (!b && c.stats) atomicExch(&c.stats[S_LAST_ERR], s == W_ABORT ? (unsigned long long) *(volatile uint32_t*) &a->err : 0xffffull);
        }
        if (!b && c.stats) {
            const unsigned long long dt = tier_clock() - t0;
            atomicAdd(&c.stats[S_WAIT_NS], dt);
            if (waited) atomicAdd(&c.stats[S_WAITS], 1ull);
            if (c.lstats) atomicAdd(&c.lstats[L_WAIT_NS], dt);
        }
        Patience patience(err);
        if (s == W_DONE && look<AT_TURN>(t.in + other, true) != turn_of(t, use))
            do {
                if (patience.out()) { s = -1; break; }   // (it has flagged this card)
            } while (look<AT_TURN, true>(t.in + other, true) != turn_of(t, use));
        st = s;
    }
    __syncthreads();
    if (st == W_DONE) {
        const int nq = c.L.n_out / 8, first = card < other ? 0 : nq, parts = c.parts ? c.parts : c.L.parts;   // half a row, by four columns
        for (int idx = b * WAIT_THREADS + tid; idx < T * nq; idx += gridDim.x * WAIT_THREADS) {
            const int row = idx / nq, j = first + idx - row * nq;
            if (!(rows >> row & 1u)) continue;
            const size_t at = (size_t) row * (c.L.n_out / 4) + j;
            float4 v = reinterpret_cast<const float4*>(out)[at];
            for (int p = 0; p < parts; ++p) {   // (k_tier_wait_add's sums, in its order)
                const float4 q = __ldcv((const float4*) c.L.part(a, p, row) + j);
                v.x += q.x, v.y += q.y, v.z += q.z, v.w += q.w;
            }
            reinterpret_cast<float4*>(out)[at] = v;
            reinterpret_cast<float4*>(theirs)[at] = v;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid) return;
    const int mine = (1 + b) * TURN_PEERS;
    put_word<AT_TURN>(t.peer[other] + mine + card, turn_of(t, use), true);
    Patience patience(err);
    if (look<AT_TURN>(t.in + mine + other, true) != turn_of(t, use))
        do {
            if (patience.out()) break;
        } while (look<AT_TURN, true>(t.in + mine + other, true) != turn_of(t, use));
}
// out, theirs: this card's rows of the sum, N floats each, and the neighbour's; use: another one for each layer of a window
inline void answer_halves(const tier::CallDev& c, int T, float* out, float* theirs, unsigned* err, unsigned long long limit_ns, const Turns& t, int card, int other, int use, cudaStream_t st) {
    if (!out || !theirs || !err || !t.in || !t.tag || other < 0 || other >= TURN_PEERS || other == card || !t.peer[other] || c.L.n_out % 8 || use < 0) throw std::runtime_error("ds41 answer: halves for two cards with their turns");
    k_answer_halves<<<tier::WAIT_BLOCKS, tier::WAIT_THREADS, 0, st>>>(c, T, out, theirs, err, limit_ns, t, card, other, use);
}
}  // namespace fnx::ds41
