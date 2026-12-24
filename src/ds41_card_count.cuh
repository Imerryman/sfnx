// The kernel of ds41_card_count.hpp, on the last stage's first card, once each card of the stage has its best words of the window's rows. One block, a warp a row: it takes the cards' lists out of their memories, puts
// them in one order and says what stands behind the row; then a thread a stream walks along its rows. The requests of the draft behind the window are what comes out. Included by ds41_block.cu and by the test.
#pragma once
#include "ds41_card_count.hpp"
#include "ds41_dspark.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
namespace fnx::ds41 {
static_assert(sizeof(CardCount) % 4 == 0);
union CountRoom {   // a row's: the cards' lists, and once they are one, what card_row reads (a block has 48 KB for all of its rows)
    struct { float v[COUNT_CARDS * COUNT_BEST]; int id[COUNT_CARDS * COUNT_BEST]; } list;
    struct { double e1[COUNT_BEST], e2[COUNT_BEST]; } e;
};
static __global__ void k_card_count(const CardCount* ask, CardLists in, DsReq* out) {
    __shared__ CountRoom room[MAXT];
    __shared__ float v[MAXT][COUNT_BEST];
    __shared__ int id[MAXT][COUNT_BEST];
    __shared__ RowSays says[MAXT];
    __shared__ CardCount c;
    const int tid = threadIdx.x, t = tid >> 5, lane = tid & 31;
    for (int i = tid; i < int(sizeof(CardCount) / 4); i += blockDim.x) reinterpret_cast<int*>(&c)[i] = reinterpret_cast<const int*>(ask)[i];
    __syncthreads();
    if (t < c.rows) {
        const int all = in.cards * in.each, n = min(COUNT_BEST, all);
        for (int i = lane; i < all; i += 32) {
            const int k = i / in.each;
            const size_t at = size_t(t) * in.each + (i - k * in.each);
            room[t].list.v[i] = in.v[k][at], room[t].list.id[i] = in.id[k][at];
        }
        __syncwarp();
        if (lane == 0) {
            int next[COUNT_CARDS];
#pragma unroll
            for (int k = 0; k < COUNT_CARDS; ++k) next[k] = 0;
#pragma unroll 1
            for (int i = 0; i < n; ++i) {
                int best = -1, word = 0;
                float x = 0.f;
#pragma unroll
                for (int k = 0; k < COUNT_CARDS; ++k)
                    if (k < in.cards && next[k] < in.each) {
                        const float y = room[t].list.v[k * in.each + next[k]];
                        const int w = room[t].list.id[k * in.each + next[k]];
                        if (best < 0 || y > x || (y == x && w < word)) best = k, x = y, word = w;
                    }
                v[t][i] = x, id[t][i] = word;
#pragma unroll
                for (int k = 0; k < COUNT_CARDS; ++k) next[k] += k == best;
            }
        }
        __syncwarp();
        int s = 0;
        while (s + 1 < c.lanes && t >= c.lane[s + 1].r0) ++s;
        const CardLane& L = c.lane[s];
        auto& e = room[t].e;
        if (row_draws(L, c.given + L.r0)) {
            const double inv = 1.0 / L.temperature, x = v[t][0], y = v[t][0] * inv;
            for (int i = lane; i < n; i += 32) e.e1[i] = exp((double) v[t][i] - x), e.e2[i] = exp(v[t][i] * inv - y);
            __syncwarp();
        }
        if (lane == 0) says[t] = card_row(L, v[t], id[t], n, t - L.r0, c.word + L.r0, c.given + L.r0, c.draw + L.r0, e.e1, e.e2, e.e2);   // (its numbers in the place of e2, which it has read by then)
    }
    __syncthreads();
    if (tid < c.lanes) {
        const CardLane& L = c.lane[tid];
        int word;
        const int kept = card_kept(L, says, &word);
        if (c.wrong && tid == 0) word ^= 1;
        out[tid] = {L.lane, L.pos + kept - 1, word >= 0 && word < VOCAB ? word : 0};   // (what a card that has flagged an error leaves in its list is no word: that window fails)
    }
}
inline void card_count(const CardCount* ask, const CardLists& in, DsReq* out, cudaStream_t st) {
    bool ok = ask && out && in.cards >= 1 && in.cards <= COUNT_CARDS && (in.each == 1 || in.each == COUNT_BEST);
    for (int k = 0; ok && k < in.cards; ++k) ok = in.v[k] && in.id[k];
    if (!ok) throw std::runtime_error("ds41 card count: one to four cards' lists of 1 or 64 words a row");
    k_card_count<<<1, 32 * MAXT, 0, st>>>(ask, in, out);
    if (const auto e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("ds41 card count: ") + cudaGetErrorString(e));
}
}  // namespace fnx::ds41
