// One step's draw, for the lanes that draw (src/ds41_draw.hpp says how): between the step that adds the Markov bias to its rows and the pick, which takes the largest key of a lane's
// blocks. It writes every one of a drawing lane's blocks, so that none of the step's own keys is left, and touches no other lane's. Included by ds41_dspark.cu, whose keys it writes.
// It reads a lane's row twice, 0.5 MB, and not the Markov table; lanes and step are arguments, so one program serves all.
#pragma once

#include "ds41_draw.hpp"

namespace {

__global__ void __launch_bounds__(256) k_ds_draw(const float* __restrict__ logits, int v0, int nv, const fnx::ds41::Draw* __restrict__ draws, int L, int i,
                                                 unsigned long long* __restrict__ best, fnx::ds41::Mass* __restrict__ mass) {
    __shared__ unsigned long long keys[8];
    __shared__ float part[8];
    __shared__ float top;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, b = blockIdx.x;
    const int lo = (int) ((long long) nv * b / gridDim.x), hi = (int) ((long long) nv * (b + 1) / gridDim.x);
    for (int l = 0; l < L; ++l) {
        const float heat = draws[l].heat;
        if (!(heat > 0.f)) continue;   // (every thread alike)
        const float* z = logits + (size_t) (l * DS_BLOCK + i) * nv;
        unsigned long long key = 0ull;
        float t = -HUGE_VALF, sum = 0.f;
        for (int v = lo + tid; v < hi; v += 256) {
            const uint32_t g = (uint32_t) (v0 + v);
            t = fmaxf(t, heat * z[v]);
            key = max(key, pick_key(fnx::ds41::race(z[v], heat, fnx::ds41::draw_numbers(draws[l].key, i, g >> 2).x[g & 3]), (int) g));
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) key = max(key, __shfl_xor_sync(FULL, key, o)), t = fmaxf(t, __shfl_xor_sync(FULL, t, o));
        if (lane == 0) keys[warp] = key, part[warp] = t;
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < 8; ++w) part[0] = fmaxf(part[0], part[w]), keys[0] = max(keys[0], keys[w]);
            top = part[0];
            best[(size_t) l * DS_MK_BLOCKS + b] = keys[0];
        }
        __syncthreads();
        for (int v = lo + tid; v < hi; v += 256) sum += expf(heat * z[v] - top);
        sum = wsum(sum);
        if (lane == 0) part[warp] = sum;
        __syncthreads();
        if (tid == 0) {
            float s = 0.f;
            for (int w = 0; w < 8; ++w) s += part[w];
            fnx::ds41::Mass m;
            m.top = top, m.sum = s;
            mass[(size_t) (l * DS_BLOCK + i) * DS_MK_BLOCKS + b] = m;
        }
        __syncthreads();
    }
}

}  // namespace
