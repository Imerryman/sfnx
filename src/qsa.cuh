// QSA: the attention layers' block selection (included by kernels.cu), as llama.cpp's qwen4exp graph builds it.
// Blocks of QSA_POOL positions in order; a block's key is the mean of its members' raw indexer keys, RMS-normed and
// rotated to its first member's position, kept in f16 (the cache type). A row at position p sees the complete
// blocks [0, (p + 1) / 4) and always attends its tail, the last (p + 1) % 4 positions; it scores the visible blocks
// with its indexer query (4 heads, each RMS-normed and rotated to p): sum over heads of relu(q_h . k) / sqrt(128),
// and keeps the QSA_TOP highest (the lower block on a tie; llama.cpp's CUDA top-k takes tied blocks in atomic order,
// so any choice among exact ties is one it can make). With QSA_TOP or fewer visible blocks every block is kept: the
// attention is dense. A block's key is kept on its own card (kv_card) only. Decode: each card scores its own blocks
// and takes its QSA_TOP highest in that order; the cards swap those lists and each takes the union's QSA_TOP highest,
// which are the visible blocks' (a block among the QSA_TOP highest of all has fewer than QSA_TOP above it, so fewer on
// its own card): every card ends with the selection it computed alone when every card held every key. The prompt
// path gathers every card's keys onto every card for its rows' scores instead (many rows: the keys are fewer bytes).
namespace {

constexpr int QSA_POOL = 4, QSA_TOP = QSA_TOP_K / QSA_POOL, QSA_DIM = QSA_KEY, QSA_ROT = NROT;
static_assert(QSA_DIM % 16 == 0 && QSA_ROT <= QSA_DIM && QSA_TOP_K % QSA_POOL == 0,
              "the score tiles take QSA_DIM in sixteens, the rotary must fit a key, and top_k must divide into whole pools");
constexpr int QSA_ROWS = QSA_HEADS * QSA_DIM + QSA_DIM;   // the projection's rows: q (QSA_HEADS heads), then k

constexpr int QSA_MAXSEL = QSA_TOP * QSA_POOL + QSA_POOL - 1;

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((unsigned) h << 16); }

// y[t][r] = W_r . x[t] for the QSA_ROWS rows (r < QSA_HEADS * QSA_DIM: wq row r, else wk row r - that many), bf16 weights,
// f32 activations; a warp per row
template <int T>
__global__ void __launch_bounds__(256) k_idx_proj(const uint16_t* __restrict__ wq, const uint16_t* __restrict__ wk,
                                                 const float* __restrict__ x, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    if (r >= QSA_ROWS) return;
    const uint16_t* w = r < QSA_HEADS * QSA_DIM ? wq + (size_t) r * N : wk + (size_t) (r - QSA_HEADS * QSA_DIM) * N;
    float acc[T] = {};
#pragma unroll 4
    for (int c = lane * 2; c < N; c += 64) {
        const unsigned wv = *reinterpret_cast<const unsigned*>(w + c);
        const float w0 = bf16f((uint16_t) (wv & 0xffffu)), w1 = bf16f((uint16_t) (wv >> 16));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float2 xv = *reinterpret_cast<const float2*>(x + (size_t) t * N + c);
            acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, acc[t]));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = wsum(acc[t]);
        if (lane == 0) y[(size_t) t * QSA_ROWS + r] = v;
    }
}

// x (QSA_DIM values, one per thread): RMS norm with w, then NEOX rotary on the first QSA_ROT dims at pos
__device__ __forceinline__ float idx_norm_rope(float v, const float* w, int pos, float eps, const Rope& base, float* sh, float* buf) {
    const int i = threadIdx.x;
    const float ms = block_sum(v * v, sh) / (float) QSA_DIM;
    const float y = v * rsqrtf(ms + eps) * w[i];
    buf[i] = y;
    __syncthreads();
    float out = y;
    if (i < QSA_ROT) {
        const int k = i % (QSA_ROT / 2);
        const float theta = (float) rope_pos(base, pos, k) * rope_unit_freq(base, k, QSA_ROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        sn *= base.mscale; cs *= base.mscale;
        const float x0 = buf[k], x1 = buf[k + QSA_ROT / 2];
        out = i < QSA_ROT / 2 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    __syncthreads();
    return out;
}

// block (row t, part): part < 4: indexer query head `part` normed and rotated into q; part 4: the raw key into the ring
__global__ void __launch_bounds__(QSA_DIM) k_idx_prep(const float* __restrict__ y, const float* __restrict__ qn, __half* ring, int ring_rows,
                                                      float* __restrict__ q, const int* pos0p, float eps, Rope base, LaneRows lr, __half* const* rings) {
    const int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x, p = row_pos(lr, pos0p, t);
    if (rings) ring = rings[t];   // (a row a lane or more: each on its lane's)
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    const float* yt = y + (size_t) t * QSA_ROWS;
    if (part < QSA_HEADS) {
        q[(size_t) t * QSA_HEADS * QSA_DIM + part * QSA_DIM + i] =
            idx_norm_rope(yt[part * QSA_DIM + i], qn, p, eps, base, sh, buf);
    } else {
        ring[(size_t) (p % ring_rows) * QSA_DIM + i] = __float2half_rn(yt[QSA_HEADS * QSA_DIM + i]);
    }
}

// a row whose position completes a block pools it: the mean of the members' raw keys (f16), normed, rotated to the
// first member, stored f16 on the block's own card
__global__ void __launch_bounds__(QSA_DIM) k_idx_pool(const __half* ring, int ring_rows, const float* __restrict__ kn, __half* pooled, KvPages g,
                                                      const int* pos0p, float eps, Rope base, int card, LaneRows lr, __half* const* rings) {
    const int t = blockIdx.x, i = threadIdx.x, p = row_pos(lr, pos0p, t);
    if ((p + 1) % QSA_POOL != 0) return;
    const int j = (p + 1) / QSA_POOL - 1;
    if (kv_card(j) != card) return;
    if (rings) ring = rings[t];
    g = row_pages(g, lr, t);
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    float v = 0.f;
#pragma unroll
    for (int m = 0; m < QSA_POOL; ++m) v += __half2float(ring[(size_t) ((p - (QSA_POOL - 1) + m) % ring_rows) * QSA_DIM + i]);
    v *= 1.0f / (float) QSA_POOL;
    pooled[kvp_block(g, j) + i] = __float2half_rn(idx_norm_rope(v, kn, p - (QSA_POOL - 1), eps, base, sh, buf));
}

// k_idx_prep and k_idx_pool in one launch: parts 0 .. QSA_HEADS as k_idx_prep's, part QSA_HEADS + 1 k_idx_pool's, which
// takes the window's own raw keys from y (rounded to f16 as the ring holds them) and the earlier ones from the ring
__global__ void __launch_bounds__(QSA_DIM) k_idx_prep_pool(const float* __restrict__ y, const float* __restrict__ qn,
                                                           const float* __restrict__ kn, __half* ring, int ring_rows, float* __restrict__ q,
                                                           __half* pooled, KvPages g, const int* pos0p, float eps, Rope base, int card) {
    const int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x, pos0 = *pos0p, p = pos0 + t;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    const float* yt = y + (size_t) t * QSA_ROWS;
    if (part < QSA_HEADS) {
        q[(size_t) t * QSA_HEADS * QSA_DIM + part * QSA_DIM + i] = idx_norm_rope(yt[part * QSA_DIM + i], qn, p, eps, base, sh, buf);
    } else if (part == QSA_HEADS) {
        ring[(size_t) (p % ring_rows) * QSA_DIM + i] = __float2half_rn(yt[QSA_HEADS * QSA_DIM + i]);
    } else {
        if ((p + 1) % QSA_POOL != 0) return;
        const int j = (p + 1) / QSA_POOL - 1;
        if (kv_card(j) != card) return;
        float v = 0.f;
#pragma unroll
        for (int m = 0; m < QSA_POOL; ++m) {
            const int pm = p - (QSA_POOL - 1) + m;
            v += __half2float(pm >= pos0 ? __float2half_rn(y[(size_t) (pm - pos0) * QSA_ROWS + QSA_HEADS * QSA_DIM + i])
                                         : ring[(size_t) (pm % ring_rows) * QSA_DIM + i]);
        }
        v *= 1.0f / (float) QSA_POOL;
        pooled[kvp_block(g, j) + i] = __float2half_rn(idx_norm_rope(v, kn, p - (QSA_POOL - 1), eps, base, sh, buf));
    }
}

// decode: the scores of this card's visible blocks (block jl * NCARD + card at local index jl) for rows with more than
// QSA_TOP of them, into ls[t][jl]: a thread per block, each score as the single-card selection computed it
__global__ void __launch_bounds__(256) k_idx_score_own(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                       float* __restrict__ ls, int ld, const int* pos0p, LaneRows lr, int card) {
    const int t = blockIdx.y, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL;
    if (nv <= QSA_TOP) return;
    const int nl = kv_owned_blocks(nv, card);
    if ((int) (blockIdx.x * blockDim.x) >= nl) return;
    g = row_pages(g, lr, t);
    __shared__ float qs[QSA_HEADS * QSA_DIM];
    for (int k = threadIdx.x; k < QSA_HEADS * QSA_DIM; k += blockDim.x) qs[k] = q[(size_t) t * QSA_HEADS * QSA_DIM + k];
    __syncthreads();
    const int jl = blockIdx.x * blockDim.x + threadIdx.x;
    if (jl >= nl) return;
    const uint4* kr = reinterpret_cast<const uint4*>(pooled + kvp_block(g, jl * NCARD + card));
    float d[QSA_HEADS] = {};
#pragma unroll 4
    for (int c = 0; c < QSA_DIM / 8; ++c) {
        const uint4 u = kr[c];
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 kv = __half22float2(h2[k]);
            const int dim = c * 8 + 2 * k;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) d[h] = fmaf(qs[h * QSA_DIM + dim], kv.x, fmaf(qs[h * QSA_DIM + dim + 1], kv.y, d[h]));
        }
    }
    const float w = rsqrtf((float) QSA_DIM);
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(d[h], 0.f) * w;
    ls[(size_t) t * ld + jl] = s;
}

// the prompt path's scores on the tensor cores, from the gathered keys (every visible block's, keys[j]): a block takes
// 16 rows (their 4 heads: 64 rows of q, in f16 high and low halves) against 64 blocks' keys (f16 already), f32
// accumulation; each key is read once per 16 rows instead of once per row. Columns past a row's visible blocks get
// scores too (the select reads only the visible ones)
constexpr int QSC_ROWS = 16, QSC_KEYS = 64, QSC_LD = QSA_DIM + 8, QSC_SLD = 16 + 4;
__global__ void __launch_bounds__(256) k_idx_score_tc(const float* __restrict__ q, const __half* __restrict__ keys,
                                                      float* __restrict__ scores, int max_pools, const int* pos0p, int T) {
    using namespace nvcuda;
    const int t0 = blockIdx.y * QSC_ROWS, j0 = blockIdx.x * QSC_KEYS, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tl = min(T, t0 + QSC_ROWS) - 1;   // the block's last row sees the most blocks
    const int nv_max = (*pos0p + tl + 1) / QSA_POOL;
    if (nv_max <= QSA_TOP || j0 >= nv_max) return;
    __shared__ __align__(32) __half qh[QSC_ROWS * QSA_HEADS][QSC_LD];
    __shared__ __align__(32) __half ql[QSC_ROWS * QSA_HEADS][QSC_LD];
    __shared__ __align__(32) float st[8][16][QSC_SLD];
    for (int e = tid; e < QSC_ROWS * QSA_HEADS * QSA_DIM; e += 256) {
        const int r = e / QSA_DIM, d = e % QSA_DIM;
        const float x = t0 + r / QSA_HEADS < T ? q[(size_t) t0 * QSA_HEADS * QSA_DIM + e] : 0.f;
        const __half h = __float2half_rn(x);
        qh[r][d] = h;
        ql[r][d] = __float2half_rn(x - __half2float(h));
    }
    __syncthreads();
    const float w = rsqrtf((float) QSA_DIM);
    // 16 output tiles (4 of rows x 4 of keys); warp w takes row tile w / 2, key tiles 2 (w % 2) and 2 (w % 2) + 1
    const int rt = warp / 2;
    for (int kk = 0; kk < 2; ++kk) {
        const int kt = (warp % 2) * 2 + kk, jt = j0 + kt * 16;
        if (jt >= nv_max) break;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
        wmma::fill_fragment(fs, 0.f);
#pragma unroll
        for (int d0 = 0; d0 < QSA_DIM; d0 += 16) {
            wmma::load_matrix_sync(fb, keys + (size_t) jt * QSA_DIM + d0, QSA_DIM);   // keys has room for a tile past the last block
            wmma::load_matrix_sync(fa, &qh[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
            wmma::load_matrix_sync(fa, &ql[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
        }
        wmma::store_matrix_sync(&st[warp][0][0], fs, QSC_SLD, wmma::mem_row_major);
        __syncwarp();
        // the tile's 4 rows x 16 keys: the heads' relus summed in k_idx_score_own's order
        for (int e = lane; e < 4 * 16; e += 32) {
            const int r = e / 16, c = e % 16, t = t0 + rt * 4 + r, j = jt + c;
            if (t >= T || j >= max_pools) continue;
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(st[warp][r * QSA_HEADS + h][c], 0.f) * w;
            scores[(size_t) t * max_pools + j] = s;
        }
        __syncwarp();
    }
}

constexpr int QSA_SEL_THREADS = 1024;

// the want-th largest of the n keys key(i) (as unsigned) in a block of QSA_SEL_THREADS threads, want <= n: thr, the
// threshold key, and want_eq, how many of the keys equal to it are among the want largest. Four 8-bit radix passes
// (scores share their high bits: per key, the first pass's atomics all hit two or three bins and queue, so a warp's
// keys of one bin are counted with one atomic)
template <class Key>
__device__ __forceinline__ void qsa_radix(const Key& key, int n, unsigned want0, unsigned& thr, unsigned& want_eq) {
    const int tid = threadIdx.x;
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    unsigned prefix = 0, mask = 0, want = want0;   // find the want-th largest among keys matching prefix on mask
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += QSA_SEL_THREADS) hist[b] = 0;
        __syncthreads();
        for (int j0 = 0; j0 < n; j0 += QSA_SEL_THREADS) {
            const int j = j0 + tid;
            const unsigned k = j < n ? key(j) : 0u;
            const bool in = j < n && (k & mask) == prefix;
            const unsigned bin = in ? (k >> shift) & 255u : 256u;
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (in && (tid & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], (unsigned) __popc(peers));
        }
        __syncthreads();
        if (tid < 32) {   // the highest bin b > 0 where the count from 255 down reaches want, else 0; acc: the count above b
            const int lane = tid, hi = 255 - 8 * lane;   // lane l: bins hi .. hi - 7
            unsigned own = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) own += hist[hi - i];
            unsigned before = own;   // inclusive scan over the lanes (higher bins first), then exclusive
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, before, o);
                if (lane >= o) before += v;
            }
            before -= own;
            const unsigned hit = __ballot_sync(0xffffffffu, before + own >= want);
            const int first = hit ? __ffs(hit) - 1 : 31;
            if (lane == first) {
                unsigned acc = before;
                int b = hi - 7;
                for (int i = 0; i < 8; ++i) {
                    const int bb = hi - i;
                    if (bb == 0 || acc + hist[bb] >= want) {
                        b = bb;
                        break;
                    }
                    acc += hist[bb];
                }
                prefix_s = prefix | ((unsigned) b << shift);
                want_s = want - acc;
            }
        }
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    thr = prefix;
    want_eq = want;
}

#include "qsa_pick.cuh"

// in-place inclusive scan of s[0 .. QSA_SEL_THREADS) (Hillis-Steele over the block)
__device__ __forceinline__ void qsa_scan(int* s) {
    const int tid = threadIdx.x;
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s[tid - o] : 0;
        __syncthreads();
        s[tid] += a;
        __syncthreads();
    }
}

// the prompt path's selection (every card scores every block on the gathered keys): row t's attended positions on this
// card (block j owned by card kv_card(j)), as local indices kv_local_block(j) * 4 + p % 4, ascending, into cells[t]
// (n_cells[t] of them), or n_cells[t] = -1 when every visible block is kept (dense). A block per row: the QSA_TOP-th
// highest score (scores >= 0: their bits order as unsigned), then the blocks above it and the first ties by index, in
// index order, then the tail. SAMPLED: by qsa_pick where it can, the same cells.
template <bool SAMPLED>
__global__ void __launch_bounds__(QSA_SEL_THREADS) k_idx_select(const float* __restrict__ scores, int* __restrict__ cells,
                                                                int* __restrict__ n_cells, int max_pools, const int* pos0p,
                                                                int card, LaneRows lr) {
    const int t = blockIdx.x, tid = threadIdx.x, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    if (nv <= QSA_TOP) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    const unsigned* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    if constexpr (SAMPLED) {
        __shared__ PickRoom room;
        __shared__ int sel[QSA_TOP];
        if (qsa_pick(room, [&](int j) { return key[j]; }, nv, QSA_TOP, sel)) {
            const bool mine = tid < QSA_TOP && kv_card(sel[tid]) == card;
            const int out = pick_before(room, mine);
            int* row = cells + (size_t) t * QSA_MAXSEL;
            if (mine)
#pragma unroll
                for (int m = 0; m < QSA_POOL; ++m) row[out * QSA_POOL + m] = kv_local_block(sel[tid]) * QSA_POOL + m;
            if (tid == QSA_SEL_THREADS - 1) {   // no block of its own: `out` is the card's selected-block count
                int n = out * QSA_POOL;
                const int jt = p / QSA_POOL;
                if (kv_card(jt) == card)
                    for (int m = 0; m < n_tail; ++m) row[n++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
                n_cells[t] = n;
            }
            return;
        }
    }
    unsigned thr, want;
    qsa_radix([&](int j) { return key[j]; }, nv, QSA_TOP, thr, want);
    // `want` ties at thr are kept (the first by index). Contiguous chunks per thread
    const int chunk = (nv + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS, j0 = min(nv, tid * chunk), j1 = min(nv, j0 + chunk);
    int n_gt = 0, n_eq = 0;
    for (int j = j0; j < j1; ++j) {
        const unsigned k = key[j];
        n_gt += k > thr;
        n_eq += k == thr;
    }
    __shared__ int s_gt[QSA_SEL_THREADS], s_eq[QSA_SEL_THREADS];
    s_gt[tid] = n_gt;
    s_eq[tid] = n_eq;
    __syncthreads();
    qsa_scan(s_eq);
    // which blocks of the chunk are taken (ties: the first `want` by index), then how many of them this card owns
    const int eq_start = s_eq[tid] - n_eq;
    int own = 0;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            own += take && kv_card(j) == card;
        }
    }
    __syncthreads();
    s_gt[tid] = own;
    __syncthreads();
    qsa_scan(s_gt);
    int out = s_gt[tid] - own;   // owned selected blocks before this chunk
    int* row = cells + (size_t) t * QSA_MAXSEL;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            if (take && kv_card(j) == card) {
#pragma unroll
                for (int m = 0; m < QSA_POOL; ++m) row[out * QSA_POOL + m] = kv_local_block(j) * QSA_POOL + m;
                ++out;
            }
        }
    }
    if (tid == QSA_SEL_THREADS - 1) {   // the last chunk's thread: `out` is the card's selected-block count
        int n = out * QSA_POOL;
        const int jt = p / QSA_POOL;   // the tail's block (incomplete)
        if (kv_card(jt) == card)
            for (int m = 0; m < n_tail; ++m) row[n++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = n;
    }
}

// k_idx_select's list the long way (qsa_radix, then every thread its chunk of the blocks), into sel in index order
template <class Key> __device__ __forceinline__ void qsa_pick_long(const Key& key, int n, int k, int* sel) {
    const int tid = threadIdx.x;
    unsigned thr, want;
    qsa_radix(key, n, (unsigned) k, thr, want);
    const int chunk = (n + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS, j0 = min(n, tid * chunk), j1 = min(n, j0 + chunk);
    __shared__ int s_eq[QSA_SEL_THREADS], s_tk[QSA_SEL_THREADS];
    int n_eq = 0;
    for (int j = j0; j < j1; ++j) n_eq += key(j) == thr;
    s_eq[tid] = n_eq;
    __syncthreads();
    qsa_scan(s_eq);
    const int eq_start = s_eq[tid] - n_eq;
    int took = 0;
    for (int j = j0, eq = eq_start; j < j1; ++j) {
        const unsigned v = key(j);
        took += v > thr || (v == thr && eq++ < (int) want);
    }
    s_tk[tid] = took;
    __syncthreads();
    qsa_scan(s_tk);
    int out = s_tk[tid] - took;
    for (int j = j0, eq = eq_start; j < j1; ++j) {
        const unsigned v = key(j);
        if (v > thr || (v == thr && eq++ < (int) want)) sel[out++] = j;
    }
    __syncthreads();
}
// the prompt path with its rows dealt to the cards (FNX_QSA_SPLIT=1): the QSA_TOP blocks of rows that are this card's to do, by their numbers in order (at most 65,536 of them), for
// every card alike. A row that sees no more than those has none
__global__ void __launch_bounds__(QSA_SEL_THREADS) k_idx_select_rows(const float* __restrict__ scores, unsigned short* __restrict__ out, int max_pools, const int* pos0p) {
    const int t = blockIdx.x, tid = threadIdx.x, nv = (*pos0p + t + 1) / QSA_POOL;
    if (nv <= QSA_TOP) return;
    __shared__ PickRoom room;
    __shared__ int sel[QSA_TOP];
    const unsigned* keys = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    auto key = [&](int j) { return keys[j]; };
    if (!qsa_pick(room, key, nv, QSA_TOP, sel)) qsa_pick_long(key, nv, QSA_TOP, sel);
    if (tid < QSA_TOP) out[(size_t) t * QSA_TOP + tid] = (unsigned short) sel[tid];
}
// and what a card makes of every row's: its own cells of them and their count, as k_idx_select has them
__global__ void __launch_bounds__(QSA_SEL_THREADS) k_idx_own_cells(const unsigned short* __restrict__ sel, int* __restrict__ cells, int* __restrict__ n_cells, const int* pos0p, int card) {
    const int t = blockIdx.x, tid = threadIdx.x, p = *pos0p + t, nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL, jt = p / QSA_POOL;
    if (nv <= QSA_TOP) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    __shared__ PickRoom room;
    const int j = tid < QSA_TOP ? (int) sel[(size_t) t * QSA_TOP + tid] : 0;
    const bool mine = tid < QSA_TOP && kv_card(j) == card;
    const int out = pick_before(room, mine);
    int* row = cells + (size_t) t * QSA_MAXSEL;
    if (mine)
#pragma unroll
        for (int m = 0; m < QSA_POOL; ++m) row[out * QSA_POOL + m] = kv_local_block(j) * QSA_POOL + m;
    if (tid == QSA_SEL_THREADS - 1) {
        int n = out * QSA_POOL;
        if (kv_card(jt) == card)
            for (int m = 0; m < n_tail; ++m) row[n++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = n;
    }
}

// the exchange's flag protocol (as the chunk ring's rb_signal / rb_wait): the block's writes, a barrier, one system
// fence, the flag; the reader spins on the flag (a peer that never writes sets err bit 1), fences, then reads with
// __ldcg
__device__ __forceinline__ bool qx_wait(const unsigned* flag, unsigned tag, unsigned* err, long long t0) {
    while (*(const volatile unsigned*) flag != tag)
        if (word_lost(t0, err)) return false;
    return true;
}
__device__ __forceinline__ size_t qx_slot(int set, int from, int t) { return ((size_t) set * NCARD + from) * MAXT + t; }

// decode, part 1, rows with more than QSA_TOP visible blocks: this card's list, its QSA_TOP highest blocks (key
// descending, then index ascending: k_idx_select's order) in index order as words key | local block << 32, into its own
// list and every other card's slot, then its flag on each. A card with QSA_TOP or fewer visible blocks sends them all.
// SAMPLED: by qsa_pick where it can, the same list, a warp's words of it side by side: they cross to a peer together
template <bool SAMPLED>
__global__ void __launch_bounds__(QSA_SEL_THREADS) k_idx_pick_send(const float* __restrict__ ls, int ld, QsaX x, const int* pos0p, LaneRows lr,
                                                                  const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int t = blockIdx.x, tid = threadIdx.x, g = x.card, set = tag & 1, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL;
    if (nv <= QSA_TOP) return;
    const int nl = kv_owned_blocks(nv, g);
    const unsigned* key = reinterpret_cast<const unsigned*>(ls + (size_t) t * ld);
    unsigned long long* own = x.own + (size_t) t * QSA_TOP;
    auto put = [&](int i, unsigned k, int jl) {
        const unsigned long long w = (unsigned long long) k | ((unsigned long long) (unsigned) jl << 32);
        own[i] = w;
#pragma unroll
        for (int c = 1; c < NCARD; ++c) x.peer_in[(g + c) % NCARD][qx_slot(set, g, t) * QSA_TOP + i] = w;
    };
    bool sent = false;
    if constexpr (SAMPLED) {
        __shared__ PickRoom room;
        __shared__ int sel[QSA_TOP];
        if (nl > QSA_TOP && qsa_pick(room, [&](int j) { return key[j]; }, nl, QSA_TOP, sel)) {
            sent = true;
            if (tid < QSA_TOP) put(tid, key[sel[tid]], sel[tid]);
        }
    }
    if (sent) {
    } else if (nl <= QSA_TOP) {
        for (int jl = tid; jl < nl; jl += QSA_SEL_THREADS) put(jl, key[jl], jl);
    } else {
        unsigned thr, want;
        qsa_radix([&](int j) { return key[j]; }, nl, QSA_TOP, thr, want);
        const int chunk = (nl + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS, j0 = min(nl, tid * chunk), j1 = min(nl, j0 + chunk);
        int n_eq = 0;
        for (int j = j0; j < j1; ++j) n_eq += key[j] == thr;
        __shared__ int s_eq[QSA_SEL_THREADS], s_tk[QSA_SEL_THREADS];
        s_eq[tid] = n_eq;
        __syncthreads();
        qsa_scan(s_eq);
        const int eq_start = s_eq[tid] - n_eq;
        int took = 0;
        {
            int eq_before = eq_start;
            for (int j = j0; j < j1; ++j) {
                const unsigned k = key[j];
                took += k > thr || (k == thr && eq_before++ < (int) want);
            }
        }
        s_tk[tid] = took;
        __syncthreads();
        qsa_scan(s_tk);
        int out = s_tk[tid] - took, eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            if (k > thr || (k == thr && eq_before++ < (int) want)) put(out++, k, j);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
#pragma unroll
        for (int c = 1; c < NCARD; ++c) *(volatile unsigned*) (x.peer_flags[(g + c) % NCARD] + qx_slot(set, g, t)) = tag;
    }
}

// decode, part 2: the other cards' lists (their flags at the call's tag) and this card's, then the union's QSA_TOP
// highest in k_idx_select's order: keys above the threshold, and of the keys at it the lowest block indices (a second
// select, over the indices, when not all of them are taken). This card's taken blocks (its list is in index order) and
// the tail into cells, as k_idx_select writes them; dense rows: n_cells -1
__global__ void __launch_bounds__(QSA_SEL_THREADS) k_idx_pick_merge(QsaX x, int* __restrict__ cells, int* __restrict__ n_cells,
                                                                   const int* pos0p, LaneRows lr, const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int t = blockIdx.x, tid = threadIdx.x, g = x.card, set = tag & 1, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL,
              n_tail = (p + 1) % QSA_POOL;
    if (nv <= QSA_TOP) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    __shared__ unsigned uk[NCARD * QSA_TOP], uj[NCARD * QSA_TOP];
    __shared__ int off[NCARD + 1], s_tk[QSA_SEL_THREADS];
    __shared__ unsigned n_eq_s;
    if (tid == 0) {
        int o = 0;
        for (int k = 0; k < NCARD; ++k) {
            off[k] = o;
            o += min(QSA_TOP, kv_owned_blocks(nv, k));
        }
        off[NCARD] = o;
        n_eq_s = 0;
        const long long t0 = clock64();
        for (int c = 1; c < NCARD; ++c)
            if (!qx_wait(x.flags + qx_slot(set, (g + c) % NCARD, t), tag, x.err, t0)) break;
        __threadfence_system();
    }
    __syncthreads();
    for (int k = 0; k < NCARD; ++k) {
        const int n = off[k + 1] - off[k];
        const unsigned long long* src = k == g ? x.own + (size_t) t * QSA_TOP : x.in + qx_slot(set, k, t) * QSA_TOP;
        for (int i = tid; i < n; i += QSA_SEL_THREADS) {
            const unsigned long long w = __ldcg(src + i);
            uk[off[k] + i] = (unsigned) w;
            uj[off[k] + i] = (unsigned) (w >> 32) * NCARD + k;
        }
    }
    __syncthreads();
    const int U = off[NCARD];
    unsigned thr, want;
    qsa_radix([&](int i) { return uk[i]; }, U, QSA_TOP, thr, want);
    {
        unsigned e = 0;
        for (int i = tid; i < U; i += QSA_SEL_THREADS) e += uk[i] == thr;
        if (e) atomicAdd(&n_eq_s, e);
    }
    __syncthreads();
    unsigned jthr = 0xffffffffu;   // ties at thr with an index up to jthr are taken
    if (want < n_eq_s) {
        unsigned t2, w2;
        qsa_radix([&](int i) { return uk[i] == thr ? ~uj[i] : 0u; }, U, want, t2, w2);
        jthr = ~t2;
    }
    const int n_own = off[g + 1] - off[g];
    const int i = off[g] + tid;
    const bool take = tid < n_own && (uk[i] > thr || (uk[i] == thr && uj[i] <= jthr));
    s_tk[tid] = take;
    __syncthreads();
    qsa_scan(s_tk);
    int* row = cells + (size_t) t * QSA_MAXSEL;
    if (take) {
        const int out = s_tk[tid] - 1, jl = (int) uj[i] / NCARD;
#pragma unroll
        for (int m = 0; m < QSA_POOL; ++m) row[out * QSA_POOL + m] = jl * QSA_POOL + m;
    }
    if (tid == 0) {
        int n = s_tk[QSA_SEL_THREADS - 1] * QSA_POOL;
        const int jt = p / QSA_POOL;   // the tail's block (incomplete)
        if (kv_card(jt) == g)
            for (int m = 0; m < n_tail; ++m) row[n++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = n;
    }
}

// this card's keys of the blocks [from, to) into every card's keys (its own too), 16 threads a key
__device__ __forceinline__ void qsa_send_keys(const __half* __restrict__ pooled, const KvPages& g, const QsaX& x, int from, int to) {
    const int nl = kv_owned_blocks(to, x.card), part = threadIdx.x % 16;
    for (int jl = kv_owned_blocks(from, x.card) + blockIdx.x * 16 + threadIdx.x / 16; jl < nl; jl += gridDim.x * 16) {
        const int j = jl * NCARD + x.card;
        const uint4 v = *reinterpret_cast<const uint4*>(pooled + kvp_block(g, j) + part * 8);
#pragma unroll
        for (int k = 0; k < NCARD; ++k) *reinterpret_cast<uint4*>(x.peer_keys[k] + (size_t) j * QSA_DIM + part * 8) = v;
    }
}
// the prompt path: the blocks the chunk's T rows see, from block `from` on (0, or what the chunk before saw); the last
// block to finish raises this card's flag on the others. Chunks seeing QSA_TOP or fewer blocks need no keys (dense): no copy, no flag, no wait
__global__ void __launch_bounds__(256) k_idx_gather(const __half* __restrict__ pooled, KvPages g, QsaX x, const int* pos0p, int T,
                                                   const unsigned* tagp, int call, int from) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int card = x.card, nv = (*pos0p + T) / QSA_POOL;
    if (nv <= QSA_TOP) return;
    qsa_send_keys(pooled, g, x, from, nv);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(x.gcount, 1u) == gridDim.x - 1) {   // every block's copies are out
            *x.gcount = 0;
            __threadfence_system();
#pragma unroll
            for (int c = 1; c < NCARD; ++c) *(volatile unsigned*) (x.peer_gflags[(card + c) % NCARD] + card) = tag;
        }
    }
}
__global__ void k_idx_gather_wait(QsaX x, const int* pos0p, int T, const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    if ((*pos0p + T) / QSA_POOL <= QSA_TOP) return;
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        for (int c = 1; c < NCARD; ++c)
            if (!qx_wait(x.gflags + (x.card + c) % NCARD, tag, x.err, t0)) break;
        __threadfence_system();
    }
}

}  // namespace
