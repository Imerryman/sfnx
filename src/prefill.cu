// fnx prompt path: a prompt's rows in chunks of up to FNX_PF_ROWS (default 4096), as llama.cpp's CUDA backend runs a batch on a V100: the
// dense matrices dequantized to f16 and multiplied with cuBLAS on the tensor cores (f16 x f16, fp32 accumulation; FNX_PF_F16ACC=1
// accumulates in f16 as llama.cpp's COMPUTE_16F does), the f32 router and the bf16 indexer projections as f32 sgemm, the
// routed experts through the decode kernels' arithmetic in jobs of up to PF_JOB rows per expert. The recurrent core and the attention
// run per group of MAXT rows through the decode kernels (each group with its own position and tag, so the recurrent
// history's parity steps as it does window by window). The sums across the cards use a ring sized for a chunk.
// What the chunk leaves is the state a run of windows over the same rows leaves: K/V, recurrent states and
// histories, the PLE history, the QSA keys, and with the draft layer attached its K/V and QSA keys too (the draft layer
// over the chunk's final residuals in windows of MAXT rows).
#include "pipe.cuh"          // ds41 WP5b
#include "pipe_remote.hpp"   // ds41 WP5b
#include "pass_watch.hpp"
#include "prompt_passes.hpp"
#include "pf_rows.cuh"
#include "modules.hpp"
#include "sum_direct.hpp"
#include "pf_common.cuh"
#include "engine.hpp"
#include "engine_impl.hpp"
#include "env.hpp"
#include "pf_ring_plan.hpp"
#include "xs_units.hpp"

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace fnx {

namespace {

constexpr size_t PF_WH = (size_t) 16 << 20;                      // halves: a dense matrix's f16 staging (larger ones go in slices)

// buffers carved from a block (aligned to 256 bytes); with base null it only sums the sizes
struct Arena {
    char* base;
    size_t size, off = 0;
    bool fits(size_t bytes) const { return ((off + 255) & ~(size_t) 255) + bytes <= size; }
    template <typename T> T* take(size_t n) {
        off = (off + 255) & ~(size_t) 255;
        if (off + n * sizeof(T) > size) throw std::runtime_error("prefill: an arena overflowed");
        T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
        off += n * sizeof(T);
        return p;
    }
};

__device__ __forceinline__ float pf_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float pf_silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float pf_wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float pf_wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ float pf_block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = pf_wsum(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float r = 0.f;
    for (int w = 0; w < nw; ++w) r += sh[w];
    __syncthreads();
    return r;
}

// ---------------------------------------------------------------- conversions
__global__ void k_f16_f32(const __half* __restrict__ x, int rows, int cols, float* __restrict__ y, int ldy) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) rows * cols; e += (size_t) gridDim.x * blockDim.x)
        y[(e / cols) * ldy + e % cols] = __half2float(x[e]);
}
__global__ void k_bf16_f32(const uint16_t* __restrict__ x, size_t n, float* __restrict__ y) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x)
        y[e] = __uint_as_float((unsigned) x[e] << 16);
}

// ---------------------------------------------------------------- hyper-connection read, batched
// row t: R' = R + bo * 2 sigmoid(inj / HC) per stream (written back), rs[t][c] = 1 / sqrt(mean R'^2 + eps), and
// xn = R' * w_norm * rs as f16 (the down mix's input); with w_inj (bf16 rows of D) also inject_out[t][r] = w_inj[r] . xn
// from the same f32 xn while it is in registers (k_hcb_mixinj then needs no second pass over R)
constexpr int HCB_THREADS = 256, HCB_PER = N / HCB_THREADS;
static_assert(N % HCB_THREADS == 0, "stream elements per thread");
__global__ void __launch_bounds__(HCB_THREADS) k_hcb_prep(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj,
                                                          const float* __restrict__ wn, float* __restrict__ rs, __half* __restrict__ xh,
                                                          float eps, const uint16_t* __restrict__ w_inj, float* __restrict__ inject_out) {
    const int t = blockIdx.x, i0 = threadIdx.x;
    __shared__ float sh[32];
    __shared__ float shi[HC][HCB_THREADS / 32];
    float acc[HC] = {};
    for (int c = 0; c < HC; ++c) {
        float v[HCB_PER];
        float ss = 0.f;
        const float g = bo ? 2.0f * pf_sigm(inj[t * HC + c] / (float) HC) : 0.f;
#pragma unroll
        for (int k = 0; k < HCB_PER; ++k) {
            const int i = i0 + k * HCB_THREADS;
            float r = R[(size_t) t * D + c * N + i];
            if (bo) {
                r = fmaf(bo[(size_t) t * N + i], g, r);
                R[(size_t) t * D + c * N + i] = r;
            }
            v[k] = r;
            ss += r * r;
        }
        const float r_s = rsqrtf(pf_block_sum(ss, sh) / (float) N + eps);
        if (i0 == 0) rs[t * HC + c] = r_s;
#pragma unroll
        for (int k = 0; k < HCB_PER; ++k) {
            const int i = i0 + k * HCB_THREADS;
            const float xn = v[k] * wn[c * N + i] * r_s;
            xh[(size_t) t * D + c * N + i] = __float2half(xn);
            if (w_inj)
#pragma unroll
                for (int r = 0; r < HC; ++r) acc[r] = fmaf(__uint_as_float((unsigned) w_inj[(size_t) r * D + c * N + i] << 16), xn, acc[r]);
        }
    }
    if (!w_inj) return;
    const int lane = i0 & 31, warp = i0 >> 5;
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        const float s = pf_wsum(acc[r]);
        if (lane == 0) shi[r][warp] = s;
    }
    __syncthreads();
    if (i0 < HC) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < HCB_THREADS / 32; ++w) s += shi[i0][w];
        inject_out[t * HC + i0] = s;
    }
}
// lo = silu(down / HC) as f16, from C rows of ld floats (LR, or LR + HC with the inject rows after); with inject
// (ld LR + HC) row t's last HC floats go to inject[t] as they are
__global__ void k_hcb_lo(const float* __restrict__ down, int C, int ld, __half* __restrict__ lo, float* __restrict__ inject) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < C * ld; e += gridDim.x * blockDim.x) {
        const int t = e / ld, r = e % ld;
        if (r < LR) lo[(size_t) t * LR + r] = __float2half(pf_silu(down[e] / (float) HC));
        else inject[t * HC + r - LR] = down[e];
    }
}
// per row t: mixed[t][i] = mean_c xn_c[i] * sigmoid(up_c[i]), then (with w_inj: bf16 rows of D) inject[t][r] =
// w_inj[r] . xn[t]: warps 4 r .. 4 r + 3 take a quarter of D each, their sums added in order. xn = R wn rs,
// recomputed with k_hcb_prep's operations (so its values) rather than kept as a copy
constexpr int HCM_THREADS = 512, HCM_WPR = HCM_THREADS / 32 / HC;   // warps per inject row
__global__ void __launch_bounds__(HCM_THREADS) k_hcb_mixinj(const float* __restrict__ R, const float* __restrict__ wn,
                                                            const float* __restrict__ rs, const float* __restrict__ up,
                                                            float* __restrict__ mixed, __half* __restrict__ mixh,
                                                            const uint16_t* __restrict__ w_inj,
                                                            float* __restrict__ inj) {
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* Rt = R + (size_t) t * D;
    float r_s[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) r_s[c] = rs[t * HC + c];
    for (int i = tid; i < N; i += HCM_THREADS) {
        float g[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) g[c] = pf_sigm(up[(size_t) t * D + c * N + i]) * (Rt[c * N + i] * wn[c * N + i] * r_s[c]);
        const float m = (g[0] + g[1] + g[2] + g[3]) / (float) HC;
        mixed[(size_t) t * N + i] = m;
        mixh[(size_t) t * N + i] = __float2half(m);
    }
    if (!w_inj) return;
    __shared__ float part[HC][HCM_WPR];
    const int r = warp / HCM_WPR, q = warp % HCM_WPR;
    constexpr int QLEN = D / HCM_WPR;
    float acc = 0.f;
    for (int i = q * QLEN + lane; i < (q + 1) * QLEN; i += 32)
        acc += __uint_as_float((unsigned) w_inj[(size_t) r * D + i] << 16) * (Rt[i] * wn[i] * r_s[i / N]);
    acc = pf_wsum(acc);
    if (lane == 0) part[r][q] = acc;
    __syncthreads();
    if (tid < HC) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < HCM_WPR; ++k) s += part[tid][k];
        inj[t * HC + tid] = s;
    }
}

// ---------------------------------------------------------------- routing
// row t (a warp): top 10 of the NEXP logits (the lower index on a tie), weights the selected softmax renormalized
__global__ void k_pf_top10(const float* __restrict__ logits, int C, int* __restrict__ topi, float* __restrict__ topw) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= C) return;
    float v[NEXP / 32];
#pragma unroll
    for (int i = 0; i < NEXP / 32; ++i) v[i] = logits[(size_t) t * (NEXP + 1) + lane + 32 * i];
    unsigned taken = 0;
    float top0 = 0.f, z = 0.f, wk = 0.f;
#pragma unroll 1
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = NEXP;
#pragma unroll
        for (int i = 0; i < NEXP / 32; ++i)
            if (!(taken >> i & 1u) && v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
        if (k == 0) top0 = bv;
        const float ek = __expf(bv - top0);
        z += ek;
        if (lane == k) {
            wk = ek;
            topi[t * TOPK + k] = bi;
        }
    }
    if (lane < TOPK) topw[t * TOPK + lane] = wk / z;
}
__global__ void k_pf_count(const int* __restrict__ topi, int P, int* __restrict__ cnt) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < P) atomicAdd(&cnt[topi[p]], 1);
}
// one block of NEXP threads: each expert's first job (ceil(count / PF_JOB) jobs each), the job count
__global__ void k_pf_jobbase(const int* __restrict__ cnt, int* __restrict__ jbase, int* __restrict__ njobs) {
    __shared__ int s[NEXP];
    const int e = threadIdx.x;
    const int nj = (cnt[e] + PF_JOB - 1) / PF_JOB;
    s[e] = nj;
    __syncthreads();
    for (int o = 1; o < NEXP; o <<= 1) {
        const int a = e >= o ? s[e - o] : 0;
        __syncthreads();
        s[e] += a;
        __syncthreads();
    }
    jbase[e] = s[e] - nj;
    if (e == NEXP - 1) njobs[0] = s[e];
}
// pair p into the next slot of its expert's jobs (the order inside an expert does not matter: each pair's row is
// computed on its own)
// in index order, so a pair always lands in the same job: the expert kernel splits the k-range of small jobs, so which
// job a pair's row is in decides its summation order. A block per expert scans the pairs, a ballot prefix sum per pass
constexpr int PF_FILL_THREADS = 256;
__global__ void __launch_bounds__(PF_FILL_THREADS) k_pf_fill(const int* __restrict__ topi, int P, const int* __restrict__ cnt,
                                                             const int* __restrict__ jbase, BigJob* __restrict__ gu, BigJob* __restrict__ dn) {
    const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (cnt[e] == 0) return;
    __shared__ int wsum[PF_FILL_THREADS / 32];
    int base = 0;
    for (int p0 = 0; p0 < P; p0 += PF_FILL_THREADS) {
        const int p = p0 + tid;
        const bool mine = p < P && topi[p] == e;
        const unsigned m = __ballot_sync(0xffffffffu, mine);
        if (lane == 0) wsum[warp] = __popc(m);
        __syncthreads();
        int before = 0, total = 0;
#pragma unroll
        for (int w = 0; w < PF_FILL_THREADS / 32; ++w) {
            before += w < warp ? wsum[w] : 0;
            total += wsum[w];
        }
        if (mine) {
            const int s = base + before + __popc(m & ((1u << lane) - 1u)), j = jbase[e] + s / PF_JOB, k = s % PF_JOB;
            gu[j].y[k] = p / TOPK;
            gu[j].out[k] = p;
            dn[j].y[k] = p;
            dn[j].out[k] = p;
            if (k == 0) {
                gu[j].w = dn[j].w = e;
                gu[j].n = dn[j].n = min(PF_JOB, cnt[e] - (s / PF_JOB) * PF_JOB);
            }
        }
        base += total;
        __syncthreads();
    }
}
// h = silu(gate) * up as f16 (the shared expert's down input)
__global__ void k_pf_swiglu(const float* __restrict__ gu, int ffs, int C, __half* __restrict__ h) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < C * ffs; e += gridDim.x * blockDim.x) {
        const int t = e / ffs, i = e % ffs;
        h[e] = __float2half(pf_silu(gu[(size_t) t * 2 * ffs + i]) * gu[(size_t) t * 2 * ffs + ffs + i]);
    }
}

}  // namespace

// ---------------------------------------------------------------- per-card buffers
// the chunk sums on the copy engines: f16 rows (parts of the chunk's rows, one a card), two sets by the sum's parity,
// a receive slot per reduce hop, flags [2 sets][PF_RING_STEPS] set by the previous card's stream; n*: the next card's;
// plan: this card's steps (pf_ring_plan.hpp)
struct Engine::PfRing {
    __half *send = nullptr, *in[NCARD - 1][2] = {}, *ag[2] = {};
    __half *nin[NCARD - 1][2] = {}, *nag[2] = {};
    unsigned *flags = nullptr, *nflags = nullptr;
    int next_dev = 0;
    std::vector<PfRingOp> plan;
    std::vector<PfRingOp> deal[2];              // the round in its two halves (pf_deal_plan), FNX_PF_HC_ROWS=2
    unsigned *picks[2] = {}, *npicks[2] = {};   // and beside the gathered rows [rows][PICK_W]: what their router picked
};

constexpr int ATT_PIECES_MAX = 8;   // the attention exchange's pieces at most (FNX_PF_ATT_PIECES)
// rows of a card's attention-exchange flags (aflags [row][piece], row k set by card + k + 1): one per other card, with
// a floor of two, so two cards' flag allocation is three cards'. A flag count only: the receive blocks (arecv) and
// every loop over the senders take NCARD - 1
constexpr int ATT_FLAG_ROWS = NCARD - 1 > 2 ? NCARD - 1 : 2;

struct Engine::Pf {
    cublasHandle_t blas = nullptr;
    __half* wh;                       // a dense matrix as f16
    float* widx;                      // the indexer projections as f32 [640][N]
    __half* xh;                       // f16 activations, up to a chunk's rows of D
    float *R, *xf, *rs, *lo32, *up32, *mixed, *bo_a, *bo_f, *inj_a, *inj_f;
    __half* lo16;
    void* xq;                         // mixed as q8_1 (with a twin), for the experts through the decode kernels
    uint16_t* h16;                    // the experts' swiglu rows as f16, for the tensor-core down product
    bool moe_q8 = false;              // FNX_PF_MOE_Q8=1: the experts through the decode kernels' q8_1 arithmetic
    float *logits, *topw, *gu, *part, *shg;
    __half* shh;
    int *topi, *cnt, *jbase, *njobs;
    BigJob *jobs_gu, *jobs_dn;
    SumDirect sums;                   // FNX_PF_SUM: a short chunk's sums straight to every card, their buffers of SUM_PF_ROWS rows
    int sum_calls = 0;                // how many there were: consecutive ones take the two buffer sets in turn
    unsigned* rflags = nullptr;       // FNX_PF_HC_ROWS: [NCARD] that a card's rows of R are here (the pass's end)
    float *qkvz, *ab, *y32;
    float *gdn_xc, *gdn_sq;           // the recurrent core's conv outputs (rows of ch) and output square sums
    float* gdn_ch;                    // its sub-chunks' state-free parts (gdn_prompt_work_floats)
    // the chunk sums on the copy engines (FNX_PF_RING_SM=1: the SM ring instead): f16 rows in parts of the chunk,
    // two sets by the sum's parity; flags [2 sets][PF_RING_STEPS], set by the previous card's stream (seq: the sum's number)
    bool ring_sm = false;
    PfRing ring_ce;                   // the chunk sums on the copy engines
    // FNX_PF_HC_ROWS=3, a pass of two long chunks: the second one's rounds have buffers and flags of their own; and side: a handle on ring_st and room for a card's share of a chunk's
    // rows, for what is done with them there while b.st works on the other chunk. made: the number of the round that brings chunk j's rows, finished, for its next half
    PfRing ring_two;
    std::unique_ptr<Pf> side;
    unsigned made[2] = {};
    int dev = 0;
    unsigned seq = 0;
    // attention partials (attn_prompt's blocks per owner card) and those received from the other cards; each card's
    // receive slots and flags (slot k: from card + k + 1). FNX_PF_ATTN_DEC=1: the decode attention
    bool attn_dec = false;
    // two sets by the chunk's parity: with the overlap a chunk's merge waits until the next chunk's hc read is issued
    // (its exchange meanwhile on the links), so the next chunk's exchange must not land in the same buffers
    float *apart[2] = {}, *arecv[2] = {};
    uint16_t* apack[2] = {};          // FNX_PF_ATT_F16: [NCARD - 1] blocks of them as they travel, for card + 1, card + 2, ...
    unsigned* aflags[2] = {};         // [slot][piece]
    // the exchange in att_pieces pieces of the chunk's rows (FNX_PF_ATT_PIECES): a piece's partials go while the next
    // piece is computed, so only the last one's copy waits; ev_piece: a piece computed, ev_j: a set's sends on st2 done
    int att_pieces = 4;
    cudaEvent_t ev_piece[ATT_PIECES_MAX], ev_j[2];
    unsigned att_seq[2] = {};         // a set's exchange's sequence number
    int att_pend = -1, att_pend_rows = 0;   // the chunk whose merge waits (-1: none), its rows
    float* parecv[2][NCARD];
    unsigned* paflags[2][NCARD];
    int pdev[NCARD];
    uint16_t* sel = nullptr;          // FNX_QSA_SPLIT: every row's blocks, by their numbers (qsa_select_rows), and [NCARD] that a card's rows of them are here
    unsigned* sel_flags = nullptr;
    float *qg, *k, *v, *att, *yidx, *qidx;
    int *cells, *ncells;
    float* scores;                    // QSA scores of a group's rows
    int qsa_pf_rows = 256;            // a group's rows for QSA's block selection (FNX_PF_QSA_ROWS, a multiple of MAXT)
    float *ple_emb, *ple_key, *ple_val, *ple_tmp;
    int* ctl;                         // [1 + chunk rows / MAXT][2]: the chunk's (position, tag), then each group's
    Ring ring;
    bool f16acc = false;
    // a pass's chunks: what a chunk carries from one layer, or one half, to the next (R, ctl, bo_f, inj_f, bo_a, inj_a
    // above point at the chunk's while it runs; [0] are those)
    int pass = 1;                     // chunks per pass: FNX_PF_PASS (default 2; 4 with an ExpertCache)
    float *Rk[Engine::PF_PASS], *bofk[Engine::PF_PASS], *injfk[Engine::PF_PASS], *boak[Engine::PF_PASS],
        *injak[Engine::PF_PASS];
    int* ctlk[Engine::PF_PASS];
    // FNX_PF_OVERLAP (default on): each chunk's sums go round the ring on ring_st while the next chunk of the pass computes;
    // ev_go: a half's output ready for its sum, ev_ra / ev_rf: its attention / FFN sum done
    bool overlap = false;
    cudaStream_t ring_st = nullptr;
    cudaEvent_t ev_go[Engine::PF_PASS], ev_ra[Engine::PF_PASS], ev_rf[Engine::PF_PASS];
    // with an ExpertCache: a pass's expert tables (device, [NL][NEXP]; pinned copies to build them in) and the copies
    // into stage[l & 1] (on cs) of layer l's experts not in a slot, as many as fit; the rest are read in place
    char* stage[2] = {};
    size_t stage_bytes = 0;
    size_t alloc_bytes = 0;           // what the prompt path holds on this card (palloc's tally; the stages added later)
    int stage_rows = 0;               // FNX_PF_STAGE_ROWS (default 2048): shorter reads take the experts in place
    const char **ep_gu = nullptr, **ep_dn = nullptr, **ep_hgu = nullptr, **ep_hdn = nullptr;
    int* slot_h = nullptr;            // pinned: the ExpertCache's slot_of at the pass's start
    struct Copy {
        const char* src;
        char* dst;
        size_t n;
    };
    std::vector<Copy> copies[NL];
    size_t staged = 0, in_place = 0;  // the pass's expert bytes copied in, and left in RAM
    cudaStream_t cs = nullptr;
    cudaEvent_t ev_ready[2], ev_done[2];   // stage[k] filled; its layer's experts done with
};

namespace {
// out[t * ldo + r] = W[r] . X[t] for t < C: W f16 [rows][cols], X f16 [C][cols]
void pf_gemm(Engine::Pf& p, const __half* W, int rows, int cols, const __half* X, int C, float* out, int ldo, cudaStream_t s) {
    if (std::getenv("FNX_PF_GEMM_LOG")) {   // each shape once (for tools/gemm_bench.cu)
        static std::set<std::tuple<int, int, int, int>> seen;
        if (seen.insert({rows, cols, C, ldo}).second) std::fprintf(stderr, "pf_gemm: rows %d cols %d C %d ldo %d\n", rows, cols, C, ldo);
    }
    if (p.f16acc) {
        // f16 accumulation and output (llama.cpp's COMPUTE_16F on a V100), then to f32
        const __half one = __float2half(1.0f), zero = __float2half(0.0f);
        __half* tmp = reinterpret_cast<__half*>(p.up32);   // up32 is free outside the hc read
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, CUDA_R_16F, cols, X, CUDA_R_16F, cols, &zero, tmp,
                         CUDA_R_16F, rows, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm f16");
        k_f16_f32<<<grid_for((size_t) rows * C), 256, 0, s>>>(tmp, C, rows, out, ldo);
    } else {
        const float one = 1.0f, zero = 0.0f;
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, CUDA_R_16F, cols, X, CUDA_R_16F, cols, &zero, out,
                         CUDA_R_32F, ldo, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm");
    }
}
// Q6_K rows (cols values a row, 210-byte blocks of 256) to f16: d * sc * (q - 32) in f32 (xs_units.hpp), rounded
// once, as ggml's dequantize_q6_K makes each value for the cuBLAS product
static __global__ void k_q6k_f16(const uint8_t* __restrict__ w, int cols, size_t n, __half* __restrict__ out) {
    const size_t row_bytes = (size_t) cols / 256 * 210;
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) {
        const int k = (int) (e % cols);
        out[e] = __float2half(xs_q6k_value(w + (e / cols) * row_bytes + (size_t) (k / 256) * 210, k % 256));
    }
}
// out = W . xh for a split-layout Q8_0 matrix (dequantized to f16) or an F16 one (a 16-bit GGUF's, read as it is), xh: C
// rows of cols as f16 already in p.xh
void pf_dense_xh(Engine::Pf& p, const DW& dw, int rows, int cols, int C, float* out, int ldo, cudaStream_t s) {
    if (!dw.s.q && dw.type == T_F16) {
        if (dw.n_out != rows || dw.n_in != cols)
            throw std::runtime_error("prefill: an F16 matrix of " + std::to_string(dw.n_out) + " by " + std::to_string(dw.n_in) + " read as " +
                                     std::to_string(rows) + " by " + std::to_string(cols));
        pf_gemm(p, reinterpret_cast<const __half*>(dw.p), rows, cols, p.xh, C, out, ldo, s);
        return;
    }
    if (!dw.s.q && dw.type == T_Q6_K) {   // UD-IQ4_XS's: dequantized to f16 in row slices, as the split Q8_0 below
        if (dw.n_in != cols || dw.n_out < rows || cols % 256 || (size_t) cols > PF_WH || dw.row_bytes != (size_t) cols / 256 * 210)
            throw std::runtime_error("prefill: a Q6_K matrix of " + std::to_string(dw.n_out) + " by " + std::to_string(dw.n_in) + " read as " +
                                     std::to_string(rows) + " by " + std::to_string(cols));
        const int slice = (int) std::min<size_t>(rows, PF_WH / cols / 128 * 128);
        for (int r0 = 0; r0 < rows; r0 += slice) {
            const int nr = std::min(slice, rows - r0);
            k_q6k_f16<<<grid_for((size_t) nr * cols), 256, 0, s>>>((const uint8_t*) dw.p + (size_t) r0 * dw.row_bytes, cols, (size_t) nr * cols, p.wh);
            pf_gemm(p, p.wh, nr, cols, p.xh, C, out + r0, ldo, s);
        }
        return;
    }
    const Q8S& w = dw.s;
    if (!w.q) throw std::runtime_error("prefill: a dense matrix neither in the split Q8_0 layout, Q6_K nor F16");
    if (cols % 32 != 0 || (size_t) cols > PF_WH) throw std::runtime_error("prefill: a dense matrix's rows don't fit the f16 staging");
    // in slices of rows that fit the staging buffer (each slice: its rows of out)
    const int slice = (int) std::min<size_t>(rows, PF_WH / cols / 128 * 128);   // whole 128-row tiles
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int nr = std::min(slice, rows - r0);
        k_q8s_f16<<<grid_for((size_t) nr * cols), 256, 0, s>>>(w.q + (size_t) r0 * cols, w.d + (size_t) r0 * cols / 32, (size_t) nr * cols, p.wh);
        pf_gemm(p, p.wh, nr, cols, p.xh, C, out + r0, ldo, s);
    }
}
// the same from x (f32, C rows of cols), converted into p.xh first
void pf_dense(Engine::Pf& p, const DW& w, int rows, int cols, const float* x, int C, float* out, int ldo, cudaStream_t s) {
    k_f32_f16<<<grid_for((size_t) C * cols), 256, 0, s>>>(x, (size_t) C * cols, p.xh);
    pf_dense_xh(p, w, rows, cols, C, out, ldo, s);
}
// out = W . x, f32 weights [rows][cols] and activations
void pf_sgemm(Engine::Pf& p, const float* W, int rows, int cols, const float* x, int C, float* out, int ldo) {
    const float one = 1.0f, zero = 0.0f;
    ckb(cublasSgemm(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, cols, x, cols, &zero, out, ldo), "sgemm");
}
// out = W . x for a BF16 matrix [rows][cols] on f32 x: its rows to f32 in slices through the f16 staging (as floats),
// each slice an sgemm
void pf_dense_bf16(Engine::Pf& p, const DW& w, const float* x, int C, float* out, int ldo, cudaStream_t s) {
    if (w.type != T_BF16 || !w.p) throw std::runtime_error("prefill: pf_dense_bf16 needs a BF16 matrix");
    const int rows = w.n_out, cols = w.n_in;
    const size_t cap = PF_WH / 2;   // floats the staging holds
    if ((size_t) cols > cap) throw std::runtime_error("prefill: a BF16 matrix's rows don't fit the staging");
    const int slice = (int) std::min<size_t>(rows, cap / cols / 128 * 128);
    float* wf = reinterpret_cast<float*>(p.wh);
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int nr = std::min(slice, rows - r0);
        k_bf16_f32<<<grid_for((size_t) nr * cols), 256, 0, s>>>((const uint16_t*) w.p + (size_t) r0 * cols, (size_t) nr * cols, wf);
        pf_sgemm(p, wf, nr, cols, x, C, out + r0, ldo);
    }
}
// the hyper-connection read for C rows (see hc.cuh for what it computes)
void pf_hc_read(Engine::Pf& p, float* R, const float* bo, const float* inj_prev, const float* w_norm, const Q8S& w_down, const Q8S& w_up,
                const uint16_t* w_inj, bool inj_q8, float eps, float* mixed, float* inject, int C, cudaStream_t s, __half* mixh = nullptr) {
    if (inj_q8 && (w_inj || !inject)) throw std::runtime_error("pf_hc_read: inject rows both in w_down and in w_inj, or nowhere to put them");
    // the inject rows here (bf16 w_inj), or as w_down's last HC rows in its gemm (inj_q8)
    k_hcb_prep<<<C, HCB_THREADS, 0, s>>>(R, bo, inj_prev, w_norm, p.rs, p.xh, eps, w_inj, inject);
    const int rows = inj_q8 ? LR + HC : LR;
    // Q8_0 matrices dequantized to f16 in wh; a 16-bit GGUF's f16 ones read as they are (each matrix by its own type)
    const __half* wd = reinterpret_cast<const __half*>(w_down.h);
    if (!wd) {
        k_q8s_f16<<<grid_for((size_t) rows * D), 256, 0, s>>>(w_down.q, w_down.d, (size_t) rows * D, p.wh);
        wd = p.wh;
    }
    pf_gemm(p, wd, rows, D, p.xh, C, p.lo32, rows, s);
    k_hcb_lo<<<grid_for((size_t) C * rows), 256, 0, s>>>(p.lo32, C, rows, p.lo16, inject);
    const __half* wu = reinterpret_cast<const __half*>(w_up.h);
    if (!wu) {
        k_q8s_f16<<<grid_for((size_t) D * LR), 256, 0, s>>>(w_up.q, w_up.d, (size_t) D * LR, p.wh);
        wu = p.wh;
    }
    if (p.f16acc) {
        // pf_gemm's f16 path stages through up32: here up32 is the result, so stage through xh (free once lo is made)
        const __half one = __float2half(1.0f), zero = __float2half(0.0f);
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, C, LR, &one, wu, CUDA_R_16F, LR, p.lo16, CUDA_R_16F, LR, &zero, p.xh,
                         CUDA_R_16F, D, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm f16 (hc up)");
        k_f16_f32<<<grid_for((size_t) D * C), 256, 0, s>>>(p.xh, C, D, p.up32, D);
    } else {
        const float one = 1.0f, zero = 0.0f;
        ckb(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, D, C, LR, &one, wu, CUDA_R_16F, LR, p.lo16, CUDA_R_16F, LR, &zero, p.up32,
                         CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm (hc up)");
    }
    k_hcb_mixinj<<<C, HCM_THREADS, 0, s>>>(R, w_norm, p.rs, p.up32, mixed, mixh ? mixh : p.xh, nullptr, nullptr);   // prep made the inject rows (and xh is read: it held the down product's input)
    // FNX_PF_HC_CHECK=1 (debugging): the inject rows the way k_hcb_mixinj made them, against prep's
    static const bool check = std::getenv("FNX_PF_HC_CHECK") != nullptr;
    if (check && w_inj) {
        float* ref = nullptr;
        float* scratch = nullptr;
        ckc(cudaMalloc(&ref, (size_t) C * HC * 4), "hc check");
        ckc(cudaMalloc(&scratch, (size_t) C * N * 4 * 2), "hc check");
        k_hcb_mixinj<<<C, HCM_THREADS, 0, s>>>(R, w_norm, p.rs, p.up32, scratch, reinterpret_cast<__half*>(scratch + (size_t) C * N), w_inj, ref);
        std::vector<float> a((size_t) C * HC), b(a.size());
        ckc(cudaMemcpyAsync(a.data(), ref, a.size() * 4, cudaMemcpyDeviceToHost, s), "hc check");
        ckc(cudaMemcpyAsync(b.data(), inject, b.size() * 4, cudaMemcpyDeviceToHost, s), "hc check");
        ckc(cudaStreamSynchronize(s), "hc check");
        double md = 0, mv = 0;
        for (size_t i = 0; i < a.size(); ++i) md = std::max(md, (double) std::fabs(a[i] - b[i])), mv = std::max(mv, (double) std::fabs(a[i]));
        std::fprintf(stderr, "hc check: inject largest difference %.3g of largest value %.3g\n", md, mv);
        cudaFree(ref), cudaFree(scratch);
    }
    ckc(cudaGetLastError(), "hc read");
}

// R = the embedding row in every stream
__global__ void k_pf_streams(const float* __restrict__ emb, float* __restrict__ R, int C) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) C * D; e += (size_t) gridDim.x * blockDim.x)
        R[e] = emb[e / D * N + e % N];
}

// ---- the chunk sum on the copy engines
// this card's addend into x: the routed experts' weighted rows plus the gated shared row (as ring_x makes it)
__global__ void k_pfr_addend(float* __restrict__ x, const float* __restrict__ part, const float* __restrict__ topw,
                             const float* __restrict__ logits, int C) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) C * N; e += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (e / N), i = (int) (e % N);
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) s = fmaf(topw[t * TOPK + k], part[((size_t) t * TOPK + k) * N + i], s);
        x[e] = fmaf(pf_sigm(logits[(size_t) t * (NEXP + 1) + NEXP]), part[((size_t) C * TOPK + t) * N + i], s);
    }
}


// FNX_PF_SUM=N (0, the default: none; to SUM_PF_ROWS): chunks of N rows or fewer cross between the cards in as few steps as
// there are. Their sums go straight to every card, as a window's with FNX_RING_DIRECT (sum_direct.hpp), and not around the ring
// on the copy engines, which waits some 30 us at each of its 2 (n - 1) steps however few the rows and takes the host some
// twenty calls a card; their attention partials go in one piece
int pf_sum_rows() {
    static const int n = [] {
        const long long v = env_int("FNX_PF_SUM", 0);
        if (v < 0 || v > SUM_PF_ROWS) throw std::runtime_error("FNX_PF_SUM: 0 (off) to " + std::to_string(SUM_PF_ROWS) + " rows, got " + std::to_string(v));
        return (int) v;
    }();
    return n;
}
// FNX_PF_EVEN=N, FNX_PF_TAIL=N (0, the default: never): how a prompt is cut into passes (prompt_passes.hpp PassCut)
size_t pf_cut_rows(const char* name) {
    const long long v = env_int(name, 0);
    if (v < 0 || v > 1 << 20) throw std::runtime_error(std::string(name) + ": 0 (never) or a number of rows, got " + std::to_string(v));
    return (size_t) v;
}
size_t pf_even_rows() {
    static const size_t n = pf_cut_rows("FNX_PF_EVEN");
    return n;
}
size_t pf_tail_rows() {
    static const size_t n = pf_cut_rows("FNX_PF_TAIL");
    return n;
}
// FNX_PF_BRIEF=N (0, the default: never; with FNX_PF_SUM): a prompt of N rows or fewer goes in chunks whose sums go straight to every card, a pass each, so that the last
// of two processes reads one while the first reads the next
size_t pf_brief_rows() {
    static const size_t n = [] {
        const size_t v = pf_cut_rows("FNX_PF_BRIEF");
        if (v && pf_sum_rows() < MAXT) throw std::runtime_error("FNX_PF_BRIEF: with FNX_PF_SUM, " + std::to_string(MAXT) + " rows or more");
        return v;
    }();
    return n;
}
// FNX_PF_HC_ROWS=1 (0, the default; with FNX_PF_SUM): the hyper-connection reads and the router of a chunk whose sums go straight to every card, its rows dealt out between the
// cards. Every card did them for all rows, the same work as many times as there are cards: a quarter of a short read's kernels on four. A sum's first hop brings each card
// the sum of its own rows alone (rows_reduce), and its second, behind the read, brings everybody the rows made of them (rows_gather). As fp16, which is what the matrices
// take them as; the recurrent layers' decay and the indexer, whose products are fp32, take the same rounded rows. From the layer behind the PLE block on, which goes row by row.
// 2: a longer chunk's rows too, where it is a pass alone; its two hops are the two halves of the ring's round (pf_ring_half). 3: also those of two long chunks in a pass, and all that
// lies between two halves of a layer for a row alone then runs beside the other chunk's matrices (Engine::prefill_pass, behind)
int pf_hc_rows() {
    static const int how = [] {
        const long long v = env_int("FNX_PF_HC_ROWS", 0);
        if (v < 0 || v > 3) throw std::runtime_error("FNX_PF_HC_ROWS: 0 to 3, got " + std::to_string(v));
        if (v && pf_sum_rows() < std::max(MAXT, NCARD)) throw std::runtime_error("FNX_PF_HC_ROWS: with FNX_PF_SUM, " + std::to_string(std::max(MAXT, NCARD)) + " rows or more");
        return (int) v;
    }();
    return how;
}
// FNX_PF_ROWS_Q8=1 (0, the default; with FNX_PF_HC_ROWS=2 or 3): those finished rows go round as 8-bit blocks of 32 values and a scale each, as a window's rows go into its matrices
// (block_q8_1), and not as fp16: 53% of the bytes. A row: its N values, then its scales
bool pf_rows_q8() {
    static const bool on = [] {
        const long long v = env_int("FNX_PF_ROWS_Q8", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_PF_ROWS_Q8: 0 or 1, got " + std::to_string(v));
        if (v && pf_hc_rows() < 2) throw std::runtime_error("FNX_PF_ROWS_Q8: with FNX_PF_HC_ROWS=2 or 3");
        return v == 1;
    }();
    return on;
}
// the sum of x (C rows of N) over the cards on card g, one way round (each card's link is busy both ways already: it
// sends to g + 1 while it takes from g - 1; measured, the other direction at once halves both)
void pf_ring(Engine::Pf& p, int g, float* x, int C, const RingMoe* m, unsigned* err, cudaStream_t s) {
    if (C <= pf_sum_rows()) return sum_direct(p.sums, x, C, p.sum_calls++ & 1, s, m ? *m : RingMoe{});
    const unsigned seq = ++p.seq;
    if (m) k_pfr_addend<<<grid_for((size_t) C * N), 256, 0, s>>>(x, m->part, m->topw, m->logits, C);
    pf_ring_run(p.ring_ce, p.dev, g, x, C, seq, err, s);
    ckc(cudaGetLastError(), "ring");
}

// FNX_PF_ATT_F16=1 (0, the default): those partials travel as fp16 (attn_prompt_pack), half the bytes
bool pf_att_f16() {
    static const bool on = [] {
        const long long v = env_int("FNX_PF_ATT_F16", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_PF_ATT_F16: 0 or 1, got " + std::to_string(v));
        return v == 1;
    }();
    return on;
}
// how this process cuts a prompt, in chunks of so many rows and passes of so many chunks. staged: with experts in RAM that each pass brings in again, so none is made shorter than it must be
PassCut pf_cut(int chunk, int per_pass, bool ramp, bool staged) {
    PassCut cut;
    cut.chunk = (size_t) chunk, cut.per_pass = per_pass, cut.ramp = ramp, cut.group = MAXT, cut.even = pf_even_rows();
    if (remote_next() && !staged) cut.tail = pf_tail_rows();
    if (!staged) cut.brief = pf_brief_rows(), cut.small = (size_t) pf_sum_rows();
    return cut;
}
// a setting that can change nothing here is a mistake, and ends the start. (The last of two processes takes the first one's cuts, whatever its own settings say.)
void pf_check_settings(const Engine::Pf& p, int chunk, int per_pass, bool ramp) {
    if (pf_sum_rows() && p.ring_sm) throw std::runtime_error("FNX_PF_SUM: not with FNX_PF_RING_SM=1, which has every chunk's sums on its own ring");
    if (pf_hc_rows() && p.moe_q8) throw std::runtime_error("FNX_PF_HC_ROWS: not with FNX_PF_MOE_Q8=1, for which every card makes every row");
    if (pf_att_f16() && p.attn_dec) throw std::runtime_error("FNX_PF_ATT_F16: not with FNX_PF_ATTN_DEC=1, whose cards tell each other nothing of that kind");
    for (const auto& [name, on] : {std::pair("FNX_PF_RING_FIRST=1", env_flag("FNX_PF_RING_FIRST")), std::pair("FNX_PF_HC_ROWS=3", pf_hc_rows() > 2)})
        if (on && (!p.overlap || per_pass < 2)) throw std::runtime_error(std::string(name) + ": with two chunks a pass whose sums cross beside each other (FNX_PF_PASS of 2 or more, not FNX_PF_OVERLAP=0)");
    if (pf_hc_rows() > 2 && per_pass > 2) std::fprintf(stderr, "fnx: FNX_PF_HC_ROWS=3 deals out the rows of passes of one and two chunks; those of more (FNX_PF_PASS=%d) go as without\n", per_pass);
    if (pf_tail_rows() && !procs()) throw std::runtime_error("FNX_PF_TAIL: with two processes only (FNX_LAYERS)");
    if (remote_prev()) return;
    const PassCut cut = pf_cut(chunk, per_pass, ramp, false);
    const auto acts = [&](const char* name, size_t PassCut::*of) {
        if (cut.*of && !cuts_otherwise(cut, of))
            throw std::runtime_error(std::string(name) + "=" + std::to_string(cut.*of) + ": no prompt is cut otherwise for it here, in passes of " + std::to_string(per_pass) + " chunks of " + std::to_string(chunk) +
                                     " rows (FNX_PF_PASS, FNX_PF_ROWS)");
    };
    acts("FNX_PF_EVEN", &PassCut::even), acts("FNX_PF_TAIL", &PassCut::tail), acts("FNX_PF_BRIEF", &PassCut::brief);
}
// the attention partials to their heads' cards: block k of apart to card k (into its slot for this card), then wait
// for the other cards' blocks of this card's heads. One receive set: a card's next exchange comes after a chunk sum that
// needs every card past its merge
// rows [r0, r0 + nr) of the partials to their heads' cards (piece i of the exchange, flag [slot][i] there)
void pf_attn_send(Engine::Pf& p, int set, int g, int C, int r0, int nr, int i, unsigned seq, cudaStream_t s) {
    const size_t blk = attn_prompt_block_floats(C), off = attn_prompt_block_floats(r0), blk16 = attn_prompt_packed_halves(C), off16 = attn_prompt_packed_halves(r0);
    for (int d = 1; d < NCARD; ++d) {
        const int k = (g + d) % NCARD, slot = (g - k + NCARD) % NCARD - 1;
        if (pf_att_f16())
            ckc(cudaMemcpyPeerAsync((uint16_t*) p.parecv[set][k] + slot * blk16 + off16, p.pdev[k], p.apack[set] + (size_t) (d - 1) * blk16 + off16, p.dev,
                                    attn_prompt_packed_halves(nr) * sizeof(uint16_t), s), "attn copy");
        else
            ckc(cudaMemcpyPeerAsync(p.parecv[set][k] + slot * blk + off, p.pdev[k], p.apart[set] + k * blk + off, p.dev,
                                    attn_prompt_block_floats(nr) * sizeof(float), s), "attn copy");
        cud(cuStreamWriteValue32((CUstream) s, (CUdeviceptr) (p.paflags[set][k] + slot * ATT_PIECES_MAX + i), seq, 0), "attn flag");
    }
}

// the pieces a chunk's exchange goes in: both ends of it must take the same
int att_pieces(const Engine::Pf& p, int C) { return C <= pf_sum_rows() ? 1 : p.att_pieces; }
// with the overlap a chunk's exchange is merged once the next chunk is on its way (finish_att), but not a short one's
bool att_later(const Engine::Pf& p, int C) { return p.overlap && !p.attn_dec && C > pf_sum_rows(); }

// a prompt chunk's attention and the sends of its exchange (buffer set `set`): each piece of the rows' partials goes to
// its heads' cards (on st2) while the next piece is computed
void pf_attn_start(Engine::Pf& p, CardBuf& b, uint16_t* kc, uint16_t* vc, int g, int C, int set, cudaStream_t s) {
    const unsigned seq = p.att_seq[set] = ++p.seq;
    const int n = att_pieces(p, C);
    for (int i = 0; i < n; ++i) {
        const int r0 = (int) ((long) C * i / n), r1 = (int) ((long) C * (i + 1) / n);
        attn_prompt(p.qg, kc, vc, b.pg, p.ctl, p.cells, p.ncells, g, C, r0, r1 - r0, p.apart[set], s);
        for (int d = 1; d < NCARD && pf_att_f16(); ++d)
            attn_prompt_pack(p.apart[set] + (size_t) ((g + d) % NCARD) * attn_prompt_block_floats(C) + attn_prompt_block_floats(r0),
                             p.apack[set] + (size_t) (d - 1) * attn_prompt_packed_halves(C) + attn_prompt_packed_halves(r0), r1 - r0, s);
        ckc(cudaEventRecord(p.ev_piece[i], s), "attn event");
        ckc(cudaStreamWaitEvent(b.st2, p.ev_piece[i], 0), "attn wait piece");
        pf_attn_send(p, set, g, C, r0, r1 - r0, i, seq, b.st2);
    }
    ckc(cudaEventRecord(p.ev_j[set], b.st2), "attn event");
}
// its merge into att once the other cards' pieces are here and this card's sends are done; qg must still be the
// chunk's (the merge reads its gates)
void pf_attn_finish(Engine::Pf& p, int g, int C, int set, cudaStream_t s) {
    for (int slot = 0; slot < NCARD - 1; ++slot)
        for (int i = 0; i < att_pieces(p, C); ++i)
            cud(cuStreamWaitValue32((CUstream) s, (CUdeviceptr) (p.aflags[set] + slot * ATT_PIECES_MAX + i), p.att_seq[set],
                                    CU_STREAM_WAIT_VALUE_GEQ),
                "attn wait");
    ckc(cudaStreamWaitEvent(s, p.ev_j[set], 0), "attn join");
    attn_prompt_merge(p.apart[set] + (size_t) g * attn_prompt_block_floats(C), p.arecv[set], p.qg, p.att, C, g, s, pf_att_f16());
}
}  // namespace

void Engine::pf_clear_ring(int c) {
    const Pf& p = *pf_[(size_t) c];
    if (p.sums.in) sum_direct_clear(p.sums);
    if (!p.ring_sm) return;   // the decode ring's buffers otherwise
    ckc(cudaMemset(p.ring.in, 0, ring_in_words(pf_c_) * sizeof(unsigned long long)), "prompt ring clear");
    ckc(cudaMemset(p.ring.ag, 0, ring_ag_words(pf_c_) * sizeof(unsigned long long)), "prompt ring clear");
    ckc(cudaMemset(p.ring.flags, 0, ring_flag_words() * sizeof(unsigned)), "prompt ring clear");
}

void Engine::pf_seq_reset(unsigned start) {
    // Quiesce all streams on all local cards before touching any flags. Both
    // ring_st and the attention copy stream can write into another card's flags.
    for (CardBuf* b : cb_) { ckc(cudaSetDevice(b->dev), "set"); ckc(cudaDeviceSynchronize(), "prompt sequence reset sync"); }
    for (int c = 0; c < NCARD; ++c) {
        Pf& p = *pf_[(size_t) c];
        if (p.att_pend >= 0) throw std::runtime_error("prefill: sequence numbers restarted with an attention merge pending");
        ckc(cudaSetDevice(p.dev), "set");
        pf_seed_flags(start, {{p.ring_ce.flags, 2 * PF_RING_STEPS}, {p.ring_two.flags, 2 * PF_RING_STEPS}, {p.aflags[0], ATT_FLAG_ROWS * ATT_PIECES_MAX},
                              {p.aflags[1], ATT_FLAG_ROWS * ATT_PIECES_MAX}, {p.rflags, NCARD}, {p.sel_flags, NCARD}},
                      [](unsigned* dst, unsigned value, size_t words) { cud(cuMemsetD32((CUdeviceptr) dst, value, words), "prompt sequence flags"); });
        p.seq = p.att_seq[0] = p.att_seq[1] = start;
        p.made[0] = p.made[1] = 0;
    }
    for (CardBuf* b : cb_) { ckc(cudaSetDevice(b->dev), "set"); ckc(cudaDeviceSynchronize(), "prompt sequence reset sync"); }
}

void Engine::prefill_alloc() {
    if (!pf_.empty()) throw std::runtime_error("prefill_alloc: the prompt path's buffers exist already");
    pf_even_rows(), pf_tail_rows(), pf_brief_rows(), (void) pf_rows_q8();   // a wrong value ends the start, not the first prompt
    pf_.resize(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        ckc(cudaSetDevice(b.dev), "set");
        size_t free0 = 0, tot0 = 0;
        ckc(cudaMemGetInfo(&free0, &tot0), "mem info");
        pf_card_bytes = 0;
        Pf* p = new Pf;
        ckb(cublasCreate(&p->blas), "create");
        {
            const int d = current_card();
            cublasHandle_t h = p->blas;
            own([d, h] { cudaSetDevice(d); cublasDestroy(h); });
            own([p] { delete p; });
        }
        ckb(cublasSetStream(p->blas, b.st), "stream");
        ckb(cublasSetMathMode(p->blas, CUBLAS_TENSOR_OP_MATH), "math mode");
        p->f16acc = env_flag("FNX_PF_F16ACC");
        const int ffs = w.ff1 - w.ff0, rs_qkvz = w.conv_ch() + w.nv() * HS;
        // the borrowed block (the recurrent snapshots): the phase region, then whole-chunk scratch; the rest on its own
        Arena big{(char*) b.snap_block, b.snap_block_bytes};
        // one region for the buffers of each phase of a layer: they never live at once (the FFN half's are read last
        // by the chunk sum's addend, on the stream before the next half starts)
        auto ffn_set = [&](Arena& a) {
            p->gu = a.take<float>((size_t) pf_c_ * TOPK * 2 * ffs);
            p->part = a.take<float>((size_t) (pf_c_ * TOPK + pf_c_) * N);
            p->shg = a.take<float>((size_t) pf_c_ * 2 * ffs);
            p->shh = a.take<__half>((size_t) pf_c_ * ffs);
            p->h16 = a.take<uint16_t>((size_t) pf_c_ * TOPK * ffs);
        };
        auto attn_set = [&](Arena& a) {
            p->qg = a.take<float>((size_t) pf_c_ * NQH * 2 * HD);
            p->k = a.take<float>((size_t) pf_c_ * NKVH * HD);
            p->v = a.take<float>((size_t) pf_c_ * NKVH * HD);
            p->att = a.take<float>((size_t) pf_c_ * w.nq * HD);
            p->yidx = a.take<float>((size_t) pf_c_ * qsa_rows());
            p->qidx = a.take<float>((size_t) pf_c_ * 512);
            p->cells = a.take<int>((size_t) pf_c_ * qsa_maxsel());
            p->ncells = a.take<int>(pf_c_);
            if (const char* qr = std::getenv("FNX_PF_QSA_ROWS")) {
                char* end = nullptr;
                const long v = std::strtol(qr, &end, 10);
                if (end == qr || *end || v < MAXT || v % MAXT)
                    throw std::runtime_error("FNX_PF_QSA_ROWS: a positive multiple of " + std::to_string(MAXT) + ", not '" + qr + "'");
                p->qsa_pf_rows = (int) v;
            }
            p->scores = a.take<float>((size_t) std::max(attn_rows(), p->qsa_pf_rows) * (max_ctx_ / 4));
            p->apart[0] = a.take<float>(NCARD * attn_prompt_block_floats(pf_c_));
        };
        auto rec_set = [&](Arena& a) {
            p->qkvz = a.take<float>((size_t) pf_c_ * rs_qkvz);
            p->ab = a.take<float>((size_t) pf_c_ * 2 * w.nv());
            p->y32 = a.take<float>((size_t) pf_c_ * w.nv() * HS);
            p->gdn_xc = a.take<float>((size_t) pf_c_ * w.conv_ch());
            p->gdn_sq = a.take<float>((size_t) pf_c_ * w.nv() * 4);
            p->gdn_ch = a.take<float>(gdn_prompt_work_floats(pf_c_, w.nv()));
        };
        auto ple_set = [&](Arena& a) {
            p->ple_key = a.take<float>((size_t) pf_c_ * D);
            p->ple_val = a.take<float>((size_t) pf_c_ * N);
            p->ple_tmp = a.take<float>((size_t) 2 * MAXT * D);
        };
        size_t phase = 0;
        {
            Arena dry{nullptr, SIZE_MAX};
            ffn_set(dry), phase = std::max(phase, dry.off), dry.off = 0;
            attn_set(dry), phase = std::max(phase, dry.off), dry.off = 0;
            rec_set(dry), phase = std::max(phase, dry.off), dry.off = 0;
            ple_set(dry), phase = std::max(phase, dry.off);
        }
        char* region = big.fits(phase) ? big.take<char>(phase) : palloc<char>(phase);
        for (auto set : {0, 1, 2, 3}) {
            Arena a{region, phase};
            if (set == 0) ffn_set(a);
            else if (set == 1) attn_set(a);
            else if (set == 2) rec_set(a);
            else ple_set(a);
        }
        auto from_big = [&](size_t floats) { return big.fits(floats * sizeof(float)) ? big.take<float>(floats) : palloc<float>(floats); };
        p->up32 = from_big(std::max<size_t>((size_t) pf_c_ * D, (size_t) pf_c_ * NQH * 2 * HD / 2 + 16));
        p->xf = from_big((size_t) pf_c_ * D);
        p->bo_a = from_big((size_t) pf_c_ * N);
        p->widx = from_big((size_t) qsa_rows() * N);
        p->wh = palloc<__half>(PF_WH);
        p->xh = palloc<__half>((size_t) pf_c_ * D);
        p->R = palloc<float>((size_t) pf_c_ * D);
        p->rs = palloc<float>((size_t) pf_c_ * HC);
        p->lo32 = palloc<float>((size_t) pf_c_ * (LR + HC));   // with the inject rows (pf_hc_read, inj_q8)
        p->lo16 = palloc<__half>((size_t) pf_c_ * LR);
        p->mixed = palloc<float>((size_t) pf_c_ * N);
        p->bo_f = palloc<float>((size_t) pf_c_ * N);
        p->inj_a = palloc<float>((size_t) pf_c_ * HC);
        p->inj_f = palloc<float>((size_t) pf_c_ * HC);
        p->moe_q8 = env_flag("FNX_PF_MOE_Q8");
        if (p->moe_q8) {
            p->xq = palloc<uint8_t>((size_t) pf_c_ * q8_1_bytes(N));
            q8_twin(p->xq, (size_t) pf_c_ * q8_1_bytes(N), palloc<int8_t>((size_t) pf_c_ * N), palloc<float>((size_t) pf_c_ * N / 32));
            const void* q = p->xq;
            own([q] { q8_untwin(q); });
        }
        p->logits = palloc<float>((size_t) pf_c_ * (NEXP + 1));
        p->topw = palloc<float>((size_t) pf_c_ * TOPK);
        p->topi = palloc<int>((size_t) pf_c_ * TOPK);
        if (qsa_split(std::min(max_ctx_, QSA_SPLIT_END))) p->sel = palloc<uint16_t>(qsa_sel_words(pf_c_)), p->sel_flags = palloc<unsigned>(NCARD);
        p->cnt = palloc<int>(NEXP);
        p->jbase = palloc<int>(NEXP);
        p->njobs = palloc<int>(2);
        p->jobs_gu = palloc<BigJob>(pf_jobs_);
        p->jobs_dn = palloc<BigJob>(pf_jobs_);
        if (pf_sum_rows()) {
            p->sums.card = c, p->sums.rows = SUM_PF_ROWS, p->sums.err = b.ring.err;
            p->sums.in = palloc<unsigned long long>(sum_direct_in_words(SUM_PF_ROWS));
            p->sums.ag = palloc<unsigned long long>(sum_direct_ag_words(SUM_PF_ROWS));
            if (pf_hc_rows()) p->sums.pick = palloc<unsigned long long>(rows_pick_words(SUM_PF_ROWS)), p->rflags = palloc<unsigned>(NCARD);
            sum_direct_clear(p->sums);
            ckc(cudaStreamSynchronize(0), "prompt sums");   // on the default stream, which the chunk's does not wait for
        }
        p->ple_emb = palloc<float>((size_t) pf_c_ * N);
        p->ctl = palloc<int>((size_t) (1 + (pf_c_ / MAXT)) * 2);
        p->ring_sm = env_flag("FNX_PF_RING_SM");
        if (p->ring_sm && b.ring.f32)
            throw std::runtime_error("FNX_PF_RING_SM: the SM ring carries fp16 only, and FNX_RING_F32=1 makes the ring fp32");
        p->ring = b.ring;
        if (p->ring_sm) {   // ~140 MB a card at 1,024 rows a chunk
            p->ring.rows = pf_c_;
            p->ring.in = palloc<unsigned long long>(ring_in_words(pf_c_));
            p->ring.ag = palloc<unsigned long long>(ring_ag_words(pf_c_));
            p->ring.flags = palloc<unsigned>(ring_flag_words());
        }
        for (PfRing* at : {&p->ring_ce, &p->ring_two}) {
            if (at == &p->ring_two && pf_hc_rows() < 3) continue;
            PfRing& r = *at;
            const size_t share = pf_ring_share_rows(pf_c_) * N;   // a card's share of the rows
            r.send = palloc<__half>(share);
            for (int k = 0; k < 2; ++k) {
                for (int h = 0; h < NCARD - 1; ++h) r.in[h][k] = palloc<__half>(share);   // a slot per reduce hop
                r.ag[k] = palloc<__half>((size_t) pf_c_ * N);
                if (pf_hc_rows() > 1) r.picks[k] = palloc<unsigned>((size_t) pf_c_ * PICK_W);
            }
            r.flags = palloc<unsigned>(2 * PF_RING_STEPS);
        }
        p->dev = b.dev;
        p->attn_dec = env_flag("FNX_PF_ATTN_DEC");
        if (p->attn_dec && qsa_split_on()) throw std::runtime_error("FNX_QSA_SPLIT: not with FNX_PF_ATTN_DEC=1, whose attention takes the blocks as every card picks them");
        p->apart[1] = palloc<float>(NCARD * attn_prompt_block_floats(pf_c_));   // set 0 is in the attention phase's region
        for (int s = 0; s < 2; ++s) {
            p->arecv[s] = pf_att_f16() ? (float*) palloc<uint16_t>((NCARD - 1) * attn_prompt_packed_halves(pf_c_)) : palloc<float>((NCARD - 1) * attn_prompt_block_floats(pf_c_));
            if (pf_att_f16()) p->apack[s] = palloc<uint16_t>((NCARD - 1) * attn_prompt_packed_halves(pf_c_));
            p->aflags[s] = palloc<unsigned>(ATT_FLAG_ROWS * ATT_PIECES_MAX);   // [slot][piece]
        }
        if (const char* ap = std::getenv("FNX_PF_ATT_PIECES")) {
            char* end = nullptr;
            const long v = std::strtol(ap, &end, 10);
            if (end == ap || *end || v < 1 || v > ATT_PIECES_MAX)
                throw std::runtime_error("FNX_PF_ATT_PIECES: 1 to " + std::to_string(ATT_PIECES_MAX) + ", not '" + ap + "'");
            p->att_pieces = (int) v;
        }
        for (cudaEvent_t& e : p->ev_piece) {
            ckc(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
            own_event(e);
        }
        for (cudaEvent_t& e : p->ev_j) {
            ckc(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
            own_event(e);
        }
        p->Rk[0] = p->R, p->bofk[0] = p->bo_f, p->injfk[0] = p->inj_f, p->ctlk[0] = p->ctl, p->boak[0] = p->bo_a,
        p->injak[0] = p->inj_a;
        {
            const long long pass = env_int("FNX_PF_PASS", w.ec.n_slots ? 4 : 2);   // with an ExpertCache, staging amortizes over more
            if (pass < 1 || pass > PF_PASS) throw std::runtime_error("FNX_PF_PASS: 1 to " + std::to_string(PF_PASS) + ", got " + std::to_string(pass));
            p->pass = (int) pass;
            for (int k = 1; k < p->pass; ++k) {
                p->Rk[k] = palloc<float>((size_t) pf_c_ * D);
                p->bofk[k] = palloc<float>((size_t) pf_c_ * N);
                p->injfk[k] = palloc<float>((size_t) pf_c_ * HC);
                p->ctlk[k] = palloc<int>((size_t) (1 + (pf_c_ / MAXT)) * 2);
                p->boak[k] = palloc<float>((size_t) pf_c_ * N);
                p->injak[k] = palloc<float>((size_t) pf_c_ * HC);
            }
            p->overlap = !p->ring_sm && env_int("FNX_PF_OVERLAP", 1) != 0;
            if (p->overlap) {
                // FNX_PF_RING_FIRST=1 (0, the default): the ring's stream has the highest priority. Its small kernels (a part packed, added to) run beside the other chunk's large
                // ones, and a card hands out all of a running kernel's blocks before it looks at another stream's kernel, unless that one has priority
                const long long first = env_int("FNX_PF_RING_FIRST", 0);
                if (first != 0 && first != 1) throw std::runtime_error("FNX_PF_RING_FIRST: 0 or 1, got " + std::to_string(first));
                int least = 0, greatest = 0;
                if (first || pf_hc_rows() > 2) ckc(cudaDeviceGetStreamPriorityRange(&least, &greatest), "stream priorities");
                ckc(cudaStreamCreateWithPriority(&p->ring_st, cudaStreamNonBlocking, greatest), "ring stream");
                own_stream(p->ring_st);
                if (pf_hc_rows() > 2) {
                    p->side = std::make_unique<Pf>();
                    Pf& q = *p->side;
                    const size_t share = pf_ring_share_rows(pf_c_);
                    ckb(cublasCreate(&q.blas), "create");
                    own([d = current_card(), h = q.blas] { cudaSetDevice(d); cublasDestroy(h); });
                    ckb(cublasSetStream(q.blas, p->ring_st), "stream");
                    ckb(cublasSetMathMode(q.blas, CUBLAS_TENSOR_OP_MATH), "math mode");
                    q.f16acc = p->f16acc;
                    q.wh = palloc<__half>((size_t) (LR + HC) * D), q.xh = palloc<__half>(share * D), q.rs = palloc<float>(share * HC);
                    q.lo32 = palloc<float>(share * (LR + HC)), q.lo16 = palloc<__half>(share * LR), q.up32 = palloc<float>(share * D);
                    q.mixed = palloc<float>(share * N), q.logits = palloc<float>(share * (NEXP + 1)), q.topw = palloc<float>(share * TOPK), q.topi = palloc<int>(share * TOPK);
                }
                for (int k = 0; k < PF_PASS; ++k)
                    for (cudaEvent_t* e : {&p->ev_go[k], &p->ev_ra[k], &p->ev_rf[k]}) {
                        ckc(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
                        own_event(*e);
                    }
            }
        }
        if (w.ec.n_slots) {   // the stages themselves: prefill_stages, once the experts' places are final
            const long long stage_rows = env_int("FNX_PF_STAGE_ROWS", 2048);
            if (stage_rows < 0 || stage_rows > INT32_MAX)
                throw std::runtime_error("FNX_PF_STAGE_ROWS: want tokens >= 0, got " + std::to_string(stage_rows));
            p->stage_rows = (int) stage_rows;
            p->ep_gu = (const char**) palloc<char*>((size_t) NL * NEXP);
            p->ep_dn = (const char**) palloc<char*>((size_t) NL * NEXP);
            ckc(cudaMallocHost(&p->ep_hgu, (size_t) NL * NEXP * sizeof(char*)), "pinned tables");
            own_pinned(p->ep_hgu);
            ckc(cudaMallocHost(&p->ep_hdn, (size_t) NL * NEXP * sizeof(char*)), "pinned tables");
            own_pinned(p->ep_hdn);
            ckc(cudaMallocHost(&p->slot_h, (size_t) NL * NEXP * sizeof(int)), "pinned slots");
            own_pinned(p->slot_h);
            ckc(cudaStreamCreateWithFlags(&p->cs, cudaStreamNonBlocking), "copy stream");
            own_stream(p->cs);
            for (int k = 0; k < 2; ++k)
                for (cudaEvent_t* e : {&p->ev_ready[k], &p->ev_done[k]}) {
                    ckc(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
                    own_event(*e);
                }
        }
        p->alloc_bytes = pf_card_bytes;
        pf_[c] = p;
        if (env_flag("FNX_PF_TIMING"))
            std::fprintf(stderr, "prefill buffers on card %d: %zu MiB (%zu MiB free before)\n", c, pf_card_bytes >> 20, free0 >> 20);
    }
    for (int c = 0; c < NCARD; ++c)
        for (int k = 0; k < NCARD; ++k) {
            for (int s = 0; s < 2; ++s) {
                pf_[c]->parecv[s][k] = pf_[k]->arecv[s];
                pf_[c]->paflags[s][k] = pf_[k]->aflags[s];
            }
            pf_[c]->pdev[k] = pf_[k]->dev;
            pf_[c]->sums.peer_in[k] = pf_[k]->sums.in, pf_[c]->sums.peer_ag[k] = pf_[k]->sums.ag, pf_[c]->sums.peer_pick[k] = pf_[k]->sums.pick;
        }
    for (int c = 0; c < NCARD; ++c) {
        Pf& p = *pf_[c];
        const Pf& n = *pf_[(c + 1) % NCARD];
        p.ring.next_in = n.ring.in;
        p.ring.next_ag = n.ring.ag;
        p.ring.next_flags = n.ring.flags;
        for (PfRing Pf::* const which : {&Pf::ring_ce, &Pf::ring_two}) {
            PfRing& r = p.*which;
            if (!r.flags) continue;
            const PfRing& next = n.*which;
            for (int k = 0; k < 2; ++k) {
                for (int h = 0; h < NCARD - 1; ++h) r.nin[h][k] = next.in[h][k];
                r.nag[k] = next.ag[k], r.npicks[k] = next.picks[k];
            }
            r.nflags = next.flags;
            r.next_dev = n.dev;
            r.plan = pf_ring_plan(NCARD, c);
            r.deal[0] = pf_deal_plan(NCARD, c, false), r.deal[1] = pf_deal_plan(NCARD, c, true);
        }
    }
    ckc(cudaMallocHost(&pf_marks_, (size_t) NCARD * PF_MARK_WORDS * sizeof(unsigned)), "pinned marks");
    own_pinned(pf_marks_);
    std::fill(pf_marks_, pf_marks_ + NCARD * PF_MARK_WORDS, 0u);
    pf_mark_ = 0;
    pf_check_settings(*pf_[0], pf_c_, pf_pass(), m_.ple_rows->mode() == PleRows::Mode::DISK);
    // the first wait must see a flag older than its number
    const long long seq0 = env_int("FNX_PF_SEQ_START", 0);
    if (seq0 < 0 || seq0 > (long long) UINT32_MAX)
        throw std::runtime_error("FNX_PF_SEQ_START: want 0.." + std::to_string(UINT32_MAX) + ", got " + std::to_string(seq0));
    pf_seq_reset((unsigned) seq0);
}

size_t Engine::pf_stage_bytes(int c) const {
    const CardW& w = m_.cards[c];
    if (!w.ec.n_slots) return 0;
    // a stage holds the largest layer's experts not in a slot at the start, FNX_PF_STAGE_MIB at most
    size_t most = 0;
    for (int l = 0; l < NL; ++l) {
        size_t n = 0;
        for (int e = 0; e < NEXP; ++e) n += m_.resident[(size_t) c][(size_t) l][(size_t) e] ? 0 : 1;
        most = std::max(most, n * (w.L[(size_t) l].gu_e_stride + w.L[(size_t) l].down_e_stride));
    }
    const long long stage_mib = env_int("FNX_PF_STAGE_MIB", 384);
    if (stage_mib < 0) throw std::runtime_error("FNX_PF_STAGE_MIB: want MiB >= 0, got " + std::to_string(stage_mib));
    return std::min(most, (size_t) stage_mib << 20);
}

void Engine::prefill_stages() {
    for (int c = 0; c < NCARD; ++c) {
        Pf& p = *pf_[c];
        if (p.stage[0]) throw std::runtime_error("prefill_stages: card " + std::to_string(c) + " has its stages already");
        p.stage_bytes = pf_stage_bytes(c);
        if (!p.stage_bytes) continue;
        ckc(cudaSetDevice(p.dev), "set");
        pf_card_bytes = p.alloc_bytes;   // palloc's out-of-memory message says what this card's prompt path holds
        for (char*& st : p.stage) st = palloc<char>(p.stage_bytes);
        p.alloc_bytes = pf_card_bytes;
        if (env_flag("FNX_PF_TIMING"))
            std::fprintf(stderr, "prefill on card %d: passes of %d chunks, stages of %zu MiB\n", c, p.pass, p.stage_bytes >> 20);
    }
    // what a read that brings experts in from RAM goes without, said once: it depends on where they are, and on the read's length
    if (std::none_of(pf_.begin(), pf_.end(), [](const Pf* p) { return p->stage[0] != nullptr; })) return;
    const size_t from = (size_t) pf_[0]->stage_rows;
    if (pf_hc_rows()) std::fprintf(stderr, "fnx: experts are in RAM: in a pass of %zu rows or more (FNX_PF_STAGE_ROWS) every card makes every row (FNX_PF_HC_ROWS=%d)\n", from, pf_hc_rows());
    if (remote_prev()) return;
    if (pf_tail_rows() && procs()) std::fprintf(stderr, "fnx: experts are in RAM: a read of %zu tokens or more (FNX_PF_STAGE_ROWS) has no shorter last pass (FNX_PF_TAIL=%zu)\n", from, pf_tail_rows());
    if (pf_brief_rows() >= from) std::fprintf(stderr, "fnx: experts are in RAM: a read of %zu tokens or more (FNX_PF_STAGE_ROWS) does not go in short chunks (FNX_PF_BRIEF=%zu)\n", from, pf_brief_rows());
}

// the draft layer over a chunk's rows, for its state only (its K/V and QSA keys; its outputs over a prompt are never
// read): row t's source is the chunk's final residual (p.R, as the last layer's FFN-half read leaves it), paired with
// the token after the row. As mtp_enqueue up to its attention, every card computing every row (no sums across them)
void Engine::prefill_draft(int C, int set) {
    const float eps = m_.eps;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        Pf& p = *pf_[c];
        const MtpCard& mc = mtp_->cards[c];
        const LayerW& L = mc.L;
        cudaStream_t s = b.st;
        ckc(cudaSetDevice(b.dev), "set");
        // the next tokens' embeddings: rows 1.. of this chunk's, then the token after it (ple_emb is free past the PLE layer)
        if (C > 1) ckc(cudaMemcpyAsync(p.ple_emb, pf_emb_[set] + N, (size_t) (C - 1) * N * 4, cudaMemcpyHostToDevice, s), "draft emb");
        ckc(cudaMemcpyAsync(p.ple_emb + (size_t) (C - 1) * N, pf_after_[set], (size_t) N * 4, cudaMemcpyHostToDevice, s), "draft after");
        rms_norm_rows(p.ple_emb, mc.norm_emb, p.mixed, C, N, eps, s);   // mixed: free until the hc read below
        pf_dense(p, mc.fc_emb, N, N, p.mixed, C, p.bo_f, N, s);
        // the source: one RMS over the four streams (the 35B: one per stream), then fc_hidden per stream (HC * C rows of N)
#if FNX_35B
        rms_norm_streams(p.R, mc.norm_hid, p.xf, C, eps, s);
#else
        rms_norm_rows(p.R, mc.norm_hid, p.xf, C, D, eps, s);
#endif
        pf_dense(p, mc.fc_hid, N, N, p.xf, HC * C, p.up32, N, s);
        add_streams(p.up32, p.bo_f, p.R, C, s);
        pf_hc_read(p, p.R, nullptr, nullptr, L.hc_norm[0], L.hc_down[0], L.hc_up[0], nullptr, false, eps, p.mixed, nullptr, C, s);
        if (L.idx_wq) {
            k_bf16_f32<<<grid_for((size_t) 512 * N), 256, 0, s>>>(L.idx_wq, (size_t) 512 * N, p.widx);
            k_bf16_f32<<<grid_for((size_t) 128 * N), 256, 0, s>>>(L.idx_wk, (size_t) 128 * N, p.widx + (size_t) 512 * N);
            pf_sgemm(p, p.widx, qsa_rows(), N, p.mixed, C, p.yidx, qsa_rows());
        } else {
            pf_dense(p, L.idx_qk, qsa_rows(), N, p.mixed, C, p.yidx, qsa_rows(), s);
        }
        qsa_index(p.yidx, L.idx_qn, L.idx_kn, b.mtp_qsa_ring, b.mtp_qsa_pooled, b.pg, p.qidx, p.ctl, C, eps, rope_of(b.mrope), b.att_ring.card, s);
        pf_dense(p, L.wk, NKVH * HD, N, p.mixed, C, p.k, NKVH * HD, s);
        pf_dense(p, L.wv, NKVH * HD, N, p.mixed, C, p.v, NKVH * HD, s);
        attn_prep(nullptr, p.k, L.q_norm, L.k_norm, 0, NKVH, p.ctl, C, eps, rope_of(b.mrope), s);
        kv_append(p.k, p.v, b.mtp_kc, b.mtp_vc, b.pg, b.att_ring.card, C, p.ctl, s);
        ckc(cudaGetLastError(), "draft layer (prompt)");
    }
}

// ds41 WP5b: the prompt path's chunks a pass, at most (the two processes' prompt link holds two passes' worth, up to 4)
int Engine::pf_pass() const {
    int K = PF_PASS;
    for (const Pf* p : pf_) K = std::min(K, p->pass);
    return std::max(1, K);
}

// FNX_PIPE_TELL=0 (a comparison): a pass goes to the last of two processes before it runs, windows to come or not
bool Engine::prefill_tell_late() const {
    static const bool on = [] {
        const long long v = env_int("FNX_PIPE_TELL", 1);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_PIPE_TELL: 0 or 1, got " + std::to_string(v));
        return v == 1;
    }();
    return on && prefill_windows && prefill_windows();
}

// the two processes' halves (ds41 WP5b): the declarations of engine.cu's hand-off
void pipe_out(float* R, const float* bo, const float* inj, int T, const PipeLink& L, int c, const int* seqp, unsigned seq, unsigned* count,
              cudaStream_t st);
void pipe_in(float* R, int T, const PipeLink& L, const int* seqp, unsigned seq, unsigned* err, cudaStream_t st);

// a prompt's passes have the cards' streams wait for each other, without a limit: asked before the first one, and before another
// process hears of it
static void require_kernels(const std::vector<CardBuf*>& cards) {
    std::vector<int> devs;
    for (const CardBuf* b : cards) devs.push_back(b->dev);
    require_modules(devs);
}

// FNX_PF_WAIT_S: how long a prompt's read may stand still before the process ends (PassWatch). Not how long it takes. On eight V100s the cards write their numbers some 0.2 s apart at most, in passes of 16,384 rows
static int pass_limit_s() {
    static const int s = [] {
        const long long v = env_int("FNX_PF_WAIT_S", 60);
        if (v < 1 || v > 3600) throw std::runtime_error("FNX_PF_WAIT_S: 1 to 3600 seconds, got " + std::to_string(v));
        return (int) v;
    }();
    return s;
}

// For the block of 26 December alone: with FNX_PF_MARK_TEST=1 every other read goes without a watch and without the cards' numbers, in both processes alike. One that begins no later than the one before is a new read
// (the last stage's process is called pass by pass)
static void every_other(int pos) {
    static const bool on = env_flag("FNX_PF_MARK_TEST");
    static int last = INT32_MAX;
    if (on && pos <= last) pass_watch_off = !pass_watch_off;
    last = pos;
}

// A prompt's read under watch (pass_watch.hpp), from its first line to its last. Who gets on: this thread with every launch that returns, the cards by the numbers they write (Engine::pf_marks_), the table's readers
// with every read that is back. And what there is to say when nobody does
struct Engine::PfWatch {
    explicit PfWatch(Engine& engine)
        : e(engine), watch(pass_limit_s(), [this] { return moved(); }, [this] { e.stuck(said()); }, e.remote_ ? &e.remote_->chan.hdr()->watched[e.remote_->chan.me()] : nullptr) {
        e.pass_watch_ = &watch;
    }
    ~PfWatch() { e.pass_watch_ = nullptr; }
    template <class Pass> void run(Pass f) {
        pass.run<Refused>(f, [&](const char* why) { e.stuck(why); });
    }
    // the host's page-locked buffers for two passes of K chunks, made when a prompt first needs them: a step each, for where memory is short they can take long
    void buffers(int K) {
        const auto pinned = [&](auto*& p, size_t bytes, const char* what) {
            ckc(cudaMallocHost(&p, bytes), what);
            own_pinned(p);
            watch.step();
        };
        const size_t rows = (size_t) e.pf_c_ * N * sizeof(float);
        for (int k = 0; k < 2 * K; ++k)
            if (!e.pf_emb_[k]) {
                pinned(e.pf_emb_[k], rows, "pinned emb");
                pinned(e.pf_ple_[k], rows, "pinned ple");
                pinned(e.pf_ctl_[k], (size_t) (1 + (e.pf_c_ / MAXT)) * 2 * sizeof(int), "pinned ctl");
                pinned(e.pf_after_[k], (size_t) N * sizeof(float), "pinned after");
            }
    }
    unsigned mark_of(int c) const { return __atomic_load_n(e.pf_marks_ + c * PF_MARK_WORDS, __ATOMIC_RELAXED); }
    uint64_t moved() const {
        uint64_t n = e.m_.ple_rows ? e.m_.ple_rows->moved() : 0;
        for (int c = 0; c < NCARD; ++c) n += mark_of(c);
        return n;
    }
    std::string said() const {
        std::string s = "prefill: a prompt's read stands still for " + std::to_string(pass_limit_s()) + " s, ";
        if (!rows) return s + at.load();
        s += "a pass of " + std::to_string(rows) + " rows, " + at.load();
        if (layer >= 0) s += " layer " + std::to_string(layer) + " on card " + std::to_string(card) + " (from 0)";
        const int n = procs() ? local_stage().hi - local_stage().lo : NL;
        s += "; of its " + std::to_string(n) + " layers the cards are through";
        for (int c = 0; c < NCARD; ++c) s += " " + std::to_string(std::clamp((int) (mark_of(c) - from) - 1, 0, n));
        return s;
    }

    Engine& e;
    std::atomic<const char*> at{"before its first pass"};   // what this thread is at
    std::atomic<int> rows{0}, layer{-1}, card{0};            // the pass's (0: there was none yet), the layer it launches (-1: it does not), and on which card
    std::atomic<unsigned> from{0};                            // the cards' last number before the pass
    PassWatch watch;                                          // (it looks at the others from its start on)
    PassRun pass;                                             // (last: gone before the watch is, for its thread steps there)
};

void Engine::prefill(const std::vector<int>& tokens, int after) {
    require_kernels(cb_);
    if (remote_prev()) throw std::runtime_error("prefill: the last stage's process reads a prompt in the first's chunks (prefill_in)");
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("prefill: a window is not committed");
    if (stage_busy()) throw std::runtime_error("prefill: a window is in flight");
    if (mtp_ && after < 0) throw std::runtime_error("prefill: the draft layer needs the token after the last row");
    every_other(pos_);
    PfWatch pw(*this);
    // a prompt shorter than FNX_PF_STAGE_ROWS reads the experts in RAM in place, a chunk at a time
    // per-card residency: a card with every expert in a slot has no stage, its copy lists stay empty (n_ram 0)
    bool any_stage = false;
    for (const Pf* p : pf_) any_stage = any_stage || p->stage[0];
    const bool staging = any_stage && (int) tokens.size() >= pf_[0]->stage_rows;
    int K = PF_PASS;
    for (const Pf* p : pf_) K = std::min(K, p->pass);
    pw.buffers(K);
    // every pass's rows embedded on the host while the cards run the pass before; passes alternate between the two
    // halves of the sets
    const int h0 = (int) history_.size();
    const auto tok_at = [&](int q) -> int { return q < h0 ? history_[q] : tokens[q - h0]; };
    const size_t nt = tokens.size();
    // FNX_NGRAM=disk: the first pass's rows are read before anything runs to hide them (~1.6 s for 16,384 rows on this
    // box's NVMe), so the passes start at one chunk and double: a pass hides the next one's reads while those take less
    // than its GPU time (~0.1 ms of reads against ~0.26 ms a row), and a one-chunk pass followed by a whole one did not
    // (2.0 s for the one chunk's 1.06)
    const bool ramp = m_.ple_rows->mode() == PleRows::Mode::DISK;
    // Reserve the whole prompt before sending any pass. A refusal must leave both stages idle. A read that its progress
    // ends (a stop, a way given) gives back what it did not get to, which the request it made way for may need; and after
    // every read the two processes hold the lane alike: the last, which takes pages pass by pass, checks its own
    if (remote_next()) {
        if (!nt) return;   // no pass for the last to take a page by, so none here
        if (pos_ + (int) nt > max_ctx_) throw Refused("prefill: context full");
        ensure_pages(pos_ + (int) nt);
    }
    PassSteps steps;
    static const bool timing = env_flag("FNX_PF_TIMING");
    steps.embed = [&](size_t i, const std::vector<PfChunk>& ch) {
        const bool first = timing && !i;   // nothing runs on the cards meanwhile: the later passes' rows are read beside the pass before
        const auto t0 = first ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const PleRows::Stats was = first ? m_.ple_rows->stats() : PleRows::Stats{};
        for (const PfChunk& c : ch) {
            embed_rows(h0 + (int) i, (int) c.tokens.size(), tok_at, pf_emb_[c.set], pf_ple_[c.set]);
            pw.watch.step();
            i += c.tokens.size();
        }
        if (!first) return;
        const PleRows::Stats is = m_.ple_rows->stats();
        std::fprintf(stderr, "prefill at %d: the first pass's rows on the host in %.1f ms (%zu tokens, %llu table rows, %llu disk read requests in %.1f ms)\n", h0,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), i, (unsigned long long) (is.rows - was.rows),
                     (unsigned long long) (is.read_ops - was.read_ops), (double) (is.read_ns - was.read_ns) / 1e6);
    };
    if (remote_next()) {
        steps.tell = [&](const PipeMsg& m) {
            const PassWatch::Rest its_own_limit(&pw.watch);
            remote_->post(PK_PREFILL, m);
        };
        steps.late = [&] { return prefill_tell_late(); };
    }
    steps.run = [&](const std::vector<PfChunk>& ch, const std::function<void()>& between) { pw.run([&] { prefill_pass(ch, staging, between, pw); }); };
    steps.report = [&](int rows) {
        const PassWatch::Rest elsewhere(&pw.watch);   // (other lanes' windows, and whoever reads what this process says)
        if (on_prefill_chunk) on_prefill_chunk(rows);
    };
    const auto settle = [&] {
        if (!remote_next()) return;
        trim_pages();
        remote_post(PK_PAGES, {lane_pages(cur_)});
        lanes_[(size_t) cur_].told = remote_->chan.posted();   // (its last pass, whichever that was, is still on its way there)
    };
    const PassCut cut = pf_cut(pf_c_, K, ramp, staging);
    try {
        prompt_passes(tokens, after, cut, steps);
    } catch (const std::exception& x) {
        if (remote_next()) remote_->chan.fail(std::string("the first stage's prompt read failed: ") + x.what());   // ds41 WP5b
        throw;
    } catch (...) {   // ended by its progress, at a pass's end
        settle();
        throw;
    }
    settle();
}

// ---- ds41 WP5b: the last of two processes: a prompt in the first's chunks, pass by pass (a pass of the first's split
// into this engine's passes when it holds fewer chunks), each chunk's rows from the prompt link
void Engine::prefill_in(const std::vector<int>& tokens, int after, const std::vector<std::vector<int>>& passes) {
    require_kernels(cb_);
    if (!remote_prev()) throw std::runtime_error("prefill_in: the last stage's process's");
    if (!pending_.empty() || !rows_pending_.lanes.empty() || stage_busy()) throw std::runtime_error("prefill: a window is not committed");
    if (mtp_ && after < 0) throw std::runtime_error("prefill: the draft layer needs the token after the last row");
    every_other(pos_);
    PfWatch pw(*this);
    // whether this process's experts in RAM are staged is decided here for each pass by its own rows (the first decides for
    // its own by the whole prompt's): a prompt's short last pass reads them in place
    bool any_stage = false;
    for (const Pf* p : pf_) any_stage = any_stage || p->stage[0];
    const bool staging = any_stage && (int) tokens.size() >= pf_[0]->stage_rows;
    const int K = pf_pass();
    pw.buffers(K);
    const size_t nt = tokens.size();
    size_t i = 0;
    int half = 0;
    for (const std::vector<int>& pc : passes)
        for (size_t a = 0; a < pc.size(); a += (size_t) K) {
            std::vector<PfChunk> ch;
            for (size_t b = a; b < std::min(pc.size(), a + (size_t) K); ++b) {
                const size_t n = (size_t) pc[b], e = i + n;
                if (pc[b] < 1 || pc[b] > pf_c_ || e > nt)
                    throw std::runtime_error("prefill_in: a chunk of " + std::to_string(pc[b]) + " rows at " + std::to_string(i) + " (chunks of " +
                                             std::to_string(pf_c_) + ", " + std::to_string(nt) + " tokens)");
                // its tokens embedded for the draft layer alone, in prefill_pass: this process gets the rows themselves
                ch.push_back({std::vector<int>(tokens.begin() + (long) i, tokens.begin() + (long) e), e < nt ? tokens[e] : after, half * K + (int) (b - a), false});
                i = e;
            }
            pw.run([&] { prefill_pass(ch, staging, [] {}, pw); });
            half ^= 1;
        }
    if (i != nt) throw std::runtime_error("prefill_in: the chunks hold " + std::to_string(i) + " of the " + std::to_string(nt) + " tokens");
}
// ---- end ds41 WP5b

void Engine::prefill_pass(const std::vector<PfChunk>& chunks, bool staging, const std::function<void()>& between, PfWatch& pw) {
    // The attention exchange and split block selection each advance the sequence,
    // as do the two reduces and two gathers. Draft residuals use one more per chunk.
    static_assert((6ull * NL + 1) * PF_PASS < (1ull << 30));
    if (pf_seq_needs_reset(pf_[0]->seq)) pf_seq_reset(0);
    const auto t_pass = std::chrono::steady_clock::now();
    const int nk = (int) chunks.size();
    int rows = 0;
    std::vector<int> pos0((size_t) nk);
    for (int j = 0; j < nk; ++j) pos0[(size_t) j] = pos_ + rows, rows += (int) chunks[(size_t) j].tokens.size();
    if (pos_ + rows > max_ctx_) throw Refused("prefill: context full");
    pw.at = "before its first launch", pw.layer = -1, pw.from = pf_mark_, pw.rows = rows;
    ensure_pages(pos_ + rows);
    // ---- ds41 WP5b: two processes: the pass's chunks' hand-off numbers (both count them alike); the first writes their
    // link slots once the last has read the chunks that used them before
    const unsigned pf0 = remote_ ? remote_->pf_seq : 0;
    if (remote_) remote_->pf_seq += (unsigned) nk;
    if (remote_next()) {
        const PipeHdr* hh = remote_->chan.hdr();
        const unsigned last = pf0 + (unsigned) nk, slots = (unsigned) remote_->pf.slots;
        if (nk > (int) slots) throw std::runtime_error("prefill: a pass of " + std::to_string(nk) + " chunks, the prompt link holds " + std::to_string(slots));
        if (last > slots) {
            const PassWatch::Rest its_own_limit(&pw.watch);
            remote_->until([&] { return pipe_ld(&hh->pf_read) >= last - slots; }, "a free prompt slot in the link");
        }
    }
    // ---- end ds41 WP5b
    // the next pass's rows on a thread of their own from here: enqueueing this pass keeps this one busy for ~70% of the
    // pass (3.8 of 5.5 s for 16,384 rows), and FNX_NGRAM=disk's reads (~1.7 s for those rows on this box's NVMe) after it
    // went unhidden: a cold 62,793-token read 23.1 s against 17.1 s with every row cached. It writes only the other
    // half's buffers and reads what this pass leaves alone (the tokens, history_ until the pass ends)
    pw.pass.launched = true;
    pw.pass.beside = std::async(std::launch::async, between);
    const float eps = m_.eps;
    // each chunk's (position, tag) and each group's: a tag per group, so the recurrent history's parity steps per group
    for (int j = 0; j < nk; ++j) {
        const int Cj = (int) chunks[(size_t) j].tokens.size(), ngj = (Cj + MAXT - 1) / MAXT;
        int* ctl = pf_ctl_[chunks[(size_t) j].set];
        std::fill(ctl, ctl + (1 + (pf_c_ / MAXT)) * 2, 0);
        ctl[0] = pos0[(size_t) j];
        const unsigned tag0 = take_tags(ngj);
        ctl[1] = (int) tag0;
        for (int g = 0; g < ngj; ++g) {
            ctl[2 + 2 * g] = pos0[(size_t) j] + g * MAXT;
            ctl[3 + 2 * g] = (int) (tag0 + (unsigned) g);
        }
    }
    // This one thread launches for all of the cards, card after card. THE RULE for what goes into one round of it: a product (pf_dense, pf_sgemm, pf_gemm, pf_hc_read) never comes behind a
    // wait, in a stream or in a kernel, whose other end is launched in the same round, for a card after this one. cuBLAS loads each of its kernels at that one's first launch, which holds
    // this thread until the card is idle, and it is not idle before the others are launched to: they would wait for each other for good, or a wait in a kernel would give up after 2.9 s
    // and the read fail (docs/verification.md). The engine's own kernels are all loaded before any of this (load_modules, prefill's require_kernels), so launching one of them holds
    // nobody: the ring's steps (pf_ring), attention's merge and ring_sum wait for cards that are launched to later in their round, with nothing but such kernels, copies and flags behind
    // the wait, and need no rounds of their own.
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            pw.card = c;
            ckc(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c], *pf_[c]);
            pw.watch.step();
        }
    };
    // every card writes a number into this process's memory when its stream comes by here (the watch reads it, and nothing waits for it)
    const auto mark = [&] {
        if (pass_watch_off) return;
        ++pf_mark_;
        each([&](int c, CardBuf& b, const CardW&, Pf&) {
            cud(cuStreamWriteValue32((CUstream) b.st, (CUdeviceptr) (pf_marks_ + c * PF_MARK_WORDS), pf_mark_, 0), "mark");
        });
    };
    // the chunk that runs: its rows, groups and buffers
    int C = 0, ng = 0, set = 0;
    auto use = [&](int j) {
        C = (int) chunks[(size_t) j].tokens.size(), ng = (C + MAXT - 1) / MAXT, set = chunks[(size_t) j].set;
        for (Pf* p : pf_) p->R = p->Rk[j], p->bo_f = p->bofk[j], p->inj_f = p->injfk[j], p->ctl = p->ctlk[j], p->bo_a = p->boak[j],
                          p->inj_a = p->injak[j];
    };
    // with an ExpertCache: the pass's expert tables, each layer's experts not in a slot at stage[l & 1] (as many as
    // fit, in expert order; the rest in place), the others in their slots
    if (staging)
        each([&](int, CardBuf& b, const CardW& w, Pf& p) {
            const ExpertCache& ec = w.ec;
            ckc(cudaMemcpyAsync(p.slot_h, ec.slot_of, (size_t) NL * NEXP * sizeof(int), cudaMemcpyDeviceToHost, b.st), "slots");
            ckc(cudaStreamSynchronize(b.st), "slots");
            p.staged = p.in_place = 0;
            for (int l = 0; l < NL; ++l) {
                if (!proc_has(l)) {   // ds41 WP5b: the other process's layer
                    p.copies[l].clear();
                    continue;
                }
                const size_t gs = w.L[(size_t) l].gu_e_stride, ds = w.L[(size_t) l].down_e_stride;
                int n_ram = 0;
                for (int e = 0; e < NEXP; ++e) n_ram += p.slot_h[l * NEXP + e] < 0 ? 1 : 0;
                const int fit = std::min(n_ram, (int) (p.stage_bytes / (gs + ds)));
                char* gu_at = p.stage[l & 1];
                char* dn_at = gu_at + (size_t) fit * gs;
                std::vector<Pf::Copy>& cp = p.copies[l];
                cp.clear();
                auto add = [&](const char* src, char* dst, size_t n) {
                    if (!cp.empty() && cp.back().src + cp.back().n == src && cp.back().dst + cp.back().n == dst) cp.back().n += n;
                    else cp.push_back({src, dst, n});
                };
                int k = 0;
                for (int e = 0; e < NEXP; ++e) {
                    const size_t i = (size_t) l * NEXP + e;
                    const int s = p.slot_h[i];
                    if (s >= 0) {
                        const int q = ec.pool_of[l];
                        const char* at = ec.pool[q] + (size_t) (s - ec.s0[q]) * ec.slot_bytes[q];
                        p.ep_hgu[i] = at, p.ep_hdn[i] = at + ec.dn_off[q];
                    } else if (k < fit) {
                        p.ep_hgu[i] = gu_at + (size_t) k * gs, p.ep_hdn[i] = dn_at + (size_t) k * ds;
                        add(w.ec_host_gu[i], gu_at + (size_t) k * gs, gs);
                        add(w.ec_host_dn[i], dn_at + (size_t) k * ds, ds);
                        ++k;
                        p.staged += gs + ds;
                    } else {
                        p.ep_hgu[i] = w.ec_host_gu[i], p.ep_hdn[i] = w.ec_host_dn[i];
                        p.in_place += gs + ds;
                    }
                }
            }
            ckc(cudaMemcpyAsync(p.ep_gu, p.ep_hgu, (size_t) NL * NEXP * sizeof(char*), cudaMemcpyHostToDevice, b.st), "tables");
            ckc(cudaMemcpyAsync(p.ep_dn, p.ep_hdn, (size_t) NL * NEXP * sizeof(char*), cudaMemcpyHostToDevice, b.st), "tables");
        });
    // layer l's experts into stage[l & 1] once the layer two before is done with it
    auto stage_in = [&](int l) {
        each([&](int, CardBuf&, const CardW&, Pf& p) {
            ckc(cudaStreamWaitEvent(p.cs, p.ev_done[l & 1], 0), "stage wait");
            for (const Pf::Copy& c : p.copies[l]) ckc(cudaMemcpyAsync(c.dst, c.src, c.n, cudaMemcpyDefault, p.cs), "stage copy");
            ckc(cudaEventRecord(p.ev_ready[l & 1], p.cs), "stage ready");
        });
    };
    // ds41 WP5b: one stage of two processes: its layers
    const int lo = procs() ? local_stage().lo : 0, hi = procs() ? local_stage().hi : NL;
    for (int j = 0; j < nk; ++j) {
        use(j);
        if (remote_prev()) {   // ds41 WP5b: the chunk's rows from the first stage's process, once they are in the link
            const unsigned sq = pf0 + (unsigned) j + 1;
            const PipeLink& L = remote_->pf;
            const unsigned* fl = L.flags + (size_t) (sq % (unsigned) L.slots) * (size_t) L.senders * PIPE_FLAG_WORDS;
            {
                const PassWatch::Rest its_own_limit(&pw.watch);
                remote_->chan.wait(
                    [&] {
                        for (int k = 0; k < L.senders; ++k)
                            if (__atomic_load_n(fl + (size_t) k * PIPE_FLAG_WORDS, __ATOMIC_ACQUIRE) != sq) return false;
                        return true;
                    },
                    "the first stage's prompt rows");
            }
            each([&](int, CardBuf& b, const CardW&, Pf& p) {
                ckc(cudaMemcpyAsync(p.ctl, pf_ctl_[set], (size_t) (1 + (pf_c_ / MAXT)) * 2 * 4, cudaMemcpyHostToDevice, b.st), "ctl");
                pipe_in(p.R, C, L, nullptr, sq, b.ring.err, b.st);
            });
            continue;
        }
        each([&](int, CardBuf& b, const CardW&, Pf& p) {
            // the embedding rows into xf (free until the first hc read), then into every stream of R
            ckc(cudaMemcpyAsync(p.xf, pf_emb_[set], (size_t) C * N * 4, cudaMemcpyHostToDevice, b.st), "emb");
            ckc(cudaMemcpyAsync(p.ctl, pf_ctl_[set], (size_t) (1 + (pf_c_ / MAXT)) * 2 * 4, cudaMemcpyHostToDevice, b.st), "ctl");
            k_pf_streams<<<grid_for((size_t) C * D), 256, 0, b.st>>>(p.xf, p.R, C);
        });
    }
    pw.at = "launching";
    if (staging) stage_in(lo);
    const auto t_up = std::chrono::steady_clock::now();
    // FNX_PF_HC_ROWS=3, two long chunks: whatever lies between two halves of a layer for a row alone (its sum, the next half's hyper-connection read, the router's pick) goes on ring_st, on
    // the card that has the row, and so does the finished rows' way to every card: beside the other chunk's matrices on b.st. The chunk's next half waits for that and begins with the rows
    const bool chained = pf_beside_pass(pf_hc_rows(), chunks, pf_sum_rows(), staging, pf_[0]->overlap, pf_[0]->moe_q8);
    // FNX_PF_HC_ROWS: layer l's hyper-connection reads each on the card that has the row
    const auto dealt_rows = [&](int l) {
        if (chained) return l > PLE_LAYER;
        return pf_hc_rows() && nk == 1 && !staging && l > PLE_LAYER && C >= NCARD && (C <= pf_sum_rows() || pf_hc_rows() > 1) && !pf_[0]->ring_sm && !pf_[0]->moe_q8;
    };
    // A short sum goes straight to the row's card. In the ring a card works on the part it finishes.
    const auto dealt_part = [&](int c) { return C <= pf_sum_rows() ? c : pf_ring_part(NCARD, c); };
    // of a sum of chunk C's then, in a pass of one: this card's own rows, straight from every card or, of a longer chunk, by the first half of the ring's round
    const auto own_rows = [&](CardBuf& b, Pf& p, float* x, const RingMoe* m) {
        if (C <= pf_sum_rows()) return rows_reduce(p.sums, x, C, p.sum_calls++ & 1, b.st, m ? *m : RingMoe{});
        if (m) k_pfr_addend<<<grid_for((size_t) C * N), 256, 0, b.st>>>(x, m->part, m->topw, m->logits, C);
        pf_ring_half(p.ring_ce, p.dev, false, x, C, ++p.seq, false, pf_rows_q8(), b.ring.err, b.st);
    };
    const auto ring_of = [](Pf& p, int j) -> PfRing& { return j ? p.ring_two : p.ring_ce; };
    // chained: what ring_st does once chunk j (of `rows`) is done with a half on b.st. x, its output (null: none before the pass's first layer): this card's rows become the sum. Then the
    // read that layer l's half needs (0 the attention's, 1 the FFN's; l < 0: none, the rows stay where they are), and the finished rows to every card, from where the half takes them.
    // A round's buffers are the peers' to write once they are through the chunk's round before: this card has given its part to that one behind its last use of them
    // ring_goes flushes one chunk's round at a time. In the attention loop the
    // previous chunk's delayed finish is flushed before the current one's products.
    // Neither the sums, reads nor gathers are submitted before every card's launches of a half are out. A product's first launch may load
    // its kernel, which holds this thread until the card is idle, and that it is not while it waits for a part of the sum which this thread has yet to launch elsewhere (a first
    // prompt in two chunks of 128 rows, 32 a card, stood still for good, 2026-12-25; docs/verification.md)
    struct Round {
        std::function<void()> sum, read, gather;
        std::function<void(bool)> release;
    };
    std::vector<Round> rounds;
    const auto behind = [&](int c, CardBuf& b, Pf& p, int j, int rows, float* x, int l, int half, cudaEvent_t done) {
        const cudaStream_t s = p.ring_st;
        ckc(cudaEventRecord(p.ev_go[j], b.st), "ring go");
        const unsigned sum_seq = x ? ++p.seq : 0u, seq = l >= 0 ? ++p.seq : 0u;
        if (l >= 0) p.made[j] = seq;
        CardBuf* const bp = &b;
        Pf* const pp = &p;
        rounds.push_back({[=] {
            ckc(cudaSetDevice(bp->dev), "set");
            ckc(cudaStreamWaitEvent(s, pp->ev_go[j], 0), "ring go");
            if (x) pf_ring_half(ring_of(*pp, j), pp->dev, false, x, rows, sum_seq, false, pf_rows_q8(), bp->ring.err, s);
        }, [=] {
            ckc(cudaSetDevice(bp->dev), "set");
            if (l >= 0) {
                PfRing& r = ring_of(*pp, j);
                const LayerW& L = m_.cards[c].L[l];
                Pf& q = *pp->side;
                const int part = pf_ring_part(NCARD, c);   // (both chunks are long ones: chained)
                const size_t r0 = (size_t) row_lo(rows, part);
                const int nr = row_lo(rows, part + 1) - (int) r0;
                const float* was = half ? pp->injak[j] : pp->injfk[j];
                float* inject = half ? pp->injfk[j] : pp->injak[j];
                pf_hc_read(q, pp->Rk[j] + r0 * D, x ? x + r0 * N : nullptr, was + r0 * HC, L.hc_norm[half], L.hc_down[half], L.hc_up[half], L.hc_inj[half], L.hc_inj_q8[half], eps, q.mixed,
                           inject + r0 * HC, nr, s, pf_rows_at(r, seq, r0, pf_rows_q8()));
                pf_rows_in(r, seq, q.mixed, r0, nr, pf_rows_q8(), s);
                if (half) {
                    pf_sgemm(q, L.router, NEXP + 1, N, q.mixed, nr, q.logits, NEXP + 1);
                    k_pf_top10<<<(nr + 7) / 8, 256, 0, s>>>(q.logits, nr, q.topi, q.topw);
                    ckc(cudaGetLastError(), "router beside");
                    pf_picks_in(r, seq, {q.topi, q.topw, q.logits}, r0, nr, s);
                }
            }
        }, [=] {
            ckc(cudaSetDevice(bp->dev), "set");
            if (l >= 0) pf_ring_half(ring_of(*pp, j), pp->dev, true, nullptr, rows, seq, half == 1, pf_rows_q8(), bp->ring.err, s);
            ckc(cudaEventRecord(done, s), "ring done");
        }, [=](bool gather) {
            const unsigned publish = gather ? seq : sum_seq;
            if (!publish) return;
            ckc(cudaSetDevice(bp->dev), "set");
            pf_ring_release(ring_of(*pp, j), gather, publish, s);
        }});
    };
    // Stream waits have no timeout of their own.
    const auto drain = [](cudaStream_t s, std::chrono::steady_clock::time_point deadline) {
        for (;;) {
            const cudaError_t q = cudaStreamQuery(s);
            if (q == cudaSuccess) return;
            if (q != cudaErrorNotReady) ckc(q, "prefill sync");
            if (std::chrono::steady_clock::now() > deadline)
                throw std::runtime_error("prefill: a pass did not finish in 120 s (a ring step's flag never came?)");
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    };
    const auto ring_goes = [&] {
        try {
            pf_beside_submit(rounds.size(), [&](size_t i) { rounds[i].sum(); }, [&](size_t i) { rounds[i].read(); },
                             [&](size_t i) { rounds[i].gather(); }, [&](size_t i, bool gather) {
                try {
                    rounds[i].release(gather);
                } catch (const std::exception& e) {
                    // A broken CUDA context can refuse the emergency writes too.
                    std::fprintf(stderr, "prefill: cannot release peers after a launch failure: %s\n", e.what());
                    std::terminate();
                }
            });
        } catch (...) {
            // No consumer of these gathers has been enqueued. Drain before returning the launch error.
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
            try {
                each([&](int, CardBuf& b, const CardW&, Pf& p) { drain(b.st, deadline); drain(p.ring_st, deadline); });
            } catch (const std::exception& e) {
                std::fprintf(stderr, "prefill: cannot drain after a launch failure: %s\n", e.what());
                std::terminate();
            }
            throw;
        }
        rounds.clear();
    };
    // FNX_PF_OVERLAP: a half's sum goes round the ring on ring_st once its output is ready (and the routed experts' addend,
    // made here: the next chunk's experts reuse their buffers), while the pass's next chunk computes; `done` marks it
    // finished, and the chunk's next half waits for that alone. A layer runs every chunk's attention half, then every
    // chunk's FFN half, so there is a next chunk to compute meanwhile
    // mine: a card needs the sum of its own rows alone (dealt_rows), and chained then goes on to layer nl's half (behind)
    auto ring_async = [&](int c, CardBuf& b, Pf& p, float* x, const RingMoe* m, int j, cudaEvent_t done, int rows, bool mine = false, int nl = -1, int half = 0) {
        if (mine && chained) {
            if (m) k_pfr_addend<<<grid_for((size_t) rows * N), 256, 0, b.st>>>(x, m->part, m->topw, m->logits, rows);
            return behind(c, b, p, j, rows, x, nl, half, done);
        }
        if (mine) {
            own_rows(b, p, x, m);
            ckc(cudaEventRecord(done, b.st), "sum done");
            return;
        }
        if (rows <= pf_sum_rows()) {   // one kernel, over sooner than another stream could take it up. It waits on its card for
                                       // the others', so nothing may be launched there before theirs are (as above): never
                                       // from finish_att
            pf_ring(p, c, x, rows, m, b.ring.err, b.st);
            ckc(cudaEventRecord(done, b.st), "sum done");
            return;
        }
        if (m) k_pfr_addend<<<grid_for((size_t) rows * N), 256, 0, b.st>>>(x, m->part, m->topw, m->logits, rows);
        ckc(cudaEventRecord(p.ev_go[j], b.st), "ring go");
        ckc(cudaStreamWaitEvent(p.ring_st, p.ev_go[j], 0), "ring go");
        pf_ring(p, c, x, rows, nullptr, b.ring.err, p.ring_st);
        ckc(cudaEventRecord(done, p.ring_st), "ring done");
    };
    // with the overlap an attention chunk's merge (then wo and its sum) waits until the next chunk's hc read is issued,
    // its exchange crossing the links meanwhile; the layer's last chunk finishes after the layer's chunks
    auto finish_att = [&](int c, CardBuf& b, const CardW& w, Pf& p, int l) {
        const int j = p.att_pend, rows = p.att_pend_rows;
        if (j < 0) return;
        p.att_pend = -1;
        pf_attn_finish(p, c, rows, j & 1, b.st);
        pf_dense(p, w.L[l].wo, N, w.nq * HD, p.att, rows, p.boak[j], N, b.st);
        if (l < NL - 1 || mtp_) ring_async(c, b, p, p.boak[j], nullptr, j, p.ev_ra[j], rows, dealt_rows(l), l < NL - 1 ? l : -1, 1);   // the last layer's sum: unused
    };
    if (chained && dealt_rows(lo))   // (a stage that begins there: no sum comes before its first read)
        for (int j = 0; j < nk; ++j) {
            use(j);
            each([&](int c, CardBuf& b, const CardW&, Pf& p) { behind(c, b, p, j, C, nullptr, lo, 0, p.ev_rf[j]); });
            ring_goes();
        }
    for (int l = lo; l < hi; ++l) {
        pw.layer = l;
        mark();
        if (staging && l + 1 < NL - 1 && l + 1 < hi) stage_in(l + 1);   // the last layer runs no experts
        for (int j = 0; j < nk; ++j) {
            use(j);
            // ---- attention half: the last layer's FFN sum (pending in bo_f) first
            const bool pending = l > lo;
            each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
                const LayerW& L = w.L[l];
                cudaStream_t s = b.st;
                const bool beside = chained && dealt_rows(l);
                if (pending && p.overlap && !beside) ckc(cudaStreamWaitEvent(s, p.ev_rf[j], 0), "ffn sum");
                bool apply = pending;
                if (l == PLE_LAYER) {
                    ckc(cudaMemcpyAsync(p.ple_emb, pf_ple_[set], (size_t) C * N * 4, cudaMemcpyHostToDevice, s), "ple");
                    hc_write(p.R, p.bo_f, p.inj_f, C, s);
                    apply = false;
                    if (w.ple_key.type == T_BF16) {   // the 35B's
                        pf_dense_bf16(p, w.ple_key, p.ple_emb, C, p.ple_key, w.ple_key.n_out, s);
                        pf_dense_bf16(p, w.ple_value, p.ple_emb, C, p.ple_val, w.ple_value.n_out, s);
                    } else {
                        pf_dense(p, w.ple_key, w.ple_key.n_out, w.ple_key.n_in, p.ple_emb, C, p.ple_key, w.ple_key.n_out, s);
                        pf_dense(p, w.ple_value, w.ple_value.n_out, w.ple_value.n_in, p.ple_emb, C, p.ple_val, w.ple_value.n_out, s);
                    }
                    // per group (the conv history runs row by row); ple_tmp holds a group's gated and normed rows
                    for (int g = 0; g < ng; ++g) {
                        const int r0 = g * MAXT, Tg = std::min(MAXT, C - r0);
                        ple_post(p.R + (size_t) r0 * D, p.ple_key + (size_t) r0 * D, p.ple_val + (size_t) r0 * N, w.ple_norm_key,
                                 w.ple_norm_query, w.ple_norm_conv, w.ple_conv, b.ple_hist, b.ple_hsnap, Tg, eps, s, p.ple_tmp);
                    }
                }
                if (beside)
                    pf_beside_take([&] { ckc(cudaStreamWaitEvent(s, p.ev_rf[j], 0), "ffn gather"); },
                                   [&] { pf_rows_out(ring_of(p, j), p.made[j], C, pf_rows_q8(), p.xh, p.mixed, s); });
                else if (dealt_rows(l)) {
                    const int part = dealt_part(c);
                    const size_t r0 = (size_t) row_lo(C, part);
                    const int nr = row_lo(C, part + 1) - (int) r0;
                    const bool round = C > pf_sum_rows();   // (xh is the read's own room for the rows it takes in: what it makes lies where the ring's round has it)
                    const unsigned seq = round ? ++p.seq : 0u;
                    pf_hc_read(p, p.R + r0 * D, apply ? p.bo_f + r0 * N : nullptr, p.inj_f + r0 * HC, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], L.hc_inj_q8[0], eps,
                               p.mixed + r0 * N, p.inj_a + r0 * HC, nr, s, round ? pf_rows_at(p.ring_ce, seq, r0, pf_rows_q8()) : p.xh + r0 * N);
                    if (round) pf_rows_in(p.ring_ce, seq, p.mixed + r0 * N, r0, nr, pf_rows_q8(), s);
                    if (round) pf_ring_half(p.ring_ce, p.dev, true, nullptr, C, seq, false, pf_rows_q8(), b.ring.err, s), pf_rows_out(p.ring_ce, seq, C, pf_rows_q8(), p.xh, p.mixed, s);
                    else rows_gather(p.sums, p.xh, C, p.sum_calls++ & 1, s);   // (the last thing in this round: it waits for the others')
                } else
                    pf_hc_read(p, p.R, apply ? p.bo_f : nullptr, p.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], L.hc_inj_q8[0], eps, p.mixed,
                               p.inj_a, C, s);
            });
            // the previous chunk's attention, before qg is this chunk's; in a round of its own, as this chunk's products come behind its sum (above, `each`)
            if (is_attn(l)) each([&](int c, CardBuf& b, const CardW& w, Pf& p) { finish_att(c, b, w, p, l); });
            ring_goes();
            each([&](int, CardBuf& b, const CardW& w, Pf& p) {
                const LayerW& L = w.L[l];
                cudaStream_t s = b.st;
                if (dealt_rows(l) && C <= pf_sum_rows()) k_f16_f32<<<grid_for((size_t) C * N), 256, 0, s>>>(p.xh, C, N, p.mixed, N);   // (every row as the others have it)
                if (!is_attn(l)) {
                    const int nv = w.nv(), ch = w.conv_ch(), rs_qkvz = ch + nv * HS;
                    pf_dense_xh(p, L.qkvz, rs_qkvz, N, C, p.qkvz, rs_qkvz, s);   // xh: the hc read's f16 of mixed
                    pf_sgemm(p, L.ab, 2 * nv, N, p.mixed, C, p.ab, 2 * nv);
                    gdn_prompt(p.qkvz, p.ab, b.chist[l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.S[l], p.ctl, ng, w.nk, nv, w.vmap, C, eps,
                               p.gdn_xc, p.gdn_sq, p.y32, p.gdn_ch, s);
                    pf_dense(p, L.ssm_out, N, nv * HS, p.y32, C, p.bo_a, N, s);
                } else {
                    // mixed to f16 again (finish_att's wo used xh), then k and v from that
                    pf_dense(p, L.wq, NQH * 2 * HD, N, p.mixed, C, p.qg, NQH * 2 * HD, s);
                    pf_dense_xh(p, L.wk, NKVH * HD, N, C, p.k, NKVH * HD, s);
                    pf_dense_xh(p, L.wv, NKVH * HD, N, C, p.v, NKVH * HD, s);
                    attn_prep(p.qg, p.k, L.q_norm, L.k_norm, NQH, NKVH, p.ctl, C, eps, rope_of(b.mrope), s);
                    kv_append(p.k, p.v, b.kc[l], b.vc[l], b.pg, b.att_ring.card, C, p.ctl, s);
                    // the indexer: bf16 projections as f32 (llama.cpp's choice past 8 rows on a V100)
                    k_bf16_f32<<<grid_for((size_t) 512 * N), 256, 0, s>>>(L.idx_wq, (size_t) 512 * N, p.widx);
                    k_bf16_f32<<<grid_for((size_t) 128 * N), 256, 0, s>>>(L.idx_wk, (size_t) 128 * N, p.widx + (size_t) 512 * N);
                    pf_sgemm(p, p.widx, qsa_rows(), N, p.mixed, C, p.yidx, qsa_rows());
                    qsa_index(p.yidx, L.idx_qn, L.idx_kn, b.qsa_ring[l], b.qsa_pooled[l], b.pg, p.qidx, p.ctl, C, eps, rope_of(b.mrope),
                              b.att_ring.card, s);
                    // every card's keys of the blocks this chunk sees onto every card (each card keeps its own blocks'):
                    // sent here; each card waits for the others' below, once every card's send is enqueued
                    qsa_gather_send(b.qsa_pooled[l], b.pg, b.qx, p.ctl, C, (const unsigned*) (p.ctl + 1), 128 + l, s, j ? qsa_full_blocks(pos0[(size_t) j]) : 0);   // (what the pass's chunk before saw is there)
                }
            });
            const bool dealt = is_attn(l) && qsa_split(pos0[(size_t) j] + C) && !pf_[0]->attn_dec;   // the rows' block selection, to the cards
            if (dealt)
                each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                    const unsigned* tag = (const unsigned*) (p.ctl + 1);
                    qsa_gather_wait(b.qx, p.ctl, C, tag, 128 + l, b.st);
                    const int per = qsa_split_rows(C), lo = std::min(C, c * per), end = std::min(C, lo + per);
                    for (int r0 = lo; r0 < end; r0 += p.qsa_pf_rows)
                        qsa_select_rows(p.qidx + (size_t) r0 * 512, b.qx, p.scores, p.sel + qsa_sel_words(r0), max_ctx_ / 4, p.ctl + 2 + 2 * (r0 / MAXT), std::min(p.qsa_pf_rows, end - r0), b.st);
                    ++p.seq;   // (nobody still reads the ones before: every card's keys, waited for above, come behind its last use of them)
                    for (int d = 1; d < NCARD; ++d) {
                        const int k = (c + d) % NCARD;
                        if (end > lo)
                            ckc(cudaMemcpyPeerAsync(pf_[(size_t) k]->sel + qsa_sel_words(lo), p.pdev[k], p.sel + qsa_sel_words(lo), p.dev, qsa_sel_words(end - lo) * sizeof(uint16_t), b.st), "the blocks' numbers");
                        cud(cuStreamWriteValue32((CUstream) b.st, (CUdeviceptr) (pf_[(size_t) k]->sel_flags + c), p.seq, 0), "the blocks' numbers");
                    }
                });
            if (is_attn(l))
                each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
                    cudaStream_t s = b.st;
                    if (dealt) {
                        for (int k = 0; k < NCARD; ++k)
                            if (k != c) cud(cuStreamWaitValue32((CUstream) s, (CUdeviceptr) (p.sel_flags + k), p.seq, CU_STREAM_WAIT_VALUE_GEQ), "the blocks' numbers");
                        qsa_own_cells(p.sel, p.cells, p.ncells, p.ctl, C, b.att_ring.card, s);
                    } else {
                        qsa_gather_wait(b.qx, p.ctl, C, (const unsigned*) (p.ctl + 1), 128 + l, s);
                    }
                    // groups of rows (each with the position and tag of its first MAXT group) for QSA's block selection:
                    // qsa_pf_rows (FNX_PF_QSA_ROWS), or attn_rows() when the decode attention takes the groups too
                    const int AR = p.attn_dec ? attn_rows() : p.qsa_pf_rows;
                    for (int g = 0; !dealt && g * AR < C; ++g) {
                        const int r0 = g * AR, Tg = std::min(AR, C - r0);
                        const int* gctl = p.ctl + 2 + 2 * (r0 / MAXT);
                        qsa_select(p.qidx + (size_t) r0 * 512, b.qx, p.scores, p.cells + (size_t) r0 * qsa_maxsel(),
                                   p.ncells + r0, max_ctx_ / 4, gctl, Tg, b.att_ring.card, s);
                        if (!p.attn_dec) continue;
                        attn(p.qg + (size_t) r0 * NQH * 2 * HD, b.kc[l], b.vc[l], b.pg, p.att + (size_t) r0 * w.nq * HD, b.att_ring,
                             (const unsigned*) (gctl + 1), 128 + l, gctl, Tg, b.att_part, s, p.cells + (size_t) r0 * qsa_maxsel(),
                             p.ncells + r0);
                    }
                    if (!p.attn_dec) pf_attn_start(p, b, b.kc[l], b.vc[l], c, C, p.overlap ? j & 1 : 0, s);
                    if (att_later(p, C)) p.att_pend = j, p.att_pend_rows = C;
                });
            // what finish_att does not do: the merge, unless attn() has it, and wo behind either, a product (above, `each`)
            if (is_attn(l) && !att_later(*pf_[0], C))
                each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
                    if (!p.attn_dec) pf_attn_finish(p, c, C, p.overlap ? j & 1 : 0, b.st);
                    pf_dense(p, w.L[l].wo, N, w.nq * HD, p.att, C, p.bo_a, N, b.st);
                });
            if (l == NL - 1 && !mtp_) continue;   // the last layer's FFN half changes no state
            each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                if (p.ring_sm) ring_sum(p.ring, p.bo_a, C, (const unsigned*) (p.ctl + 1), 2 * l, b.st);
                else if (p.overlap) {
                    if (!is_attn(l) || !att_later(p, C)) ring_async(c, b, p, p.bo_a, nullptr, j, p.ev_ra[j], C, dealt_rows(l), l < NL - 1 ? l : -1, 1);   // else finish_att's
                } else if (dealt_rows(l)) own_rows(b, p, p.bo_a, nullptr);
                else pf_ring(p, c, p.bo_a, C, nullptr, b.ring.err, b.st);
            });
            ring_goes();
        }
        if (is_attn(l)) each([&](int c, CardBuf& b, const CardW& w, Pf& p) { finish_att(c, b, w, p, l); });   // the last chunk
        ring_goes();
        if (l == NL - 1 && !mtp_) continue;
        for (int j = 0; j < nk; ++j) {
            use(j);
            each([&](int, CardBuf& b, const CardW&, Pf& p) {
                if (p.overlap && !(chained && dealt_rows(l) && l < NL - 1)) ckc(cudaStreamWaitEvent(b.st, p.ev_ra[j], 0), "attention sum");
            });
            if (l == NL - 1) {
                // the draft layer's source: R with the last attention write folded in, as a window's FFN-half read leaves it
                const bool dealt = dealt_rows(l);
                const auto publish = [&] {
                    each([&](int c, CardBuf& b, const CardW& w, Pf& p) {
                        const LayerW& L = w.L[l];
                        const int part = dealt ? dealt_part(c) : 0;
                        const size_t r0 = dealt ? (size_t) row_lo(C, part) : 0;
                        const int nr = dealt ? row_lo(C, part + 1) - (int) r0 : C;
                        pf_hc_read(p, p.R + r0 * D, p.bo_a + r0 * N, p.inj_a + r0 * HC, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], L.hc_inj_q8[1], eps, p.mixed + r0 * N,
                                   p.inj_f + r0 * HC, nr, b.st, p.xh + r0 * N);
                        if (!dealt) return;
                        ++p.seq;   // that layer takes every row on every card
                        for (int k = 0; k < NCARD; ++k) {
                            if (k == c) continue;
                            ckc(cudaMemcpyPeerAsync(pf_[(size_t) k]->R + r0 * D, p.pdev[k], p.R + r0 * D, p.dev, (size_t) nr * D * sizeof(float), b.st), "rows of R");
                            cud(cuStreamWriteValue32((CUstream) b.st, (CUdeviceptr) (pf_[(size_t) k]->rflags + c), p.seq, 0), "rows of R");
                        }
                    });
                };
                pf_draft_handoff(dealt, publish, [&] {
                    each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                        for (int k = 0; k < NCARD; ++k)
                            if (k != c) cud(cuStreamWaitValue32((CUstream) b.st, (CUdeviceptr) (p.rflags + k), p.seq, CU_STREAM_WAIT_VALUE_GEQ), "rows of R");
                    });
                });
                continue;
            }
            // ---- FFN half
            each([&](int c, CardBuf& b, const CardW& w, Pf& p) {   // what a row takes alone: the read, and the router's pick
                const RowPicks picked{p.topi, p.topw, p.logits};
                if (chained && dealt_rows(l)) {
                    return pf_beside_take([&] { ckc(cudaStreamWaitEvent(b.st, p.ev_ra[j], 0), "attention gather"); }, [&] {
                        pf_rows_out(ring_of(p, j), p.made[j], C, pf_rows_q8(), p.xh, nullptr, b.st);
                        pf_picks_out(ring_of(p, j), p.made[j], C, picked, b.st);
                    });
                }
                const LayerW& L = w.L[l];
                cudaStream_t s = b.st;
                const bool dealt = dealt_rows(l);
                const int part = dealt ? dealt_part(c) : 0;
                const size_t r0 = dealt ? (size_t) row_lo(C, part) : 0;
                const int nr = dealt ? row_lo(C, part + 1) - (int) r0 : C;
                const bool round = dealt && C > pf_sum_rows();   // (as above)
                const unsigned seq = round ? ++p.seq : 0u;
                pf_hc_read(p, p.R + r0 * D, p.bo_a + r0 * N, p.inj_a + r0 * HC, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], L.hc_inj_q8[1], eps, p.mixed + r0 * N,
                           p.inj_f + r0 * HC, nr, s, round ? pf_rows_at(p.ring_ce, seq, r0, pf_rows_q8()) : p.xh + r0 * N);
                if (round) pf_rows_in(p.ring_ce, seq, p.mixed + r0 * N, r0, nr, pf_rows_q8(), s);
                if (p.moe_q8) quantize_q8_1(p.mixed, p.xq, N, C, s);   // else xh holds the hc read's f16 of mixed
                pf_sgemm(p, L.router, NEXP + 1, N, p.mixed + r0 * N, nr, p.logits + r0 * (NEXP + 1), NEXP + 1);
                k_pf_top10<<<(nr + 7) / 8, 256, 0, s>>>(p.logits + r0 * (NEXP + 1), nr, p.topi + r0 * TOPK, p.topw + r0 * TOPK);
                ckc(cudaGetLastError(), "ffn read");
                if (round) {
                    pf_picks_in(p.ring_ce, seq, {p.topi + r0 * TOPK, p.topw + r0 * TOPK, p.logits + r0 * (NEXP + 1)}, r0, nr, s);
                    pf_ring_half(p.ring_ce, p.dev, true, nullptr, C, seq, true, pf_rows_q8(), b.ring.err, s);
                    pf_rows_out(p.ring_ce, seq, C, pf_rows_q8(), p.xh, nullptr, s);
                    pf_picks_out(p.ring_ce, seq, C, picked, s);
                } else if (dealt) rows_gather(p.sums, p.xh, C, p.sum_calls++ & 1, s, picked);   // (the last thing in this round)
            });
            each([&](int, CardBuf& b, const CardW& w, Pf& p) {
                const LayerW& L = w.L[l];
                cudaStream_t s = b.st;
                const int P = C * TOPK, ffs = w.ff1 - w.ff0;
                DW gu_e = L.gu_e, down_e = L.down_e;
                if (staging) {
                    gu_e.ep = p.ep_gu + (size_t) l * NEXP, down_e.ep = p.ep_dn + (size_t) l * NEXP;
                    if (j == 0) ckc(cudaStreamWaitEvent(s, p.ev_ready[l & 1], 0), "stage in");
                }
                ckc(cudaMemsetAsync(p.cnt, 0, NEXP * 4, s), "cnt");
                k_pf_count<<<(P + 255) / 256, 256, 0, s>>>(p.topi, P, p.cnt);
                if (b.route_cnt) route_count(p.topi, P, b.route_cnt + (size_t) (NL + l) * NEXP, s);
                k_pf_jobbase<<<1, NEXP, 0, s>>>(p.cnt, p.jbase, p.njobs);
                k_pf_fill<<<NEXP, PF_FILL_THREADS, 0, s>>>(p.topi, P, p.cnt, p.jbase, p.jobs_gu, p.jobs_dn);
                // the jobs this chunk can have at most, which the launches below are sized to (blocks past the real count end at
                // once, 50 a job of them): an expert's pairs in jobs of PF_JOB, its last one part full
                const int jobs_cap = std::min(pf_jobs_, P / PF_JOB + std::min(P, NEXP));
                if (p.moe_q8) {
                    moe_gate_up_big(gu_e, L.gu_e_stride, p.jobs_gu, p.njobs, jobs_cap, p.xq, p.gu, s);
                    moe_down_big(down_e, L.down_e_stride, p.jobs_dn, p.njobs, jobs_cap, p.gu, p.part, s);
                } else {
                    moe_gate_up_mma(gu_e, L.gu_e_stride, p.jobs_gu, p.njobs, jobs_cap, reinterpret_cast<const uint16_t*>(p.xh), p.gu, s);
                    swiglu_h16(p.gu, ffs, P, p.h16, s);
                    moe_down_mma(down_e, L.down_e_stride, p.jobs_dn, p.njobs, jobs_cap, p.h16, p.part, s);
                }
                if (staging && j == nk - 1) ckc(cudaEventRecord(p.ev_done[l & 1], s), "stage done");
                // the shared expert: rows P + t of part
                pf_dense_xh(p, L.sh_gu, 2 * ffs, N, C, p.shg, 2 * ffs, s);   // xh: still the f16 of mixed
                k_pf_swiglu<<<grid_for((size_t) C * ffs), 256, 0, s>>>(p.shg, ffs, C, p.shh);
                if (L.sh_down.s.q) {
                    k_q8s_f16<<<grid_for((size_t) N * ffs), 256, 0, s>>>(L.sh_down.s.q, L.sh_down.s.d, (size_t) N * ffs, p.wh);
                    pf_gemm(p, p.wh, N, ffs, p.shh, C, p.part + (size_t) P * N, N, s);
                } else {
                    if (L.sh_down.type != T_F16 || L.sh_down.n_out != N || L.sh_down.n_in != ffs)
                        throw std::runtime_error("prefill: the shared expert's down is neither split Q8_0 nor an F16 " + std::to_string(N) +
                                                 " by " + std::to_string(ffs));
                    pf_gemm(p, reinterpret_cast<const __half*>(L.sh_down.p), N, ffs, p.shh, C, p.part + (size_t) P * N, N, s);
                }
                ckc(cudaGetLastError(), "ffn");
            });
            each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                RingMoe m;
                m.part = p.part;
                m.topw = p.topw;
                m.logits = p.logits;
                if (p.ring_sm) ring_sum(p.ring, p.bo_f, C, (const unsigned*) (p.ctl + 1), 2 * l + 1, b.st, m);
                else if (p.overlap) ring_async(c, b, p, p.bo_f, &m, j, p.ev_rf[j], C, dealt_rows(l + 1), l + 1 < hi ? l + 1 : -1, 0);   // (behind a stage's last layer a card hands its own rows on)
                else if (dealt_rows(l + 1)) own_rows(b, p, p.bo_f, &m);
                else pf_ring(p, c, p.bo_f, C, &m, b.ring.err, b.st);
            });
            ring_goes();
        }
    }
    // ---- ds41 WP5b: the first of two processes: each chunk's rows, the last FFN write folded in (its sum done), to the
    // last's
    if (remote_next())
        for (int j = 0; j < nk; ++j) {
            use(j);
            each([&](int c, CardBuf& b, const CardW&, Pf& p) {
                if (p.overlap) ckc(cudaStreamWaitEvent(b.st, p.ev_rf[j], 0), "ffn sum");
                const int part = dealt_rows(hi) ? dealt_part(c) : c;
                pipe_out(p.R, p.bo_f, p.inj_f, C, remote_->pf, part, nullptr, pf0 + (unsigned) j + 1, b.pipe_cnt, b.st);
            });
        }
    // ---- end ds41 WP5b
    static const bool draft8 = env_flag("FNX_PF_DRAFT8");
    if (mtp_here() && !draft8) {
        // the rows embedded here, a cell each: the last of two processes every row's next token, else the ones after each
        // chunk alone (the others are embedded with the chunks), in order from the lane's position on, up to the pass's end
        int made = 0, cell_before = (int) history_.size();
        prompt_drafts<N>(
            chunks, pos0[0], [&](int s) { return pf_emb_[s]; }, [&](int s) { return pf_after_[s]; },
            [&](int tok, int cell, float* row) {
                if (remote_prev() ? cell != cell_before + 1 : cell <= cell_before) throw std::logic_error("prefill: a draft row at cell " + std::to_string(cell));
                cell_before = cell, ++made;
                embed_token(tok, cell, row);
            },
            [&](size_t j) {
                use((int) j);
                prefill_draft(C, set);
                pw.watch.step();
            });
        if (made != (remote_prev() ? rows : nk) || cell_before != (int) history_.size() + rows)
            throw std::logic_error("prefill: " + std::to_string(made) + " draft rows embedded, up to cell " + std::to_string(cell_before));
    }
    pw.layer = -1, pw.at = "waiting for the next pass's rows of the n-gram table";
    mark();
    const auto t_enq = std::chrono::steady_clock::now();
    // the next pass's rows (FNX_NGRAM=disk reads them, and a read can fail): its error waits until this pass has drained,
    // so no caller that survives it (the lab's worker) goes on beside a pass still running
    std::exception_ptr between_err;
    try {
        pw.pass.beside.get();
    } catch (...) {
        between_err = std::current_exception();
    }
    unsigned err = 0;
    pw.at = "waiting for the cards (did a flag between two of them get lost?)";
    each([&](int, CardBuf& b, const CardW&, Pf&) {
        for (;;) {
            const cudaError_t q = cudaStreamQuery(b.st);
            if (q == cudaSuccess) break;
            if (q != cudaErrorNotReady) ckc(q, "prefill sync");
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        unsigned e = 0;
        ckc(cudaMemcpy(&e, b.ring.err, 4, cudaMemcpyDeviceToHost), "err");
        err |= e;
    });
    pw.pass.launched = false, pw.at = "at its end";
    if (between_err && err) {
        try {
            std::rethrow_exception(between_err);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string(e.what()) + "; and in the same pass, prefill: ring error " + std::to_string(err));
        }
    }
    if (between_err) std::rethrow_exception(between_err);
    if (err) throw std::runtime_error("prefill: ring error " + std::to_string(err));
    const auto t_main = std::chrono::steady_clock::now();
    // ds41 WP5b: the last of two processes has read the pass's rows: the first may write their link slots again
    if (remote_prev()) remote_->chan.set_read(&remote_->chan.hdr()->pf_read, pf0 + (unsigned) nk);
    if (mtp_here() && draft8)
        for (int j = 0; j < nk; ++j) {
            use(j);
            const std::vector<int>& tokens = chunks[(size_t) j].tokens;
            for (int r0 = 0; r0 < C; r0 += MAXT) {
                const int T = std::min(MAXT, C - r0);
                std::vector<const float*> src;
                for (Pf* p : pf_) src.push_back(p->R + (size_t) r0 * D);
                std::vector<int> next(tokens.begin() + r0 + 1, tokens.begin() + r0 + T);
                next.push_back(r0 + T < C ? tokens[(size_t) (r0 + T)] : chunks[(size_t) j].after);
                draft_rows(src, T, next, pos0[(size_t) j] + r0);
                pw.watch.step();
            }
        }
    use(0);
    for (const PfChunk& c : chunks) history_.insert(history_.end(), c.tokens.begin(), c.tokens.end());
    pos_ += rows;
    static const bool timing = env_flag("FNX_PF_TIMING");
    if (timing) {
        std::fprintf(stderr, "prefill pass at %d: %d chunks, %d rows in %.1f ms (embed + upload %.1f ms, enqueued in %.1f ms, draft layer %.1f ms)",
                     pos_ - rows, nk, rows, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pass).count(),
                     std::chrono::duration<double, std::milli>(t_up - t_pass).count(),
                     std::chrono::duration<double, std::milli>(t_enq - t_pass).count(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_main).count());
        if (staging)
            for (int c = 0; c < NCARD; ++c)
                std::fprintf(stderr, "; card %d experts %zu MiB copied in, %zu MiB read in place", c, pf_[c]->staged >> 20, pf_[c]->in_place >> 20);
        std::fprintf(stderr, pass_watch_off ? "; without the watch\n" : "\n");
    }
}

}  // namespace fnx

FNX_CODE_MODULE
