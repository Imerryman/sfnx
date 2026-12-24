// ds41_kernels.hpp's kernels and launchers. Quantized dot products are ggml's (vecdotq.cuh: the MXFP4 table, dp4a);
// q8_1 rows are made as kernels.cu's k_quantize makes them.
#include "ds41_kernels.hpp"
#include "ds41_weights.cuh"
#include "ds41_routed_tiles.hpp"
#include "ds41_words.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "common.cuh"
#include "vecdotq.cuh"

namespace fnx::ds41 {

namespace {

constexpr unsigned FULL = 0xffffffffu;

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ds41 ") + what + ": " + cudaGetErrorString(e));
}
void need(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("ds41 " + what);
}
void need_rows(int T, const char* who) {
    need(T >= 1 && T <= TMAX, std::string(who) + ": " + std::to_string(T) + " rows (1.." + std::to_string(TMAX) + ")");
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL, v, o));
    return v;
}
// the reference's sigmoid (either sign's form: no overflow)
__device__ __forceinline__ float sigm(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}
// a warp's 32 values (one a lane) as a q8_1 block and its split twin (tq: the block's 32 values, td: its scale), each when given
__device__ __forceinline__ void q8_put(float v, block_q8_1* q, int8_t* tq, float* td) {
    const int lane = threadIdx.x & 31;
    const float amax = wmax(fabsf(v)), sum = wsum(v);
    const float d = amax / 127.0f;
    const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    if (q) {
        q->qs[lane] = qv;
        if (lane == 0) q->ds = make_half2(__float2half(d), __float2half(sum));
    }
    if (tq) {
        tq[lane] = qv;
        if (lane == 0) *td = __half2float(__float2half(d));
    }
}
// v[32] of every lane -> lane l returns the warp's sum of value l: a reduce-scatter in 31 shuffles, its tree the same
// wherever it runs (so a row's sums do not depend on which warp or block makes them). A step: lanes with bit H keep
// the upper H of their values (now at v[0 .. H)), the others the lower H, each adding its partner's
template <int H> __device__ __forceinline__ void scatter_step(float (&v)[32], int lane) {
    const bool up = lane & H;
#pragma unroll
    for (int i = 0; i < H; ++i) {
        const float keep = up ? v[i + H] : v[i];
        const float send = up ? v[i] : v[i + H];
        v[i] = keep + __shfl_xor_sync(FULL, send, H);
    }
}
__device__ __forceinline__ float wsum_scatter32(float (&v)[32]) {
    const int lane = threadIdx.x & 31;
    scatter_step<16>(v, lane);
    scatter_step<8>(v, lane);
    scatter_step<4>(v, lane);
    scatter_step<2>(v, lane);
    scatter_step<1>(v, lane);
    return v[0];
}

// The warp's sums of C values a lane, by halves (FNX_DS41_SUM_HALVES): a lane keeps one half of its values and gives its partner, O lanes off, the other.
// Lane l ends with the sum of value l >> (5 - log2 C), made in wsum's tree and so with its bits, by C + 4 - log2 C shuffles where wsum takes 5 C
// (O 8: of a group of 16 lanes, l >> (4 - log2 C))
template <int C, int O, int V>
__device__ __forceinline__ void sum_halves(float (&v)[V], int lane) {
    if constexpr (O > 0 && C > 1) {
        const bool up = lane & O;
#pragma unroll
        for (int i = 0; i < C / 2; ++i) {
            const float keep = up ? v[i + C / 2] : v[i], send = up ? v[i] : v[i + C / 2];
            v[i] = keep + __shfl_xor_sync(FULL, send, O);
        }
        sum_halves<C / 2, O / 2>(v, lane);
    } else if constexpr (O > 0) {
        v[0] += __shfl_xor_sync(FULL, v[0], O);
        sum_halves<1, O / 2>(v, lane);
    }
}
__host__ __device__ constexpr int two_up(int n) { return n <= 1 ? 1 : 2 * two_up((n + 1) / 2); }
__host__ __device__ constexpr int two_log(int n) { return n <= 1 ? 0 : 1 + two_log(n / 2); }
// the sums of a[A][B] over a group of G lanes (32, or 16: lane is the place in the group), put(i, j, sum) by one lane each
template <int G = 32, int FROM = 0, int A, int B, class Put>
__device__ __forceinline__ void each_sum(const float (&a)[A][B], int lane, Put put) {
    constexpr int ALL = A * B, LEFT = ALL - FROM < G ? ALL - FROM : G, V = two_up(LEFT), SH = two_log(G) - two_log(V);
    float v[V];
#pragma unroll
    for (int i = 0; i < V; ++i) v[i] = i < LEFT ? a[(FROM + i) / B][(FROM + i) % B] : 0.0f;
    sum_halves<V, G / 2>(v, lane);
    const int at = FROM + (lane >> SH);
    if (!(lane & ((1 << SH) - 1)) && at < ALL) put(at / B, at % B, v[0]);
    if constexpr (FROM + G < ALL) each_sum<G, FROM + G>(a, lane, put);
}

// ---------------------------------------------------------------- the hyper-connections
constexpr int HC_THREADS = 512, HC_SLOTS = HC_THREADS / 64;   // rows side by side in a share: two warps (64 columns) a row
constexpr int HC_V = 2 + HC_MIX;                              // a (share, row)'s sums: X'^2, z^2, the 24 dots
constexpr int HC_SQ = 0, HC_ZSQ = 1, HC_DOT = 2;
constexpr int HC_PART0 = 32;                                  // the scratch: [0] the barrier's counter, then the sums
constexpr int HC_SPW = HC_SHARES / (HC_THREADS / 32);         // shares a warp adds in the mixes' sums
static_assert(HC_V <= 32 && HC_SLOTS * 64 == HC_THREADS, "a row's sums in one warp's lanes");
static_assert(HC_SPW * (HC_THREADS / 32) == HC_SHARES, "the shares split evenly over the warps");

struct HcArgs {
    float* R;
    float* mix;
    const float* y;
    int ys;
    const float* fn;
    const float* scale;
    const float* base;
    const float* norm;
    float* x;
    block_q8_1* xq;
    int8_t* tq;
    float* td;
    float* tap;
    float* part;     // [T][HC_SHARES][HC_V]
    unsigned* bar;
    unsigned* err;
    int T;
    float eps, hc_eps;
    bool once;       // fn as ds41_weights.cuh's matrix() reads it
};

// the barrier's counter runs modulo bar_mod(g), a multiple of the grid size g, so every barrier's g arrivals stay in one
// generation across the wrap (as hc.cuh's grid_sync: the same protocol, its own counter). False: it ran out, and some block may still be at what it was to have done by now (err: bit 4)
__host__ __device__ constexpr unsigned bar_mod(unsigned g) { return 0xffffffffu / g * g; }
__device__ __forceinline__ bool grid_sync(unsigned* bar, unsigned* err, unsigned g, long long limit = 2000000000LL) {
    __shared__ bool all;
    __syncthreads();
    if (threadIdx.x == blockDim.x - 1) {
        all = true;
        __threadfence();
        const unsigned mod = bar_mod(g);
        const unsigned old = atomicInc(bar, mod - 1u), base = old - old % g;
        const long long t0 = clock64();
        for (;;) {
            const unsigned cur = *(volatile unsigned*) bar;
            if ((cur >= base ? cur - base : cur + (mod - base)) >= g) break;
            if (clock64() - t0 > limit) {
                atomicOr(err, 4u);
                all = false;
                break;
            }
            __nanosleep(64);
        }
        __threadfence();
    }
    __syncthreads();
    return all;
}

// the pending write of one column of a row: X'[k] = post[k] y + sum_j comb[j][k] X[j] (the reference's order)
__device__ __forceinline__ void hc_fold(float (&X)[HC], const float* m, float y) {
    float nx[HC];
#pragma unroll
    for (int k = 0; k < HC; ++k) {
        float v = m[MIX_POST + k] * y;
#pragma unroll
        for (int j = 0; j < HC; ++j) v += m[MIX_COMB + HC * j + k] * X[j];
        nx[k] = v;
    }
#pragma unroll
    for (int k = 0; k < HC; ++k) X[k] = nx[k];
}
// the read's collapse of one column: sum_k pre[k] X[k]
__device__ __forceinline__ float hc_collapse(const float* pre, const float (&X)[HC]) {
    float z = 0.0f;
#pragma unroll
    for (int k = 0; k < HC; ++k) z += pre[k] * X[k];
    return z;
}

// a row's mixing numbers (lane j < 24 holding m_j) to its mix state, lane j its value j: the reference's
// hc_split_sinkhorn, its sums in its order and IEEE divisions. pre and post in lanes 0-7; comb in lanes 8-23 (source j:
// lanes 8 + 4 j .. 8 + 4 j + 3), a softmax over each source, + eps, then each destination column over its sources and
// 19 rounds of rows then columns, a lane its own value, the sums by shuffles. (Every lane holding the whole 4 x 4 and
// normalizing it by reciprocals measured slower: a boundary of one row 13.8 -> 22.5 us.) Every lane takes part
template <bool LOOP = false>
__device__ __forceinline__ float hc_split(float mv, const float* scale, const float* base, float hc_eps) {
    const int lane = threadIdx.x & 31;
    float c = lane >= 8 && lane < 24 ? mv * scale[2] + base[lane] : 0.0f;
    const int rb = lane & ~3, cb = 8 + (lane & 3);
    auto row_v = [&](float v, int i) { return __shfl_sync(FULL, v, rb + i); };
    auto col_v = [&](float v, int i) { return __shfl_sync(FULL, v, cb + 4 * i); };
    const float mx = fmaxf(fmaxf(row_v(c, 0), row_v(c, 1)), fmaxf(row_v(c, 2), row_v(c, 3)));
    c = expf(c - mx);
    c = __fdiv_rn(c, ((row_v(c, 0) + row_v(c, 1)) + row_v(c, 2)) + row_v(c, 3)) + hc_eps;
    const auto round = [&](bool rows) {
        if (rows) c = __fdiv_rn(c, (((hc_eps + row_v(c, 0)) + row_v(c, 1)) + row_v(c, 2)) + row_v(c, 3));
        c = __fdiv_rn(c, (((hc_eps + col_v(c, 0)) + col_v(c, 1)) + col_v(c, 2)) + col_v(c, 3));
    };
    if constexpr (LOOP) {
#pragma unroll 1
        for (int it = 0; it < SINKHORN; ++it) round(it > 0);
    } else
        for (int it = 0; it < SINKHORN; ++it) round(it > 0);
    if (lane < 4) return sigm(mv * scale[0] + base[lane]) + hc_eps;
    if (lane < 8) return 2.0f * sigm(mv * scale[1] + base[lane]);
    return c;
}

// WALK: the grid is short of HC_SHARES and each block takes shares blockIdx.x + k * gridDim.x in turn. PART: 0 all of it; 1 up to the
// barrier, 2 from there on (HC_APART): what the second needs of the first is in memory, the rows' old pre behind the sums (the mixes are
// written over it while other blocks still read)
// LOOP: the 20 rounds of the mixes as a loop, not one after the other in the code, and fn's addresses not worked out number by number (FNX_DS41_SMALL_CODE)
template <bool WALK, int PART = 0, bool LOOP = false>
__global__ void __launch_bounds__(HC_THREADS, 1) k_hc(HcArgs a) {
    __shared__ float fs[HC_MIX * HC * HC_COLS];   // the share's columns of fn: [mix][stream][column]
    __shared__ float red[TMAX][2][HC_V];          // a row's sums from each of its two warps
    __shared__ float pre0[TMAX][HC];              // the rows' pre as this boundary found it: the read's
    __shared__ float msum[HC_THREADS / 32][32];   // the mixes' sums: each warp's shares
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, slot = warp >> 1, half = warp & 1;
    const int T = a.T;
    const bool mixing = a.fn != nullptr, reading = a.norm != nullptr, writing = a.y != nullptr;
    const unsigned grid = WALK ? gridDim.x : (unsigned) HC_SHARES;
    float* kept = a.part + (size_t) T * HC_SHARES * HC_V;   // [T][HC]
    if (reading)
        for (int i = tid; i < T * HC; i += HC_THREADS) {
            const float v = PART == 2 ? kept[i] : a.mix[(size_t) (i / HC) * HC_MIX + MIX_PRE + i % HC];
            pre0[i / HC][i % HC] = v;
            if (PART == 1 && blockIdx.x == 0) kept[i] = v;
        }
    if (PART == 2) __syncthreads();
    // ---------------- the shares' columns: the write, the tap, every row's sums
    if (PART != 2) for (int s = blockIdx.x; s < HC_SHARES; s += grid) {
        if (s != (int) blockIdx.x) __syncthreads();   // the last share's sums are out of red, fs is free
        const int e0 = s * HC_COLS;
        if (mixing) {
            if constexpr (LOOP) {   // the same numbers from one address: a thread's lie two mixing numbers apart
                static_assert(HC_THREADS == 2 * HC * HC_COLS, "a thread has one column of one stream, for every other mixing number");
                const float* from = a.fn + (size_t) (tid / (HC * HC_COLS)) * D + tid / HC_COLS % HC * N + e0 + tid % HC_COLS;
#pragma unroll
                for (int m = 0; m < HC_MIX / 2; ++m) fs[m * HC_THREADS + tid] = matrix(from + (size_t) m * 2 * D, a.once);
            } else
                for (int i = tid; i < HC_MIX * HC * HC_COLS; i += HC_THREADS) {
                    const int m = i / (HC * HC_COLS), k = i / HC_COLS % HC, c = i % HC_COLS;
                    fs[i] = matrix(a.fn + (size_t) m * D + k * N + e0 + c, a.once);
                }
        }
        __syncthreads();
        const int c = half * 32 + lane, e = e0 + c;
        for (int t = slot; t < T; t += HC_SLOTS) {
            float* Rt = a.R + (size_t) t * D;
            float X[HC];
#pragma unroll
            for (int k = 0; k < HC; ++k) X[k] = Rt[k * N + e];
            if (writing) {
                hc_fold(X, a.mix + (size_t) t * HC_MIX, a.y[(size_t) t * a.ys + e]);
#pragma unroll
                for (int k = 0; k < HC; ++k) Rt[k * N + e] = X[k];
            }
            if (a.tap) a.tap[(size_t) t * N + e] = (((X[0] + X[1]) + X[2]) + X[3]) * 0.25f;
            if (mixing || reading) {
                float v[32];
#pragma unroll
                for (int i = 0; i < 32; ++i) v[i] = 0.0f;
                if (mixing) {
                    float sq = 0.0f;
#pragma unroll
                    for (int k = 0; k < HC; ++k) sq += X[k] * X[k];
                    v[HC_SQ] = sq;
#pragma unroll
                    for (int m = 0; m < HC_MIX; ++m) {
                        float d = 0.0f;
#pragma unroll
                        for (int k = 0; k < HC; ++k) d += fs[(m * HC + k) * HC_COLS + c] * X[k];
                        v[HC_DOT + m] = d;
                    }
                }
                if (reading) {
                    const float z = hc_collapse(pre0[t], X);
                    v[HC_ZSQ] = z * z;
                }
                const float tot = wsum_scatter32(v);
                if (lane < HC_V) red[t][half][lane] = tot;
            }
        }
        if (!mixing && !reading) continue;
        __syncthreads();
        for (int i = tid; i < T * HC_V; i += HC_THREADS) {
            const int t = i / HC_V, j = i % HC_V;
            a.part[((size_t) t * HC_SHARES + s) * HC_V + j] = red[t][0][j] + red[t][1][j];
        }
    }
    if (PART == 1 || (!mixing && !reading)) return;
    if (PART == 0 && !grid_sync(a.bar, a.err, grid)) return;   // (some share's sums may not be there: the card is flagged, and nobody takes what comes of this window)
    // ---------------- the read: each row's scale from every share's z^2 (summed in share order, the same in every
    // block), then this block's columns of x and xq from the X' it left
    if (reading)
        for (int s = blockIdx.x; s < HC_SHARES; s += grid) {
            const int e0 = s * HC_COLS;
            for (int it = warp; it < T * 2; it += HC_THREADS / 32) {
                const int t = it >> 1, b = it & 1;
                float zs = 0.0f;
                for (int q = lane; q < HC_SHARES; q += 32) zs += __ldcg(a.part + ((size_t) t * HC_SHARES + q) * HC_V + HC_ZSQ);
                zs = wsum(zs);
                const float rs = rsqrtf(zs / (float) N + a.eps);
                const int e = e0 + b * 32 + lane;
                const float* Rt = a.R + (size_t) t * D;
                float X[HC];
#pragma unroll
                for (int k = 0; k < HC; ++k) X[k] = Rt[k * N + e];
                const float xv = hc_collapse(pre0[t], X) * (rs * a.norm[e]);
                if (a.x) a.x[(size_t) t * N + e] = xv;
                if (a.xq) {
                    const size_t qb = (size_t) t * (N / 32) + e0 / 32 + b;
                    q8_put(xv, a.xq + qb, a.tq ? a.tq + (size_t) t * N + e0 + b * 32 : nullptr, a.td ? a.td + qb : nullptr);
                }
            }
        }
    // ---------------- the mixes: a block a row. Its sums over the shares: warp w adds shares 5 w .. 5 w + 4, a lane a
    // mixing number, then warp 0 the warps' in order (the same tree for any T or grid). Then pre and post in lanes 0-7,
    // comb in lanes 8-23 (source j: lanes 8 + 4 j .. 8 + 4 j + 3), Sinkhorn by shuffles
    if (mixing)
        for (int t = blockIdx.x; t < T; t += grid) {
            float acc = 0.0f;
            if (lane < HC_V)
#pragma unroll
                for (int q = HC_SPW * warp; q < HC_SPW * (warp + 1); ++q) acc += __ldcg(a.part + ((size_t) t * HC_SHARES + q) * HC_V + lane);
            msum[warp][lane] = acc;
            __syncthreads();
            if (warp == 0) {
                float tot = 0.0f;
                if (lane < HC_V)
                    for (int w = 0; w < HC_THREADS / 32; ++w) tot += msum[w][lane];
                const float sq = __shfl_sync(FULL, tot, HC_SQ);
                const float mv = __shfl_sync(FULL, tot, (HC_DOT + lane) & 31) * rsqrtf(sq / (float) D + a.eps);
                const float v = hc_split<LOOP>(mv, a.scale, a.base, a.hc_eps);
                if (lane < HC_MIX) a.mix[(size_t) t * HC_MIX + lane] = v;
            }
            __syncthreads();
        }
}

// every row's four streams the embedding row, pre the identity collapse (stream 0), post and comb 0 until computed
__global__ void k_hc_init(const float* emb, float* R, float* mix) {
    const int t = blockIdx.y;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < N; e += gridDim.x * blockDim.x) {
        const float v = emb[(size_t) t * N + e];
#pragma unroll
        for (int k = 0; k < HC; ++k) R[(size_t) t * D + k * N + e] = v;
    }
    if (blockIdx.x == 0 && threadIdx.x < HC_MIX) mix[(size_t) t * HC_MIX + threadIdx.x] = threadIdx.x == MIX_PRE ? 1.0f : 0.0f;
}

// ---------------------------------------------------------------- Engram's gate
constexpr int EG_THREADS = 1024, EG_PER = N / EG_THREADS;
static_assert(N % EG_THREADS == 0, "a row's columns split evenly over the threads");

// SHARE: kv is this card's share of the row, the others' come as words (engram_send)
template <bool SHARE>
__global__ void __launch_bounds__(EG_THREADS) k_engram(float* R, const float* mix, const float* y, int ys, const float* kv, int kvs,
                                                      const float* gw, float eps, EngramShare s) {
    __shared__ float red[EG_THREADS / 32][3 * HC];
    __shared__ float gate[HC];
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float* Rt = R + (size_t) t * D;
    const float* kt = kv + (size_t) t * kvs;
    const int len = SHARE ? EG_WIDTH / s.count : 0, lo = SHARE ? s.card * len : 0;
    Patience patience(s.err);
    const auto value = [&](int j) {   // (each j once; a warp's 32 lie in one card's share)
        if constexpr (SHARE) {
            if (j >= lo && j < lo + len) return kt[j - lo];
            float2 v = make_float2(0.0f, 0.0f);   // two neighbours a word: the first takes it for both
            if (!(lane & 1)) v = take_pair(s.in + ((size_t) t * EG_WIDTH + j) / 2, patience);
            const float second = __shfl_xor_sync(FULL, v.y, 1);
            return lane & 1 ? second : v.x;
        } else return kt[j];
    };
    float X[EG_PER][HC];
    float val[EG_PER];
    float p[3 * HC];   // a stream's dot, its sum of squares, its key's sum of squares
#pragma unroll
    for (int j = 0; j < 3 * HC; ++j) p[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < EG_PER; ++i) {
        const int e = tid + i * EG_THREADS;
#pragma unroll
        for (int k = 0; k < HC; ++k) X[i][k] = Rt[k * N + e];
        if (y) hc_fold(X[i], mix + (size_t) t * HC_MIX, y[(size_t) t * ys + e]);
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            const float h = X[i][k], key = value(k * N + e);
            p[3 * k] += h * gw[k * N + e] * key;
            p[3 * k + 1] += h * h;
            p[3 * k + 2] += key * key;
        }
        if constexpr (SHARE) val[i] = value(HC * N + e);
    }
#pragma unroll
    for (int j = 0; j < 3 * HC; ++j) {
        const float v = wsum(p[j]);
        if (lane == 0) red[warp][j] = v;
    }
    __syncthreads();
    if (tid < HC) {
        float d = 0.0f, hh = 0.0f, kk = 0.0f;
        for (int w = 0; w < EG_THREADS / 32; ++w) {
            d += red[w][3 * tid];
            hh += red[w][3 * tid + 1];
            kk += red[w][3 * tid + 2];
        }
        const float v = __fdiv_rn(d, __fsqrt_rn(hh / (float) N + eps) * __fsqrt_rn(kk / (float) N + eps) * __fsqrt_rn((float) N));
        gate[tid] = sigm(copysignf(__fsqrt_rn(fmaxf(fabsf(v), 1e-6f)), v));
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < EG_PER; ++i) {
        const int e = tid + i * EG_THREADS;
        if constexpr (!SHARE) val[i] = kt[HC * N + e];
#pragma unroll
        for (int k = 0; k < HC; ++k) Rt[k * N + e] = X[i][k] + gate[k] * val[i];
    }
}
__global__ void k_engram_send(EngramShare s, const float* own, int T) {
    const int len = EG_WIDTH / 2 / s.count, lo = s.card * len;
    Patience patience(s.err);
    if (!blockIdx.x) put_turns(s.turns, s.card, s.count, 0);   // this card's gate of the window before is through with its words
    take_turns(s.turns, s.card, s.count, 0, patience);
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < T * len; e += gridDim.x * blockDim.x) {
        const float2 v = reinterpret_cast<const float2*>(own)[e];
        const size_t at = (size_t) (e / len) * (EG_WIDTH / 2) + lo + e % len;
        for (int k = 1; k < s.count; ++k) put_pair(s.peer[(s.card + k) % s.count] + at, v.x, v.y, s.err);
    }
}

// ---------------------------------------------------------------- the router
// 4 logit rows a block, two warps a row (8 rows a block was 48 blocks: 24 us at one row for the 7.9 MB of weights)
constexpr int RT_THREADS = 256, RT_WPR = 2, RT_ROWS = RT_THREADS / 32 / RT_WPR;
constexpr int RT_NC = N / 4 / 32 / RT_WPR;                                        // 20 float4 of weights a lane
constexpr int RT_CHUNKS = TMAX / JOB_ROWS;
static_assert(N % (4 * 32 * RT_WPR) == 0, "the router's lanes");
// ds41 WP11: the router's kernels are templated on the experts (NE) and picks a row (TK): the trunk's 384 / 6 and
// DSpark's 128 / 3 (route's nexp, topk); a grid of NE / RT_ROWS blocks (96 for the trunk's, 32 for DSpark's)
template <int NE, int TK> struct RtShape {
    static constexpr int BLOCKS = NE / RT_ROWS, PICKS = TMAX * TK;
    static_assert(NE % RT_ROWS == 0 && NE % 32 == 0 && NE / 32 <= 32 && TK >= 1 && TK <= 32, "the router's rows, lanes and picks");
};
static_assert(TMAX % JOB_ROWS == 0, "an expert's picks in whole jobs");

struct RouteArgs {
    const void* W;       // F32, or BF16 (k_route's HALF)
    const float* x;
    const float* bias;
    float scale;
    const int* slot_of;
    float* logits;
    float* soft;         // sqrt(softplus(logits)), made with them; null: by the last block (k_route's SMALL)
    int* topi;
    float* topw;
    Job* jobs;
    int* njobs;
    unsigned* gmask;
    int* ncpu;
    unsigned* counter;
    char* base;          // the mailbox (null: not the lead card)
    cpu::MbLayout L;
    const int4* xq;
    const unsigned* tag;
    int call, layer;
    int T;
    bool once;           // RouteW::once
    const unsigned* err;   // Publish::err
    bool one_fence;        // Publish::one_fence
};

__device__ __forceinline__ bool in_vram(const int* slot_of, int e) { return !slot_of || slot_of[e] >= 0; }
__device__ __forceinline__ float sqrt_softplus(float l) { return __fsqrt_rn(l > 20.0f ? l : log1pf(expf(l))); }

// a row's K best experts by sqrt(softplus(logit)) + bias, a warp's work: their ids, the first term (their weight) and the sum
template <int NE, int K, bool SOFT = false>   // SOFT: logits has the first term
__device__ __forceinline__ void route_top(const float* logits, const float* bias, int lane, int* ids, float* sv, float* vv) {
    float s[NE / 32], v[NE / 32];
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) {
        const int e = lane + 32 * i;
        s[i] = SOFT ? __ldcg(logits + e) : sqrt_softplus(__ldcg(logits + e));
        v[i] = s[i] + bias[e];
    }
    unsigned taken = 0;
#pragma unroll 1
    for (int k = 0; k < K; ++k) {
        float bv = 0.0f, bs = 0.0f;
        int bi = NE;
#pragma unroll
        for (int i = 0; i < NE / 32; ++i)
            if (!(taken >> i & 1u) && (bi == NE || v[i] > bv)) bv = v[i], bs = s[i], bi = lane + 32 * i;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(FULL, bv, o), os = __shfl_xor_sync(FULL, bs, o);
            const int oi = __shfl_xor_sync(FULL, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bs = os, bi = oi;
        }
        if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
        ids[k] = bi;
        sv[k] = bs;
        vv[k] = bv;
    }
}

// the last block: the selection (a warp a row), the picks' places among their expert's picks (in pick order), the jobs
// and the entries, the request
// f(i) for i from `from` below `to`: as the compiler likes it, or (ONE) once in the code. Most of route_block's loops go round once at most, and it does not know
template <bool ONE, class F>
__device__ __forceinline__ void steps(int from, int to, int by, F f) {
    if constexpr (ONE) {
#pragma unroll 1
        for (int i = from; i < to; i += by) f(i);
    } else
        for (int i = from; i < to; i += by) f(i);
}
// SMALL: the same steps in less code (FNX_DS41_SMALL_CODE; RouteArgs::soft)
template <int NE, int TK, bool SMALL = false>
__device__ void route_block(const RouteArgs& a) {
    constexpr int RT_PICKS = RtShape<NE, TK>::PICKS;
    __shared__ int ex[RT_PICKS];          // the picks' experts, t * TK + k
    __shared__ float pw[RT_PICKS];        // their weights
    __shared__ int rank[RT_PICKS];        // the pick's place among its expert's picks
    __shared__ int cnt[NE];               // picks of each expert
    __shared__ int jof[NE][RT_CHUNKS];    // the job of each JOB_ROWS of an expert's picks (in VRAM), [0]: its entry (cold)
    __shared__ int nj, ne;
    __shared__ uint32_t seq;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, T = a.T, P = T * TK;
    steps<SMALL>(warp, T, RT_THREADS / 32, [&](int t) {
        int ids[TK];
        float sv[TK], vv[TK];
        route_top<NE, TK, SMALL>((SMALL ? a.soft : a.logits) + (size_t) t * NE, a.bias, lane, ids, sv, vv);
        if constexpr (SMALL) {   // a lane a pick: every lane has all of them, and the division stands here once
            float sum = 1e-20f, s = 0.0f;
            int id = 0;
#pragma unroll
            for (int k = 0; k < TK; ++k) {
                sum += sv[k];
                if (lane == k) id = ids[k], s = sv[k];
            }
            if (lane < TK) {
                const int p = t * TK + lane;
                const float w = __fdiv_rn(s, sum) * a.scale;
                a.topi[p] = ex[p] = id;
                a.topw[p] = pw[p] = w;
            }
        } else if (lane == 0) {
            float sum = 1e-20f;
            for (int k = 0; k < TK; ++k) sum += sv[k];
            for (int k = 0; k < TK; ++k) {
                const int p = t * TK + k;
                const float w = __fdiv_rn(sv[k], sum) * a.scale;
                a.topi[p] = ids[k];
                a.topw[p] = w;
                ex[p] = ids[k];
                pw[p] = w;
            }
        }
    });
    steps<SMALL>(tid, NE, RT_THREADS, [&](int i) { cnt[i] = 0; });
    if (tid == 0) seq = a.base ? *a.tag * 64u + (uint32_t) a.call : 0u;
    __syncthreads();
    // each pick's place among its expert's picks: 32 picks at a time in order, an expert's picks in one step by match
    if (warp == 0)
        steps<SMALL>(0, P, 32, [&](int p0) {
            const int p = p0 + lane;
            const bool on = p < P;
            const int e = on ? ex[p] : -1 - lane;
            const unsigned peers = __match_any_sync(FULL, e);
            if (on) rank[p] = cnt[e] + __popc(peers & ((1u << lane) - 1u));
            __syncwarp();
            if (on && (peers >> lane) == 1u) cnt[e] += __popc(peers);   // the expert's last pick in the step
            __syncwarp();
        });
    __syncthreads();
    // jobs numbered by their first pick, entries by their expert's first pick
    if (warp == 0) {
        int jn = 0, en = 0;
        const unsigned lt = (1u << lane) - 1u;
        steps<SMALL>(0, P, 32, [&](int p0) {
            const int p = p0 + lane;
            const bool on = p < P;
            const int e = on ? ex[p] : 0, r = on ? rank[p] : 1;
            const bool vram = on && in_vram(a.slot_of, e);
            const bool js = vram && r % JOB_ROWS == 0, es = on && !vram && r == 0;
            const unsigned bj = __ballot_sync(FULL, js), be = __ballot_sync(FULL, es);
            if (js) jof[e][r / JOB_ROWS] = jn + __popc(bj & lt);
            if (es) jof[e][0] = en + __popc(be & lt);
            jn += __popc(bj);
            en += __popc(be);
        });
        if (lane == 0) {
            nj = jn;
            ne = en;
        }
    }
    __syncthreads();
    cpu::MbReqHead* req = a.base ? a.L.req(a.base, a.L.slot_of(seq)) : nullptr;
    const bool publish = req && ne > 0;
    bool wrote = false;   // this thread wrote some of the request
    steps<SMALL>(tid, P, RT_THREADS, [&](int p) {
        const int e = ex[p], r = rank[p], t = p / TK;
        if (in_vram(a.slot_of, e)) {
            Job& jb = a.jobs[jof[e][r / JOB_ROWS]];
            const int s = r % JOB_ROWS;
            jb.y[s] = t;
            jb.out[s] = p;
            if (s == 0) {
                jb.w = e;
                jb.n = min(JOB_ROWS, cnt[e] - r);
            }
        } else if (publish) {
            cpu::MbEnt* m = a.L.ent(req) + jof[e][0];
            m->row[r] = (uint8_t) t;
            m->w[r] = pw[p];
            if (r == 0) {
                m->expert = e;
                m->n = cnt[e];
            }
            wrote = true;
        }
    });
    steps<SMALL>(tid, T, RT_THREADS, [&](int t) {
        unsigned m = 0;
        for (int k = 0; k < TK; ++k)
            if (in_vram(a.slot_of, ex[t * TK + k])) m |= 1u << k;
        a.gmask[t] = m;
    });
    if (tid == 0) {
        *a.njobs = nj;
        *a.ncpu = ne;
        if (publish) {
            req->layer = (uint16_t) a.layer;
            req->nrows = (uint16_t) T;
            req->nent = (uint16_t) ne;
            req->flags = 0;
        }
    }
    if (publish) {
        // every write of the request before the sequence number, at system scope: the threads that wrote entries fence
        // (the other blocks' q8_1 rows were fenced before their counter), then thread 0 after the head
        if (wrote && !a.one_fence) __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            if (!a.one_fence) __threadfence_system();
            asm volatile("st.release.sys.u32 [%0], %1;" ::"l"(&req->seq), "r"(seq) : "memory");
        }
    }
    if (tid == 0) *a.counter = 0u;
}

__global__ void k_narrow(const unsigned* W, size_t n, uint16_t* to, unsigned* lost) {
    unsigned bad = 0;
    for (size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) to[e] = (uint16_t) (W[e] >> 16), bad += (W[e] & 0xffffu) != 0;
    if (bad) atomicAdd(lost, bad);
}

struct FetchArgs {
    unsigned* dst[FETCHES];
    const unsigned* host[FETCHES];
    unsigned end[FETCHES];   // words up to the end of piece i
    int n;
};
__global__ void k_fetch(FetchArgs a) {
    int i = 0;
    for (unsigned e = blockIdx.x * blockDim.x + threadIdx.x; e < a.end[a.n - 1]; e += gridDim.x * blockDim.x) {
        while (e >= a.end[i]) ++i;
        const unsigned at = e - (i ? a.end[i - 1] : 0u);
        a.dst[i][at] = a.host[i][at];
    }
}

__global__ void k_top_experts(const float* logits, const float* bias, float scale, int T, int* topi, float* topw) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    int ids[TOPK];
    float sv[TOPK], vv[TOPK];
    route_top<NEXP, TOPK>(logits + (size_t) t * NEXP, bias, lane, ids, sv, vv);
    if (lane) return;
    float sum = 1e-20f;
    for (int k = 0; k < TOPK; ++k) sum += sv[k];
    for (int k = 0; k < TOPK; ++k) topi[t * TOPK + k] = ids[k], topw[t * TOPK + k] = __fdiv_rn(sv[k], sum) * scale;
}

// four columns of a weight row, as they are or by the high halves of their values
__device__ __forceinline__ float4 weights4(const float4& v) { return v; }
__device__ __forceinline__ float4 weights4(const uint2& v) {
    return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
}
// this block's RT_ROWS rows of the logits: W . x, for T rows; ratio: x's columns scaled first, or null. Q: float4, or uint2 for W as BF16
template <int NE, class Q = float4>
__device__ __forceinline__ void route_logits(const void* W, const float* x, const float* ratio, int T, float* logits, float* soft = nullptr, bool once = false) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rw = warp / RT_WPR, hf = warp % RT_WPR;
    __shared__ float rsum[TMAX][RT_THREADS / 32];
    {
        const int row = blockIdx.x * RT_ROWS + rw;
        const Q* w4 = static_cast<const Q*>(W) + (size_t) row * (N / 4) + hf * RT_NC * 32;
        Q wv[RT_NC];
#pragma unroll
        for (int i = 0; i < RT_NC; ++i) {
            if constexpr (std::is_same_v<Q, uint2>) wv[i] = once ? weight8(w4 + i * 32 + lane, true) : __ldg(w4 + i * 32 + lane);
            else wv[i] = __ldg(w4 + i * 32 + lane);
        }
        // two rows at a time (their loads side by side); a row's sum in the same order whichever it is paired with
#pragma unroll 1
        for (int t = 0; t < T; t += 2) {
            const bool two = t + 1 < T;
            const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * N) + hf * RT_NC * 32;
            const float4* y4 = two ? x4 + N / 4 : x4;
            float p = 0.0f, q = 0.0f;
#pragma unroll
            for (int i = 0; i < RT_NC; ++i) {
                float4 b = x4[i * 32 + lane], d = y4[i * 32 + lane];
                if (ratio) {
                    const float4 q4 = __ldg(reinterpret_cast<const float4*>(ratio) + (hf * RT_NC + i) * 32 + lane);
                    b.x *= q4.x, b.y *= q4.y, b.z *= q4.z, b.w *= q4.w;
                    d.x *= q4.x, d.y *= q4.y, d.z *= q4.z, d.w *= q4.w;
                }
                const float4 w = weights4(wv[i]);
                p += w.x * b.x + w.y * b.y + w.z * b.z + w.w * b.w;
                q += w.x * d.x + w.y * d.y + w.z * d.z + w.w * d.w;
            }
            p = wsum(p);
            q = wsum(q);
            if (lane == 0) {
                rsum[t][warp] = p;
                if (two) rsum[t + 1][warp] = q;
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < T * RT_ROWS; i += RT_THREADS) {
        const int t = i / RT_ROWS, r = i % RT_ROWS;
        const size_t at = (size_t) t * NE + blockIdx.x * RT_ROWS + r;
        const float v = rsum[t][r * RT_WPR] + rsum[t][r * RT_WPR + 1];
        logits[at] = v;
        if (soft) soft[at] = sqrt_softplus(v);
    }
}

template <int NE, int TK, bool HALF = false, bool SMALL = false>
__global__ void __launch_bounds__(RT_THREADS) k_route(RouteArgs a) {
    const int tid = threadIdx.x, T = a.T;
    // the request's q8_1 rows of x: this block's share of them into the call's slot (whether or not a cold expert
    // comes: the host reads them only after req.seq). Not once the card has flagged anything: the host may still be at a request that the card has given up on, in the same slot, and it tells a slot
    // written again by a number that comes last. The flag stays, so the last block finds it if any other thread has, and asks for nothing
    const auto flagged = [&] { return a.err && *static_cast<const volatile unsigned*>(a.err); };
    bool wrote = false;   // this thread wrote some of the rows: it fences them at system scope before the counter
    if (a.base && !flagged()) {
        const uint32_t seq = *a.tag * 64u + (uint32_t) a.call;
        int4* dst = reinterpret_cast<int4*>(a.L.q8(a.L.req(a.base, a.L.slot_of(seq))));
        const int n16 = T * (int) (a.L.q8_row() / 16);
        const int i0 = (int) ((long long) n16 * blockIdx.x / gridDim.x), i1 = (int) ((long long) n16 * (blockIdx.x + 1) / gridDim.x);
        for (int i = i0 + tid; i < i1; i += RT_THREADS) dst[i] = a.xq[i], wrote = true;
    }
    route_logits<NE, std::conditional_t<HALF, uint2, float4>>(a.W, a.x, nullptr, T, a.logits, SMALL ? a.soft : nullptr, SMALL && a.once);
    __shared__ bool last;
    if (a.one_fence) {   // (behind the barrier: so it stands for the whole block)
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            last = atomicAdd(a.counter, 1u) == gridDim.x - 1;
            __threadfence();
        }
    } else {
        if (wrote) __threadfence_system();
        else __threadfence();
        __syncthreads();
        if (tid == 0) last = atomicAdd(a.counter, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    __shared__ bool ask;
    if (tid == 0) ask = !flagged();
    __syncthreads();
    RouteArgs r = a;
    if (!ask) r.base = nullptr;
    route_block<NE, TK, SMALL>(r);
}

// ---------------------------------------------------------------- a guess at the next layer's cold experts
// The next layer's router over this layer's rows: what a layer adds to them is small, so most of its picks are the ones the
// next layer will make. The last block takes each row's picks and how far each stands above the first one not taken (what the
// rows would have to change by to lose it), and tells the host the cold experts with the most of that.
struct HintArgs {
    const float *W, *bias, *x, *ratio;
    const int* slot_of;
    float* logits;
    unsigned* counter;
    const unsigned* tag;
    Hint* out;
    int layer, T;
};
__global__ void __launch_bounds__(RT_THREADS) k_hint(HintArgs a) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    route_logits<NEXP>(a.W, a.x, a.ratio, a.T, a.logits);
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(a.counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    __shared__ float sure[NEXP];
    for (int e = tid; e < NEXP; e += RT_THREADS) sure[e] = 0.0f;
    __syncthreads();
    for (int t = warp; t < a.T; t += RT_THREADS / 32) {
        int ids[TOPK + 1];
        float sv[TOPK + 1], vv[TOPK + 1];
        route_top<NEXP, TOPK + 1>(a.logits + (size_t) t * NEXP, a.bias, lane, ids, sv, vv);
        if (lane < TOPK && a.slot_of[ids[lane]] < 0) atomicAdd(&sure[ids[lane]], vv[lane] - vv[TOPK] + 1e-6f);
    }
    __syncthreads();
    if (warp == 0) {
        int n = 0;
        for (; n < Hint::MOST; ++n) {
            float bv = 0.0f;
            int bi = NEXP;
#pragma unroll
            for (int i = 0; i < NEXP / 32; ++i)
                if (sure[lane + 32 * i] > bv) bv = sure[lane + 32 * i], bi = lane + 32 * i;
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(FULL, bv, o);
                const int oi = __shfl_xor_sync(FULL, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
            }
            if (bi == NEXP) break;
            if ((bi & 31) == lane) sure[bi] = 0.0f;
            if (lane == 0) a.out->expert[n] = (uint16_t) bi;
            __syncwarp();
        }
        if (lane == 0) {
            a.out->layer = (uint16_t) a.layer;
            a.out->n = (uint16_t) n;
            *a.counter = 0u;
            __threadfence_system();
            asm volatile("st.release.sys.u32 [%0], %1;" ::"l"(&a.out->seq), "r"(*a.tag * 64u + (unsigned) a.layer) : "memory");
        }
    }
}

// ---------------------------------------------------------------- the experts' gate|up, h, and down
// A weight row's 32-value block decoded once for every row of a job: its int8 values in dp4a's order (values 4 l ..
// 4 l + 3 against the activation block's int l) and its scale
struct WBlk {
    int v[8];
    float d;
};
// MXFP4: the E8M0 exponent, then value j in the low nibble of byte j and j + 16 in its high nibble (ggml's table holds
// E2M1 x 2, hence the half), as llama.cpp's vec_dot_mxfp4_q8_1
__device__ __forceinline__ WBlk mx_blk(const uint8_t* b) {
    WBlk w;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int2 v = get_int_from_table_16(get_int_b1(b + 1, l), kvalues_mxfp4);
        w.v[l] = v.x;
        w.v[l + 4] = v.y;
    }
    w.d = ggml_cuda_e8m0_to_fp32(b[0]) * 0.5f;
    return w;
}
// Q8_0 in the split layout: 32 int8 (16-byte aligned) and the block's f16 scale
__device__ __forceinline__ WBlk q8_blk(const int8_t* q, const uint16_t* d, bool once = false) {   // once: weight16's
    WBlk w;
    const int4 lo = weight16<int4>(q, once), hi = weight16<int4>(q + 16, once);
    w.v[0] = lo.x, w.v[1] = lo.y, w.v[2] = lo.z, w.v[3] = lo.w;
    w.v[4] = hi.x, w.v[5] = hi.y, w.v[6] = hi.z, w.v[7] = hi.w;
    w.d = __half2float(__ushort_as_half(scale16(d, once)));
    return w;
}
// an activation block, its 32 int8 and scale
struct YBlk {
    int v[8];
    float d;
};
__device__ __forceinline__ YBlk y_blk(const block_q8_1* y) {
    YBlk b;
    const int* q = reinterpret_cast<const int*>(y->qs);
#pragma unroll
    for (int l = 0; l < 8; ++l) b.v[l] = q[l];
    b.d = __low2float(y->ds);
    return b;
}
__device__ __forceinline__ float blk_dot(const WBlk& w, const YBlk& y) {
    int s = 0;
#pragma unroll
    for (int l = 0; l < 8; ++l) s = ggml_cuda_dp4a(w.v[l], y.v[l], s);
    return w.d * y.d * (float) s;
}

enum { W_MX = 0, W_Q8 = 1 };
struct FfnArgs {
    const uint8_t* mp;          // MXFP4: expert e at ep[e] or mp + e * mstride
    size_t mstride;
    const char* const* ep;
    const int8_t* q;            // Q8_0 split layout: one matrix
    const uint16_t* qd;
    int ffs;
    const Job* jobs;            // null: the shared expert's, job j rows 16 j .. 16 j + 15 of the T
    const int* njobs;
    int T;
    const block_q8_1* x;        // gate|up: the window's q8_1 rows of x
    float* gu;                  // gate|up's output, h's input: [pick][2 ffs] f32
    const float* pw;            // h: the picks' weights, null: 1
    float lim;
    block_q8_1* hq;             // h's output, down's input: [pick][ffs / 32]
    float* out;                 // down: rows by pick at stride os
    int os;
    bool halves = false;        // down: a group of 32 lanes adds up by halves
};
template <int KIND>
__device__ __forceinline__ WBlk w_blk(const FfnArgs& a, int e, int row, int ncols, int b) {
    if constexpr (KIND == W_MX) {
        const uint8_t* m = a.ep ? reinterpret_cast<const uint8_t*>(a.ep[e]) : a.mp + (size_t) e * a.mstride;
        return mx_blk(m + ((size_t) row * (ncols / 32) + b) * 17);
    } else {
        return q8_blk(a.q + (size_t) row * ncols + b * 32, a.qd + (size_t) row * (ncols / 32) + b);
    }
}
// the block's job into jb (false: no such job in this window, return)
__device__ __forceinline__ bool load_job(const FfnArgs& a, Job& jb) {
    const int ji = blockIdx.y;
    if (a.jobs) {
        if (ji >= *a.njobs) return false;
        if (threadIdx.x == 0) jb = a.jobs[ji];
    } else if (threadIdx.x == 0) {
        jb.w = 0;
        jb.n = min(JOB_ROWS, a.T - ji * JOB_ROWS);
        for (int s = 0; s < jb.n; ++s) jb.y[s] = jb.out[s] = ji * JOB_ROWS + s;
    }
    __syncthreads();
    if(a.ep && !a.ep[jb.w])return false; // ds41 WP6b: cold table entries have no GPU work
    return true;
}

// gate|up: block (GU_ROWS rows of the stacked slice, job), two rows a warp, a lane a K block in turn (5 of 160), each
// block's weights decoded once for the job's rows (and an activation block once for both rows); g and u in f32 into
// gu [pick][2 ffs]. 16 rows a block: as many blocks as Flash-Next's gate|up, which the shared expert's one job needs
// (one block a 32-value FF block, both matrices, was 26 blocks on a 26-block slice: 78 GB/s at 16 rows)
constexpr int GU_THREADS = 256, GU_RPW = 2, GU_ROWS = GU_THREADS / 32 * GU_RPW, GU_KB = N / 32;
static_assert(64 % GU_ROWS == 0, "a slice's 2 ffs rows in whole blocks");
template <int KIND, int TT, bool Tiled>
__global__ void __launch_bounds__(GU_THREADS) k_ffn_gu(FfnArgs a) {
    __shared__ Job jb;
    if (!load_job(a, jb)) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = jb.n, r0 = blockIdx.x * GU_ROWS + warp * GU_RPW;
    for (JobPass<TT, Tiled> pass; pass.valid(n); pass.advance()) {
        float acc[GU_RPW][TT];
#pragma unroll
        for (int r = 0; r < GU_RPW; ++r)
#pragma unroll
            for (int j = 0; j < TT; ++j) acc[r][j] = 0.0f;
#pragma unroll 1
        for (int b = lane; b < GU_KB; b += 32) {
            WBlk w[GU_RPW];
#pragma unroll
            for (int r = 0; r < GU_RPW; ++r) w[r] = w_blk<KIND>(a, jb.w, r0 + r, N, b);
#pragma unroll
            for (int j = 0; j < TT; ++j)
                if (pass.row(j) < n) {
                    const YBlk y = y_blk(a.x + (size_t) jb.y[pass.row(j)] * GU_KB + b);
#pragma unroll
                    for (int r = 0; r < GU_RPW; ++r) acc[r][j] += blk_dot(w[r], y);
                }
        }
#pragma unroll
        for (int r = 0; r < GU_RPW; ++r)
#pragma unroll
            for (int j = 0; j < TT; ++j)
                if (pass.row(j) < n) {
                    const float v = wsum(acc[r][j]);
                    if (lane == 0) a.gu[(size_t) jb.out[pass.row(j)] * 2 * a.ffs + r0 + r] = v;
                }
    }
}

// h: block (FF block, job), a warp a job row, a lane an FF value: h = silu(min(g, lim)) * clamp(u, -lim, lim) * w
// (w: the pick's routing weight, before down as the reference applies it) as a q8_1 block
constexpr int H_THREADS = 32 * JOB_ROWS;
__global__ void __launch_bounds__(H_THREADS) k_ffn_h(FfnArgs a) {
    __shared__ Job jb;
    if (!load_job(a, jb)) return;
    const int fb = blockIdx.x, j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (j >= jb.n) return;
    const float* g = a.gu + (size_t) jb.out[j] * 2 * a.ffs + 32 * fb + lane;
    const float gv = fminf(g[0], a.lim), uv = fminf(fmaxf(g[a.ffs], -a.lim), a.lim);
    q8_put(gv * sigm(gv) * uv * (a.pw ? a.pw[jb.out[j]] : 1.0f), a.hq + (size_t) jb.out[j] * (a.ffs / 32) + fb, nullptr, nullptr);
}

// down: block (rpb output rows, job): the job's h rows in shared memory (dynamic: TT x the slice's blocks), then groups
// of gs lanes (gs >= the slice's blocks where it can: 8, 16 or 32) each two (tiled) or four output rows at a time, a lane a K block,
// every weight block decoded once for the job's rows; a group's sum in a fixed tree. rpb (32, 64 or 128) by the
// launch's jobs: few jobs (a one-row window, the shared expert) take more, smaller blocks
constexpr int DN_THREADS = 256, DN_WARPS = DN_THREADS / 32, DN_RPG = 4;
template <int KIND, int TT, bool Tiled>
__global__ void __launch_bounds__(DN_THREADS) k_ffn_down(FfnArgs a, int gs, int rpb) {
    __shared__ Job jb;
    extern __shared__ block_q8_1 hs[];   // [rows_tt(T)][nb], full job even with tiled accumulators
    if (!load_job(a, jb)) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nb = a.ffs / 32, n = jb.n;
    static_assert(sizeof(block_q8_1) == 36, "a q8_1 block is 9 words");
    for (int i = tid; i < n * nb * 9; i += DN_THREADS) {
        const int j = i / (nb * 9), b = i / 9 % nb, w = i % 9;
        reinterpret_cast<int*>(&hs[j * nb + b])[w] = reinterpret_cast<const int*>(a.hq + (size_t) jb.out[j] * nb + b)[w];
    }
    __syncthreads();
    // a warp's groups all start below rpb or all past it, and take as many passes: rpb is a multiple of 4 x 4 groups
    // A smaller output group limits the live decoded weights as well as accumulators.
    constexpr int outputs = Tiled ? 2 : DN_RPG;
    const int gpw = 32 / gs, grp = lane / gs, gl = lane % gs;
    for (int rr = (warp * gpw + grp) * outputs; rr < rpb; rr += DN_WARPS * gpw * outputs) {
        const int row = blockIdx.x * rpb + rr;
        for (JobPass<TT, Tiled> pass; pass.valid(n); pass.advance()) {
            float acc[outputs][TT];
#pragma unroll
            for (int r = 0; r < outputs; ++r)
#pragma unroll
                for (int j = 0; j < TT; ++j) acc[r][j] = 0.0f;
            for (int u = gl; u < nb; u += gs) {
                WBlk w[outputs];
#pragma unroll
                for (int r = 0; r < outputs; ++r) w[r] = w_blk<KIND>(a, jb.w, row + r, a.ffs, u);
#pragma unroll
                for (int j = 0; j < TT; ++j)
                    if (pass.row(j) < n) {
                        const YBlk y = y_blk(&hs[pass.row(j) * nb + u]);
#pragma unroll
                        for (int r = 0; r < outputs; ++r) acc[r][j] += blk_dot(w[r], y);
                    }
            }
            if (a.halves && gs >= 16) {   // (the loop below takes eleven instructions a step: four rows' sums as many as their products)
                const auto put = [&](int r, int j, float v) { if (pass.row(j) < n) a.out[(size_t) jb.out[pass.row(j)] * a.os + row + r] = v; };
                if (gs == 32) each_sum(acc, gl, put);
                else each_sum<16>(acc, gl, put);
                continue;
            }
#pragma unroll
            for (int r = 0; r < outputs; ++r)
#pragma unroll
                for (int j = 0; j < TT; ++j)
                    if (pass.row(j) < n) {
                        float v = acc[r][j];
                        for (int o = gs / 2; o; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
                        if (gl == 0) a.out[(size_t) jb.out[pass.row(j)] * a.os + row + r] = v;
                    }
        }
    }
}

// ---------------------------------------------------------------- ds41 WP11: dense Q8_0 projections
// gate|up's structure (k_ffn_gu) for any K and output count, over groups: block (16 output rows, group, a chunk of up to
// TT window rows), two rows a warp, a lane a K block in turn, each weight block decoded once for the chunk's rows and each
// activation block once for both rows. A row's sum: each lane's blocks in order, then the warp's tree: the same bits
// at any T, chunk or grid
constexpr int DE_THREADS = 256, DE_RPW = 2, DE_ROWS = DE_THREADS / 32 * DE_RPW;
template <int TT>
__global__ void __launch_bounds__(DE_THREADS) k_dense(const int8_t* wq, const uint16_t* wd, int kb, int nout, const block_q8_1* x, int xs,
                                                      float* y, int ys, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = blockIdx.y, t0 = blockIdx.z * TT, n = min(TT, T - t0);
    const int o0 = blockIdx.x * DE_ROWS + warp * DE_RPW;
    if (o0 >= nout) return;
    const int nr = min(DE_RPW, nout - o0);
    float acc[DE_RPW][TT];
#pragma unroll
    for (int r = 0; r < DE_RPW; ++r)
#pragma unroll
        for (int j = 0; j < TT; ++j) acc[r][j] = 0.0f;
    const size_t K = (size_t) kb * 32, row0 = (size_t) g * nout + o0;
#pragma unroll 1
    for (int b = lane; b < kb; b += 32) {
        WBlk w[DE_RPW];
#pragma unroll
        for (int r = 0; r < DE_RPW; ++r) {
            const size_t row = row0 + (r < nr ? r : 0);
            w[r] = q8_blk(wq + row * K + (size_t) b * 32, wd + row * kb + b);
        }
#pragma unroll
        for (int j = 0; j < TT; ++j)
            if (j < n) {
                const YBlk yb = y_blk(x + (size_t) (t0 + j) * xs + (size_t) g * kb + b);
#pragma unroll
                for (int r = 0; r < DE_RPW; ++r) acc[r][j] += blk_dot(w[r], yb);
            }
    }
#pragma unroll
    for (int r = 0; r < DE_RPW; ++r)
#pragma unroll
        for (int j = 0; j < TT; ++j)
            if (j < n) {
                const float v = wsum(acc[r][j]);
                if (lane == 0 && r < nr) y[(size_t) (t0 + j) * ys + (size_t) g * nout + o0 + r] = v;
            }
}

// The same sums in the same order with a step's loads ahead of them (FNX_DS41_DRAFT_AHEAD): the weights of a warp's two rows and the blocks of five activation rows on their way together, then
// the next five rows. Above, each of a block's nine words waits in turn with its sums: 25 round trips one after another a step at five to eight rows, 17 at ten. As many steps for every lane
constexpr int DE_AT = 5;   // (a draft has five rows for each stream)
template <int TT>
__global__ void __launch_bounds__(DE_THREADS) k_dense_ahead(const int8_t* wq, const uint16_t* wd, int kb, int nout, const block_q8_1* x, int xs, float* y, int ys, int T, bool once) {
    constexpr int AT = TT < DE_AT ? TT : DE_AT;
    static_assert(TT % AT == 0, "the rows in whole fives");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = blockIdx.y, t0 = blockIdx.z * TT, n = min(TT, T - t0);
    const int o0 = blockIdx.x * DE_ROWS + warp * DE_RPW;
    if (o0 >= nout) return;
    const int nr = min(DE_RPW, nout - o0);
    float acc[DE_RPW][TT];
#pragma unroll
    for (int r = 0; r < DE_RPW; ++r)
#pragma unroll
        for (int j = 0; j < TT; ++j) acc[r][j] = 0.0f;
    const size_t K = (size_t) kb * 32, row0 = (size_t) g * nout + o0;
#pragma unroll 1
    for (int first = 0; first < kb; first += 32) {
        const int b = first + lane, at = min(b, kb - 1);
        int4 lo[DE_RPW], hi[DE_RPW];
        unsigned short e[DE_RPW];
#pragma unroll
        for (int r = 0; r < DE_RPW; ++r) {
            const size_t row = row0 + (r < nr ? r : 0);
            const int8_t* p = wq + row * K + (size_t) at * 32;
            lo[r] = weight16<int4>(p, once), hi[r] = weight16<int4>(p + 16, once), e[r] = scale16(wd + row * kb + at, once);
        }
#pragma unroll
        for (int j0 = 0; j0 < TT; j0 += AT) {
            YBlk v[AT];
#pragma unroll
            for (int j = 0; j < AT; ++j) v[j] = y_blk(x + (size_t) (t0 + min(j0 + j, n - 1)) * xs + (size_t) g * kb + at);
            __syncwarp();
            if (b < kb)
#pragma unroll
                for (int r = 0; r < DE_RPW; ++r) {
                    const WBlk w{{lo[r].x, lo[r].y, lo[r].z, lo[r].w, hi[r].x, hi[r].y, hi[r].z, hi[r].w}, __half2float(__ushort_as_half(e[r]))};
#pragma unroll
                    for (int j = 0; j < AT; ++j) if (j0 + j < n) acc[r][j0 + j] += blk_dot(w, v[j]);
                }
        }
    }
    each_sum(acc, lane, [&](int r, int j, float s) { if (r < nr && j < n) y[(size_t) (t0 + j) * ys + (size_t) g * nout + o0 + r] = s; });
}

// The drafter's chain, a step of it (ds41_dspark.cu, k_ds_markov): over the vocabulary slice logits[5 l + i][v] += W2[v0 + v] . e for every lane l, e = W1[tok[l]], and each block's best key a
// lane. There a warp fetches a row of W2 and then its logit, 101 rows and 202 round trips one after another; here four rows and their logits together, their sums by halves: the same bits.
// LM: the lanes there is room for
constexpr int MK_ROWS = 4;
__device__ __forceinline__ unsigned long long mk_key(float v, int idx) {   // (ds41_dspark.cu's pick_key: a larger value is a larger key, of equal ones the lower index)
    unsigned u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) u << 32) | (unsigned long long) (0xffffffffu - (unsigned) idx);
}
template <int LM>
__global__ void __launch_bounds__(256) k_draft_step(const uint16_t* w1, const uint16_t* w2, float* logits, int v0, int nv, const int* tok, int L, int i, unsigned long long* best, bool once) {
    constexpr int ALL = MK_ROWS * LM, SH = 5 - two_log(two_up(ALL));   // (each_sum's: value k of the ALL ends with lane k << SH)
    static_assert(ALL <= 32 && DS_MARKOV == 256, "a warp's sums in one go; a lane eight of a row's 256");
    __shared__ float e[LM][DS_MARKOV];
    __shared__ unsigned long long keys[256];
    const int tid = threadIdx.x, lane = tid & 31, step = gridDim.x * 8, k = lane >> SH, r0 = k / LM, l0 = k % LM;
    const bool mine = !(lane & ((1 << SH) - 1)) && k < ALL && l0 < L;   // this lane has row r0's sum for lane l0 of the drafter
#pragma unroll 1
    for (int j = tid; j < LM * DS_MARKOV; j += 256) {   // (three to five lanes in the room for six: zeros for the ones that are not there. Their sums go nowhere)
        const int l = j / DS_MARKOV, k = j % DS_MARKOV;
        e[l][k] = l < L ? __uint_as_float((unsigned) w1[(size_t) tok[l] * DS_MARKOV + k] << 16) : 0.0f;
    }
    __syncthreads();
    unsigned long long top = 0ull;
#pragma unroll 1
    for (int at = blockIdx.x * 8 + (tid >> 5); at < nv; at += MK_ROWS * step) {   // (the same rows for all lanes of the warp)
        uint4 raw[MK_ROWS];
#pragma unroll
        for (int r = 0; r < MK_ROWS; ++r) raw[r] = weight16<uint4>(w2 + (size_t) (v0 + (at + r * step < nv ? at + r * step : at)) * DS_MARKOV + lane * 8, once);
        const int v = at + r0 * step;
        float* z = logits + (size_t) (l0 * DS_BLOCK + i) * nv + v;
        const bool on = mine && v < nv;
        const float was = on ? *z : 0.0f;
        __syncwarp();
        float p[MK_ROWS][LM];
#pragma unroll
        for (int r = 0; r < MK_ROWS; ++r) {
            const uint32_t u[4] = {raw[r].x, raw[r].y, raw[r].z, raw[r].w};
            float w[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) w[2 * j] = __uint_as_float(u[j] << 16), w[2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u);
#pragma unroll
            for (int l = 0; l < LM; ++l) {
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += w[j] * e[l][lane * 8 + j];
                p[r][l] = s;
            }
        }
        each_sum(p, lane, [&](int, int, float s) {
            if (!on) return;
            const float zv = was + s;
            *z = zv;
            top = max(top, mk_key(zv, v0 + v));
        });
    }
    keys[tid] = mine ? top : 0ull;
    __syncthreads();
    if (tid < L) {
        unsigned long long b = 0ull;
        for (int w = 0; w < 8; ++w)
            for (int r = 0; r < MK_ROWS; ++r) b = max(b, keys[w * 32 + ((r * LM + tid) << SH)]);
        best[(size_t) tid * gridDim.x + blockIdx.x] = b;
    }
}

template <int TK>   // ds41 WP11: the picks a row (the trunk's 6, DSpark's 3)
__global__ void k_combine(const float* part, int ps, const unsigned* gmask, const float* sh, int shs, float* out, int os) {
    const int t = blockIdx.y;
    const unsigned m = gmask[t];
    for (int o = blockIdx.x * blockDim.x + threadIdx.x; o < N; o += gridDim.x * blockDim.x) {
        float acc = sh ? sh[(size_t) t * shs + o] : 0.0f;
#pragma unroll
        for (int k = 0; k < TK; ++k)
            if (m >> k & 1u) acc += part[((size_t) t * TK + k) * ps + o];
        out[(size_t) t * os + o] = acc;
    }
}

// ---------------------------------------------------------------- q8_1 rows
__global__ void k_quantize_rows(const float* x, int xs, int n, block_q8_1* q, int8_t* tq, float* td) {
    const int t = blockIdx.y, b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= n / 32) return;
    const size_t qb = (size_t) t * (n / 32) + b;
    q8_put(x[(size_t) t * xs + b * 32 + lane], q ? q + qb : nullptr, tq ? tq + (size_t) t * n + b * 32 : nullptr, td ? td + qb : nullptr);
}
__global__ void k_q81_f16(const block_q8_1* q, int nb, __half* y) {
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nb * 32; i += gridDim.x * blockDim.x) {
        const block_q8_1& b = q[(size_t) t * nb + i / 32];
        y[(size_t) t * nb * 32 + i] = __float2half(__low2float(b.ds) * (float) b.qs[i % 32]);
    }
}

// ---------------------------------------------------------------- the boundary's grid, by scratch
struct HcGrid {
    const float* scratch;
    int grid;
};
std::mutex& hc_mu() {
    static std::mutex m;
    return m;
}
std::vector<HcGrid>& hc_grids() {
    static std::vector<HcGrid> v;
    return v;
}
int hc_grid_of(const float* scratch) {
    std::lock_guard<std::mutex> g(hc_mu());
    for (const HcGrid& h : hc_grids())
        if (h.scratch == scratch) return h.grid;
    throw std::runtime_error("ds41 hc_boundary: a scratch hc_prepare never saw");
}

// the most rows a job of this launch has, rounded up to a compiled count
int rows_tt(int T) {
    const int m = std::min(T, JOB_ROWS);
    return m <= 1 ? 1 : m <= 2 ? 2 : m <= 4 ? 4 : m <= 8 ? 8 : 16;
}
// Even a tiled down launch stages the complete job once, before its single barrier.
template <int KIND, int TT, bool Tiled = false>
void launch_dot(bool down, FfnArgs a, int jobs, int sm_rows, cudaStream_t st) {
    if (down) {
        const int nb = a.ffs / 32, gs = nb <= 8 ? 8 : nb <= 16 ? 16 : 32;
        const int rpb = jobs >= 24 ? 128 : jobs >= 8 ? 64 : 32;
        static_assert(N % 128 == 0 && 32 % (DN_RPG * 4) == 0, "rpb's three sizes");
        k_ffn_down<KIND, TT, Tiled><<<dim3(N / rpb, jobs), DN_THREADS, sizeof(block_q8_1) * sm_rows * nb, st>>>(a, gs, rpb);
    } else {
        k_ffn_gu<KIND, TT, Tiled><<<dim3(2 * a.ffs / GU_ROWS, jobs), GU_THREADS, 0, st>>>(a);
    }
}

// gate|up then h (down false), or down (true), for njobs_cap jobs at most
template <int KIND>
void ffn_launch(bool down, const FfnArgs& a, int njobs_cap, cudaStream_t st, int tile = 0) {
    const int tt = rows_tt(a.T);
    if (tile) routed_tile_setting(tile, KIND == W_MX);
    if (tile == 2 && tt > 2) {
        if constexpr (KIND == W_MX) launch_dot<KIND, 2, true>(down, a, njobs_cap, tt, st);
    } else if (tile == 4 && tt > 4) {
        if constexpr (KIND == W_MX) launch_dot<KIND, 4, true>(down, a, njobs_cap, tt, st);
    } else {
        switch (tt) {
            case 1: launch_dot<KIND, 1>(down, a, njobs_cap, tt, st); break;
            case 2: launch_dot<KIND, 2>(down, a, njobs_cap, tt, st); break;
            case 4: launch_dot<KIND, 4>(down, a, njobs_cap, tt, st); break;
            case 8: launch_dot<KIND, 8>(down, a, njobs_cap, tt, st); break;
            default: launch_dot<KIND, 16>(down, a, njobs_cap, tt, st);
        }
    }
    if (!down) k_ffn_h<<<dim3(a.ffs / 32, njobs_cap), H_THREADS, 0, st>>>(a);
}
#include "ds41_mxs.cuh"
#include "ds41_guh.cuh"
#include "ds41_share.cuh"
#include "ds41_dense.cuh"

void need_ffs(int ffs, const char* who) {
    need(ffs >= 32 && ffs <= FF && ffs % 32 == 0, std::string(who) + ": an FF slice of " + std::to_string(ffs) + " (whole 32-value blocks, at most " +
                                                    std::to_string(FF) + ")");
}

}  // namespace

// ---------------------------------------------------------------- launchers
size_t hc_scratch_floats(int T) { return HC_PART0 + (size_t) T * (HC_SHARES * HC_V + HC); }

void hc_prepare(float* scratch, int cap) {
    need(scratch && (cap >= 0 || cap == HC_APART), "hc_prepare: no scratch");
    int dev = -1, sms = 0;
    need(cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0,
         "hc_prepare: the card's SMs");
    int fit = 0;
    need(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit, k_hc<true>, HC_THREADS, 0) == cudaSuccess && fit >= 1,
         "hc_prepare: the boundary kernel does not fit an SM");
    const int grid = cap == HC_APART ? HC_APART : std::min(cap > 0 ? std::min(cap, HC_SHARES) : HC_SHARES, sms);
    need(cudaMemset(scratch, 0, sizeof(unsigned)) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess, "hc_prepare: zeroing the counter");
    std::lock_guard<std::mutex> g(hc_mu());
    for (HcGrid& h : hc_grids())
        if (h.scratch == scratch) {
            h.grid = grid;
            return;
        }
    hc_grids().push_back({scratch, grid});
}

void hc_init(const float* emb, float* R, float* mix, int T, cudaStream_t st) {
    need_rows(T, "hc_init");
    k_hc_init<<<dim3(N / 256, T), 256, 0, st>>>(emb, R, mix);
    ck("hc_init");
}

void hc_boundary(float* R, float* mix, const HcWrite& w, const HcMix& m, const HcRead& r, float* tap, float* scratch, unsigned* err,
                 int T, float eps, float hc_eps, cudaStream_t st, bool small) {
    need_rows(T, "hc_boundary");
    need(R && mix && scratch && err, "hc_boundary: R, mix, scratch and err");
    need(!w.y || w.ys >= N, "hc_boundary: the write's row stride");
    need(!m.fn || (m.scale && m.base), "hc_boundary: fn without scale and base");
    need(!r.norm || r.x || r.xq, "hc_boundary: a read with nowhere to put it");
    need(!r.tq == !r.td && (!r.tq || r.xq), "hc_boundary: the twin's two halves");
    const int grid = hc_grid_of(scratch);
    HcArgs a{R,   mix,  w.y,   w.ys, m.fn, m.scale, m.base, r.norm, r.x, (block_q8_1*) r.xq, r.tq, r.td, tap,
             scratch + HC_PART0, (unsigned*) scratch, err, T, eps, hc_eps, m.once};
    if (grid == HC_APART) {
        k_hc<false, 1><<<HC_SHARES, HC_THREADS, 0, st>>>(a);
        if (a.fn || a.norm) k_hc<false, 2><<<HC_SHARES, HC_THREADS, 0, st>>>(a);
    } else if (grid < HC_SHARES) k_hc<true><<<grid, HC_THREADS, 0, st>>>(a);
    else if (small) k_hc<false, 0, true><<<HC_SHARES, HC_THREADS, 0, st>>>(a);
    else k_hc<false><<<HC_SHARES, HC_THREADS, 0, st>>>(a);
    ck("hc_boundary");
}

void head_collapse(float* R, float* mix, const HcWrite& w, const HcRead& r, float* scratch, unsigned* err, int T, float eps, cudaStream_t st, bool small) {
    need(r.norm, "head_collapse: output_norm");
    hc_boundary(R, mix, w, HcMix{}, r, nullptr, scratch, err, T, eps, 0.0f, st, small);
}

void engram_gate(float* R, const float* mix, const HcWrite& w, const float* kv, int kvs, const float* gw, int T, float eps, cudaStream_t st) {
    need_rows(T, "engram_gate");
    need(R && mix && kv && gw && kvs >= (HC + 1) * N && (!w.y || w.ys >= N), "engram_gate: its arguments");
    k_engram<false><<<T, EG_THREADS, 0, st>>>(R, mix, w.y, w.ys, kv, kvs, gw, eps, EngramShare{});
    ck("engram_gate");
}
static void need_share(const EngramShare& s, const char* who) {
    bool all = s.in && s.err && (s.count == 2 || s.count == 4) && s.card >= 0 && s.card < s.count;
    for (int c = 0; all && c < s.count; ++c) all = s.peer[c] && s.turns.peer[c];
    need(all && s.turns.in && s.turns.tag, std::string(who) + ": two or four cards, their words and turns");
}
static_assert(EG_WIDTH % (4 * 64) == 0, "a card's share of an Engram row: whole warps of whole words");
void engram_send(const EngramShare& s, const float* own, int T, cudaStream_t st) {
    need_rows(T, "engram_send");
    need_share(s, "engram_send");
    need(own, "engram_send: the card's share");
    k_engram_send<<<std::min(80, (T * (EG_WIDTH / 2 / s.count) + 255) / 256), 256, 0, st>>>(s, own, T);
    ck("engram_send");
}
void engram_gate_shared(float* R, const float* mix, const HcWrite& w, const EngramTask& t, const float* gw, int T, float eps, cudaStream_t st) {
    need_rows(T, "engram_gate");
    need_share(t.share, "engram_gate");
    need(R && mix && t.own && t.done && gw && (!w.y || w.ys >= N), "engram_gate: its arguments");
    need(cudaStreamWaitEvent(st, t.done, 0) == cudaSuccess, "engram_gate: its own part's event");
    k_engram<true><<<T, EG_THREADS, 0, st>>>(R, mix, w.y, w.ys, t.own, EG_WIDTH / t.share.count, gw, eps, t.share);
    ck("engram_gate");
}

void engram_ahead(const EngramTask* tasks, int n, int lo, int l, int T, cudaStream_t side, bool halves) {
    need_rows(T, "engram_ahead");
    need(tasks && n >= 0 && l >= lo, "engram_ahead: the stage's tasks and one of its layers");
    for (int i = 0; i < n; ++i) {
        const EngramTask& t = tasks[i];
        need(t.layer > lo && t.rows && t.cols > 0 && t.cols % 32 == 0 && t.stride >= t.cols && t.part.q && t.part.d && t.q && t.d && t.own && t.done, "engram_ahead: a task's layer, rows and room");
        if (engram_maker(t, lo) != l) continue;
        const int out = EG_WIDTH / t.share.count;
        quantize_rows(t.rows, t.stride, t.cols, nullptr, t.q, t.d, T, side);
        const DenseSeg s{t.part, t.q, t.d, t.own, out, t.cols, t.cols, out};
        dense_rows(&s, 1, T, side, 0, halves);
        engram_send(t.share, t.own, T, side);
        need(cudaEventRecord(t.done, side) == cudaSuccess, "engram_ahead: the event its gate waits for");
    }
}

static RouteArgs route_args(const RouteW& w, const float* x, const RouteOut& o, const Publish* pub, int T, int nexp, int topk) {
    need_rows(T, "route");
    need((nexp == NEXP && topk == TOPK) || (nexp == DS_NEXP && topk == DS_TOPK),
         "route: " + std::to_string(nexp) + " experts, top " + std::to_string(topk) + " (compiled: the trunk's 384 / 6, DSpark's 128 / 3)");
    need((w.W || w.W16) && w.bias && x && o.logits && o.topi && o.topw && o.jobs && o.njobs && o.gmask && o.ncpu && o.counter, "route: its arguments");
    RouteArgs a{w.W16 ? (const void*) w.W16 : w.W, x, w.bias, w.scale, w.slot_of, o.logits, o.soft, o.topi, o.topw, o.jobs, o.njobs, o.gmask, o.ncpu, o.counter,
                nullptr, cpu::MbLayout{}, nullptr, nullptr, 0, 0, T, w.once, nullptr, false};
    need(!w.once || (o.soft && w.W16 && nexp == NEXP), "route: weights read once are the trunk's narrow ones, in the short form");
    if (pub) {
        const cpu::MbLayout& L = pub->L;
        need(pub->base && pub->xq && pub->tag, "route: the request's mailbox, rows and tag");
        need(L.ok() && L.k_in == N && L.n_out == N, "route: a mailbox laid out for N-wide experts");
        need(L.max_ent >= std::min(T * topk, nexp), "route: a mailbox of " + std::to_string(L.max_ent) + " entries for " + std::to_string(T) + " rows");
        need(T <= cpu::MB_ROWS, "route: a request carries " + std::to_string(cpu::MB_ROWS) + " rows, not " + std::to_string(T));
        need(pub->call >= 0 && pub->call < 64 && pub->layer >= 0 && pub->layer < 65536, "route: the call (0..63) and layer");
        need(!pub->one_fence || pub->err, "route: a request behind one release needs the card's error word: a card that has given up must not write into a slot again (docs/ds41-one-fence.md)");
        need(L.q8_row() % 16 == 0 && L.q8_off() % 16 == 0 && L.slot_bytes() % 16 == 0 && (size_t) pub->xq % 16 == 0 && (size_t) pub->base % 16 == 0,
             "route: the q8_1 rows' copy is 16 bytes at a time");
        a.base = (char*) pub->base;
        a.L = L;
        a.xq = (const int4*) pub->xq;
        a.tag = pub->tag;
        a.call = pub->call;
        a.layer = pub->layer;
        a.err = pub->err;
        a.one_fence = pub->one_fence;
    }
    need(nexp == NEXP || !w.W16, "route: DSpark's routers as F32");
    return a;
}
void route(const RouteW& w, const float* x, const RouteOut& o, const Publish* pub, int T, cudaStream_t st, int nexp, int topk) {
    const RouteArgs a = route_args(w, x, o, pub, T, nexp, topk);
    if (nexp != NEXP) k_route<DS_NEXP, DS_TOPK><<<RtShape<DS_NEXP, DS_TOPK>::BLOCKS, RT_THREADS, 0, st>>>(a);
    else if (o.soft && w.W16) k_route<NEXP, TOPK, true, true><<<RtShape<NEXP, TOPK>::BLOCKS, RT_THREADS, 0, st>>>(a);
    else if (o.soft) k_route<NEXP, TOPK, false, true><<<RtShape<NEXP, TOPK>::BLOCKS, RT_THREADS, 0, st>>>(a);
    else if (w.W16) k_route<NEXP, TOPK, true><<<RtShape<NEXP, TOPK>::BLOCKS, RT_THREADS, 0, st>>>(a);
    else k_route<NEXP, TOPK><<<RtShape<NEXP, TOPK>::BLOCKS, RT_THREADS, 0, st>>>(a);
    ck("route");
}
void narrow_router(const float* W, size_t n, uint16_t* to, unsigned* lost, cudaStream_t st) {
    need(W && n && to && lost, "narrow_router: its arguments");
    k_narrow<<<(int) std::min<size_t>(1280, (n + 255) / 256), 256, 0, st>>>(reinterpret_cast<const unsigned*>(W), n, to, lost);
    ck("narrow_router");
}

void fetch(const Fetch* what, int n, cudaStream_t st) {
    need(what && n >= 1 && n <= FETCHES, "fetch: 1 to " + std::to_string(FETCHES) + " pieces");
    FetchArgs a{};
    size_t words = 0;
    for (int i = 0; i < n; ++i) {
        need(what[i].dst && what[i].host && what[i].bytes % 4 == 0 && what[i].bytes < size_t(1) << 32, "fetch: whole words from page-locked memory");
        words += what[i].bytes / 4;
        a.dst[i] = (unsigned*) what[i].dst, a.host[i] = (const unsigned*) what[i].host, a.end[i] = (unsigned) words;
    }
    need(words && words < size_t(1) << 31, "fetch: how much");
    a.n = n;
    k_fetch<<<(int) std::min<size_t>(320, (words + 255) / 256), 256, 0, st>>>(a);
    ck("fetch");
}

void top_experts(const float* logits, const float* bias, float scale, int T, int* topi, float* topw, cudaStream_t st) {
    need(logits && bias && topi && topw && T >= 1, "top_experts: its arguments");
    k_top_experts<<<(T + 7) / 8, 256, 0, st>>>(logits, bias, scale, T, topi, topw);
    ck("top_experts");
}

void route_hint(const RouteW& next, const float* ratio, const float* x, float* logits, unsigned* counter, const unsigned* tag, Hint* out, int layer, int T,
                cudaStream_t st) {
    need_rows(T, "route_hint");
    need(next.W && next.bias && next.slot_of && x && logits && counter && tag && out && layer >= 0 && layer < 64, "route_hint: its arguments");
    k_hint<<<RtShape<NEXP, TOPK>::BLOCKS, RT_THREADS, 0, st>>>({next.W, next.bias, x, ratio, next.slot_of, logits, counter, tag, out, layer, T});
    ck("route_hint");
}

void experts_gu(const MxExperts& gu, int ffs, const Job* jobs, const int* njobs, int njobs_cap, const void* xq, const float* topw,
                float lim, float* gu_f32, void* hq, int T, cudaStream_t st, int tile) {
    need_rows(T, "experts_gu");
    need_ffs(ffs, "experts_gu");
    need((gu.p || gu.ep) && jobs && njobs && njobs_cap >= 1 && xq && gu_f32 && hq, "experts_gu: its arguments");
    FfnArgs a{(const uint8_t*) gu.p, gu.stride, gu.ep, nullptr, nullptr, ffs, jobs, njobs, T, (const block_q8_1*) xq, gu_f32, topw, lim,
              (block_q8_1*) hq, nullptr, 0};
    ffn_launch<W_MX>(false, a, njobs_cap, st, tile);
    ck("experts_gu");
}

void experts_down(const MxExperts& dn, int ffs, const Job* jobs, const int* njobs, int njobs_cap, const void* hq, float* part, int ps,
                  int T, cudaStream_t st, int tile) {
    need_rows(T, "experts_down");
    need_ffs(ffs, "experts_down");
    need((dn.p || dn.ep) && jobs && njobs && njobs_cap >= 1 && hq && part && ps >= N, "experts_down: its arguments");
    FfnArgs a{(const uint8_t*) dn.p, dn.stride, dn.ep, nullptr, nullptr, ffs, jobs, njobs, T, nullptr, nullptr, nullptr, 0.0f,
              (block_q8_1*) hq, part, ps};
    ffn_launch<W_MX>(true, a, njobs_cap, st, tile);
    ck("experts_down");
}

static int mxs_cap(int T) {
    const int m = std::min(T, JOB_ROWS);
    return m <= 2 ? m : m <= 4 ? 4 : 8;
}
void mx_split_planes(const void* src, void* dst, size_t blocks, cudaStream_t st) {
    need(src && dst && src != dst && blocks && (size_t) dst % 16 == 0, "mx_split_planes: its arguments");
    k_mxs_split<<<(int) std::min<size_t>(1280, (blocks + 255) / 256), 256, 0, st>>>((const uint8_t*) src, (uint8_t*) dst, blocks);
    ck("mx_split_planes");
}
void mx_join_planes(const void* src, void* dst, size_t blocks, cudaStream_t st) {
    need(src && dst && src != dst && blocks && (size_t) src % 16 == 0, "mx_join_planes: its arguments");
    k_mxs_join<<<(int) std::min<size_t>(1280, (blocks + 255) / 256), 256, 0, st>>>((const uint8_t*) src, (uint8_t*) dst, blocks);
    ck("mx_join_planes");
}
void mx_unpack_planes(const void* packed, int nb, void* gu, void* down, cudaStream_t st) {
    need(packed && (gu || down) && nb >= 1 && nb <= FFB && (size_t) packed % 8 == 0 && (size_t) gu % 16 == 0 && (size_t) down % 16 == 0, "mx_unpack_planes: its arguments");
    const auto* from = (const uint8_t*) packed;
    if (gu) {
        k_mxs_unpack<<<640, 256, 0, st>>>(from, (uint8_t*) gu, 2 * nb * 32, N / 32, false);
        from += (size_t) 2 * nb * N * 17;
    }
    if (down) k_mxs_unpack<<<640, 256, 0, st>>>(from, (uint8_t*) down, N, nb, true);
    ck("mx_unpack_planes");
}
static void mxs_launch_guh(const MxsArgs& g, int jobs, int cap, cudaStream_t st) {
    const dim3 grid(g.ffs / 32, jobs);
    switch (cap) {
        case 1: k_mxs_guh<1><<<grid, GU_THREADS, guh_smem(1), st>>>(g, GU_KB); break;
        case 2: k_mxs_guh<2><<<grid, GU_THREADS, guh_smem(2), st>>>(g, GU_KB); break;
        case 4: k_mxs_guh<4><<<grid, GU_THREADS, guh_smem(4), st>>>(g, GU_KB); break;
        default: k_mxs_guh<8><<<grid, GU_THREADS, guh_smem(8), st>>>(g, GU_KB);
    }
}
template <bool HALVES>
static void mxs_launch(const MxsArgs& g, const MxsArgs& d, dim3 gu, dim3 dn, int jobs, int cap, int gs, int rpb, size_t smem, cudaStream_t st, bool inside) {
    if (inside) mxs_launch_guh(g, jobs, cap, st);
    else switch (cap) {
        case 1: k_mxs_gu<1, HALVES><<<gu, GU_THREADS, 0, st>>>(g); break;
        case 2: k_mxs_gu<2, HALVES><<<gu, GU_THREADS, 0, st>>>(g); break;
        case 4: k_mxs_gu<4, HALVES><<<gu, GU_THREADS, 0, st>>>(g); break;
        default: k_mxs_gu<8, HALVES><<<gu, GU_THREADS, 0, st>>>(g);
    }
    if (!inside) k_mxs_h<<<dim3(MXS_H_BLOCKS, jobs), 256, 0, st>>>(g);
    switch (cap) {
        case 1: k_mxs_down<1, HALVES><<<dn, DN_THREADS, smem, st>>>(d, gs, rpb); break;
        case 2: k_mxs_down<2, HALVES><<<dn, DN_THREADS, smem, st>>>(d, gs, rpb); break;
        case 4: k_mxs_down<4, HALVES><<<dn, DN_THREADS, smem, st>>>(d, gs, rpb); break;
        default: k_mxs_down<8, HALVES><<<dn, DN_THREADS, smem, st>>>(d, gs, rpb);
    }
}
void experts_split(const MxExperts& gu, const MxExperts& dn, int ffs, const Job* jobs, const int* njobs, int njobs_cap, int picks,
                   const int8_t* xq, const float* xd, const float* topw, float lim, float* gu_f32, void* hq, float* part, int ps, int T, cudaStream_t st, bool halves, bool once, bool inside) {
    need_rows(T, "experts_split");
    need_ffs(ffs, "experts_split");
    need((gu.p || gu.ep) && (dn.p || dn.ep) && jobs && njobs && njobs_cap >= 1 && picks >= 1 && xq && xd && topw && gu_f32 && hq && part && ps >= N,
         "experts_split: its arguments");
    need((size_t) xq % 16 == 0 && (size_t) hq % 16 == 0, "experts_split: 16-byte aligned rows");
    const int nb = ffs / 32, cap = mxs_cap(T);
    int8_t* h = static_cast<int8_t*>(hq);
    MxsArgs g{(const uint8_t*) gu.p, gu.stride, gu.ep, ffs, jobs, njobs, xq, xd, gu_f32, topw, lim, h, reinterpret_cast<float*>(h + (size_t) picks * ffs), part, ps};
    g.once = once;
    MxsArgs d = g;
    d.p = (const uint8_t*) dn.p, d.stride = dn.stride, d.ep = dn.ep;
    const dim3 gu_grid(2 * ffs / GU_ROWS, njobs_cap);
    const int gs = nb <= 8 ? 8 : nb <= 16 ? 16 : 32, rpb = njobs_cap >= 24 ? 128 : njobs_cap >= 8 ? 64 : 32;
    const dim3 dn_grid(N / rpb, njobs_cap);
    const size_t smem = mxs_down_smem(std::min(T, JOB_ROWS), nb);
    if (halves) mxs_launch<true>(g, d, gu_grid, dn_grid, njobs_cap, cap, gs, rpb, smem, st, inside);
    else mxs_launch<false>(g, d, gu_grid, dn_grid, njobs_cap, cap, gs, rpb, smem, st, inside);
    ck("experts_split");
}

void experts_split_gu(const MxExperts& gu, int ffs, const Job* jobs, const int* njobs, int njobs_cap, const int8_t* xq, const float* xd, float* gu_f32, int T,
                      cudaStream_t st) {
    need_rows(T, "experts_split_gu");
    need_ffs(ffs, "experts_split_gu");
    need((gu.p || gu.ep) && jobs && njobs && njobs_cap >= 1 && xq && xd && gu_f32 && (size_t) xq % 16 == 0, "experts_split_gu: its arguments");
    MxsArgs g{};
    g.p = (const uint8_t*) gu.p, g.stride = gu.stride, g.ep = gu.ep, g.ffs = ffs, g.jobs = jobs, g.njobs = njobs, g.x = xq, g.xd = xd, g.gu = gu_f32;
    const dim3 grid(2 * ffs / GU_ROWS, njobs_cap);
    switch (mxs_cap(T)) {
        case 1: k_mxs_gu<1, false><<<grid, GU_THREADS, 0, st>>>(g); break;
        case 2: k_mxs_gu<2, false><<<grid, GU_THREADS, 0, st>>>(g); break;
        case 4: k_mxs_gu<4, false><<<grid, GU_THREADS, 0, st>>>(g); break;
        default: k_mxs_gu<8, false><<<grid, GU_THREADS, 0, st>>>(g);
    }
    ck("experts_split_gu");
}
void experts_split_h(const MxExperts& at, int ffs, const Job* jobs, const int* njobs, int njobs_cap, int picks, const float* topw, float lim,
                     const float* gu_f32, void* hq, cudaStream_t st) {
    need_ffs(ffs, "experts_split_h");
    need((at.p || at.ep) && jobs && njobs && njobs_cap >= 1 && picks >= 1 && topw && gu_f32 && hq && (size_t) hq % 16 == 0, "experts_split_h: its arguments");
    int8_t* h = static_cast<int8_t*>(hq);
    MxsArgs g{};
    g.p = (const uint8_t*) at.p, g.stride = at.stride, g.ep = at.ep, g.ffs = ffs, g.jobs = jobs, g.njobs = njobs, g.gu = const_cast<float*>(gu_f32);
    g.pw = topw, g.lim = lim, g.h = h, g.hd = reinterpret_cast<float*>(h + (size_t) picks * ffs);
    k_mxs_h<<<dim3(MXS_H_BLOCKS, njobs_cap), 256, 0, st>>>(g);
    ck("experts_split_h");
}
void experts_split_down(const MxExperts& dn, int ffs, const Job* jobs, const int* njobs, int njobs_cap, int picks, const void* hq, float* part, int ps, int T,
                        cudaStream_t st) {
    need_rows(T, "experts_split_down");
    need_ffs(ffs, "experts_split_down");
    need((dn.p || dn.ep) && jobs && njobs && njobs_cap >= 1 && picks >= 1 && hq && (size_t) hq % 16 == 0 && part && ps >= N, "experts_split_down: its arguments");
    const int nb = ffs / 32, gs = nb <= 8 ? 8 : nb <= 16 ? 16 : 32, rpb = njobs_cap >= 24 ? 128 : njobs_cap >= 8 ? 64 : 32;
    int8_t* h = static_cast<int8_t*>(const_cast<void*>(hq));
    MxsArgs d{};
    d.p = (const uint8_t*) dn.p, d.stride = dn.stride, d.ep = dn.ep, d.ffs = ffs, d.jobs = jobs, d.njobs = njobs, d.h = h;
    d.hd = reinterpret_cast<float*>(h + (size_t) picks * ffs), d.out = part, d.os = ps;
    const dim3 grid(N / rpb, njobs_cap);
    const size_t smem = mxs_down_smem(std::min(T, JOB_ROWS), nb);
    switch (mxs_cap(T)) {
        case 1: k_mxs_down<1, false><<<grid, DN_THREADS, smem, st>>>(d, gs, rpb); break;
        case 2: k_mxs_down<2, false><<<grid, DN_THREADS, smem, st>>>(d, gs, rpb); break;
        case 4: k_mxs_down<4, false><<<grid, DN_THREADS, smem, st>>>(d, gs, rpb); break;
        default: k_mxs_down<8, false><<<grid, DN_THREADS, smem, st>>>(d, gs, rpb);
    }
    ck("experts_split_down");
}

void moe_combine(const float* part, int ps, const unsigned* gmask, const float* sh, int shs, float* out, int os, int T, cudaStream_t st,
                 int topk) {
    need_rows(T, "moe_combine");
    need(part && gmask && out && ps >= N && os >= N && (!sh || shs >= N) && (topk == TOPK || topk == DS_TOPK), "moe_combine: its arguments");
    if (topk == TOPK) k_combine<TOPK><<<dim3(N / 256, T), 256, 0, st>>>(part, ps, gmask, sh, shs, out, os);
    else k_combine<DS_TOPK><<<dim3(N / 256, T), 256, 0, st>>>(part, ps, gmask, sh, shs, out, os);
    ck("moe_combine");
}

void shared_expert(const Q8S& gu, const Q8S& dn, int ffs, const void* xq, float lim, float* gu_f32, void* hq, float* out, int os, int T,
                   cudaStream_t st, bool halves, const int8_t* tq, const float* td, bool once) {
    need_rows(T, "shared_expert");
    need_ffs(ffs, "shared_expert");
    need(gu.q && gu.d && dn.q && dn.d && xq && gu_f32 && hq && out && os >= N, "shared_expert: Q8_0 matrices in the split layout, rows and outputs");
    const int njobs = (T + JOB_ROWS - 1) / JOB_ROWS;
    FfnArgs a{nullptr, 0, nullptr, gu.q, gu.d, ffs, nullptr, nullptr, T, (const block_q8_1*) xq, gu_f32, nullptr, lim, (block_q8_1*) hq, out, os};
    a.halves = halves;
    need(tq || !once, "shared_expert: weights read once go with split rows");
    if (tq) {   // (x as split rows: FNX_DS41_SHARED_PLANES)
        need(td && (size_t) tq % 16 == 0 && (size_t) hq % 16 == 0, "shared_expert: split rows with their scales, 16-byte aligned");
        const int grid = 2 * ffs / GU_ROWS;   // (up to 116 blocks, and an SM has room for two at six rows: more go through in several turns)
        switch (T <= 2 ? T : T <= 4 || T == 7 || T == 8 ? 4 : 6) {
            case 1: k_shared_gu<1><<<grid, GU_THREADS, 0, st>>>(gu.q, gu.d, ffs, tq, td, gu_f32, T, once && T <= 6); break;
            case 2: k_shared_gu<2><<<grid, GU_THREADS, 0, st>>>(gu.q, gu.d, ffs, tq, td, gu_f32, T, once && T <= 6); break;
            case 4: k_shared_gu<4><<<grid, GU_THREADS, 0, st>>>(gu.q, gu.d, ffs, tq, td, gu_f32, T, once && T <= 6); break;
            default: k_shared_gu<6><<<grid, GU_THREADS, 0, st>>>(gu.q, gu.d, ffs, tq, td, gu_f32, T, once && T <= 6);
        }
        const int nb = ffs / 32, gs = nb <= 8 ? 8 : nb <= 16 ? 16 : 32, rpb = 32;   // (at most 160 blocks a job: room for two an SM is enough)
        int8_t* h = static_cast<int8_t*>(hq);
        float* hd = reinterpret_cast<float*>(h + (size_t) T * ffs);
        k_shared_h<<<(T * nb + 7) / 8, 256, 0, st>>>(gu_f32, ffs, lim, h, hd, T);
        const dim3 blocks(N / rpb, njobs);
        const size_t smem = (size_t) std::min(T, JOB_ROWS) * nb * (2 * sizeof(int4) + sizeof(float));
        switch (T <= 2 ? T : T <= 4 ? 4 : T <= 6 ? 6 : 8) {
            case 1: k_shared_down<1><<<blocks, DN_THREADS, smem, st>>>(dn.q, dn.d, ffs, h, hd, out, os, T, gs, rpb, once); break;
            case 2: k_shared_down<2><<<blocks, DN_THREADS, smem, st>>>(dn.q, dn.d, ffs, h, hd, out, os, T, gs, rpb, once); break;
            case 4: k_shared_down<4><<<blocks, DN_THREADS, smem, st>>>(dn.q, dn.d, ffs, h, hd, out, os, T, gs, rpb, once); break;
            case 6: k_shared_down<6><<<blocks, DN_THREADS, smem, st>>>(dn.q, dn.d, ffs, h, hd, out, os, T, gs, rpb, once); break;
            default: k_shared_down<8><<<blocks, DN_THREADS, smem, st>>>(dn.q, dn.d, ffs, h, hd, out, os, T, gs, rpb, once && T <= 8);
        }
        return ck("shared_expert");
    }
    ffn_launch<W_Q8>(false, a, njobs, st);
    a.q = dn.q;
    a.qd = dn.d;
    ffn_launch<W_Q8>(true, a, njobs, st);
    ck("shared_expert");
}

void dense(const Q8S& w, int K, int nout, int groups, const void* xq, int xs, float* y, int ys, int T, cudaStream_t st, bool ahead, bool once) {
    need_rows(T, "dense");
    need(w.q && w.d && xq && y && K >= 32 && K % 32 == 0 && nout >= 1 && groups >= 1, "dense: Q8_0 rows in the split layout, rows and outputs");
    need(xs >= groups * (K / 32) && ys >= groups * nout, "dense: the rows' strides");
    need((size_t) w.q % 16 == 0, "dense: the int8 rows 16-byte aligned");
    const block_q8_1* x = (const block_q8_1*) xq;
    if (ahead) {   // (more than twenty rows: their weights are read again)
        const int tt = T <= 2 ? T : T <= 20 ? (T + DE_AT - 1) / DE_AT * DE_AT : 20;
        const dim3 grid((nout + DE_ROWS - 1) / DE_ROWS, groups, (T + tt - 1) / tt);
        once = once && T <= tt;
        switch (tt) {
            case 1: k_dense_ahead<1><<<grid, DE_THREADS, 0, st>>>(w.q, w.d, K / 32, nout, x, xs, y, ys, T, once); break;
            case 2: k_dense_ahead<2><<<grid, DE_THREADS, 0, st>>>(w.q, w.d, K / 32, nout, x, xs, y, ys, T, once); break;
            case 5: k_dense_ahead<5><<<grid, DE_THREADS, 0, st>>>(w.q, w.d, K / 32, nout, x, xs, y, ys, T, once); break;
            case 10: k_dense_ahead<10><<<grid, DE_THREADS, 0, st>>>(w.q, w.d, K / 32, nout, x, xs, y, ys, T, once); break;
            case 15: k_dense_ahead<15><<<grid, DE_THREADS, 0, st>>>(w.q, w.d, K / 32, nout, x, xs, y, ys, T, once); break;
            default: k_dense_ahead<20><<<grid, DE_THREADS, 0, st>>>(w.q, w.d, K / 32, nout, x, xs, y, ys, T, once); break;
        }
        return ck("dense");
    }
    const int tt = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : T <= 8 ? 8 : T <= 16 ? 16 : 32;
    const dim3 grid((nout + DE_ROWS - 1) / DE_ROWS, groups, (T + tt - 1) / tt);
    switch (tt) {
        case 1: k_dense<1><<<grid, DE_THREADS, 0, st>>>(w.q, w.d, K / 32, nout, x, xs, y, ys, T); break;
        case 2: k_dense<2><<<grid, DE_THREADS, 0, st>>>(w.q, w.d, K / 32, nout, x, xs, y, ys, T); break;
        case 4: k_dense<4><<<grid, DE_THREADS, 0, st>>>(w.q, w.d, K / 32, nout, x, xs, y, ys, T); break;
        case 8: k_dense<8><<<grid, DE_THREADS, 0, st>>>(w.q, w.d, K / 32, nout, x, xs, y, ys, T); break;
        case 16: k_dense<16><<<grid, DE_THREADS, 0, st>>>(w.q, w.d, K / 32, nout, x, xs, y, ys, T); break;
        default: k_dense<32><<<grid, DE_THREADS, 0, st>>>(w.q, w.d, K / 32, nout, x, xs, y, ys, T); break;
    }
    ck("dense");
}
void draft_step(const uint16_t* w1, const uint16_t* w2, float* logits, int v0, int nv, const int* tok, int L, int i, unsigned long long* best, int blocks, cudaStream_t st, bool once) {
    need(w1 && w2 && logits && tok && best && nv >= 1 && L >= 1 && L <= DS_LANES && i >= 0 && i < DS_BLOCK && blocks >= 1 && (size_t) w2 % 16 == 0, "draft_step: its arguments");
    if (L == 1) k_draft_step<1><<<blocks, 256, 0, st>>>(w1, w2, logits, v0, nv, tok, L, i, best, once);
    else if (L == 2) k_draft_step<2><<<blocks, 256, 0, st>>>(w1, w2, logits, v0, nv, tok, L, i, best, once);
    else k_draft_step<DS_LANES><<<blocks, 256, 0, st>>>(w1, w2, logits, v0, nv, tok, L, i, best, once);
    ck("draft_step");
}

// ---- FNX_DS41_SHARE
static void need_stage(const StageShare& s, int T, const char* who) {
    bool all = s.in && s.words && s.streams && s.err && s.bar && (s.count == 2 || s.count == 4) && s.card >= 0 && s.card < s.count && T >= 1 && T <= MAXT && T <= s.rows && T <= s.in_rows;
    for (int c = 0; all && c < s.count; ++c) all = s.peer_in[c] && s.peer[c] && s.peer_streams[c];
    need(all, std::string(who) + ": two or four cards, their words, and 1 to " + std::to_string(std::min(MAXT, s.rows)) + " rows");
}
static ShareMix share_mixing(const StageShare& s, const ShareMixing& m, int T, const char* who) {
    need_stage(s, T, who);
    need(m.mix && m.m.scale && m.m.base && (m.set == 0 || m.set == 1), std::string(who) + ": the boundary whose mixing numbers are due");
    ShareMix a;
    a.s = s, a.scale = m.m.scale, a.base = m.m.base, a.mix = m.mix, a.eps = m.eps, a.hc_eps = m.hc_eps, a.set = m.set, a.T = T;
    return a;
}
static ShareArgs share_args(const StageShare& s, float* R, const float* mix, const HcWrite& w, const HcMix& m, const HcRead& r, int set, int T, float eps, float hc_eps, const char* who) {
    need_stage(s, T, who);
    need(R && mix && (!w.y || w.ys >= N) && m.fn && r.norm && r.tq && r.td, std::string(who) + ": its arguments");
    ShareArgs a{};
    a.s = s, a.set = set;
    a.h = HcArgs{R, const_cast<float*>(mix), w.y, w.ys, m.fn, m.scale, m.base, r.norm, r.x, (block_q8_1*) r.xq, r.tq, r.td, nullptr, nullptr, nullptr, s.err, T, eps, hc_eps, m.once};
    return a;
}
void share_attention(const StageShare& s, float* R, const float* mix, const HcWrite& w, const HcMix& m, const HcRead& r, int T, float eps, float hc_eps, cudaStream_t st, bool one) {
    const ShareArgs a = share_args(s, R, mix, w, m, r, 1, T, eps, hc_eps, "share_attention");
    if (one && s.count == 2) k_share<2, SH_EITHER><<<SH_WORKERS + s.apart, SH_THREADS, 0, st>>>(a);
    else if (one) k_share<4, SH_EITHER><<<SH_WORKERS + s.apart, SH_THREADS, 0, st>>>(a);
    else if (s.count == 2) k_share<2, SH_ATTN><<<SH_WORKERS + s.apart, SH_THREADS, 0, st>>>(a);
    else k_share<4, SH_ATTN><<<SH_WORKERS + s.apart, SH_THREADS, 0, st>>>(a);
    ck("share_attention");
}
void share_ffn(const StageShare& s, float* R, const float* mix, const HcWrite& w, const HcMix& m, const HcRead& r, const RouteW& rw, const RouteOut& o,
               const Publish* pub, int T, float eps, float hc_eps, cudaStream_t st, bool one) {
    ShareArgs a = share_args(s, R, mix, w, m, r, 0, T, eps, hc_eps, "share_ffn");
    need(w.y && w.ys == N && r.x && r.xq && rw.W16 && o.soft, "share_ffn: this card's part of the output, the row as fp32 and q8_1 too, the router as BF16, and RouteOut::soft");
    // (the blocks that write the request's rows ask s.err, the one that releases its number pub->err: a flag that only one of them saw would be a request in parts)
    need(!pub || pub->err == s.err, "share_ffn: a request that asks another error word than the boundary's blocks");
    a.r = route_args(rw, r.x, o, pub, T, NEXP, TOPK);
    a.ffn = true;
    if (one && s.count == 2) k_share<2, SH_EITHER><<<SH_WORKERS + 1 + s.apart, SH_THREADS, 0, st>>>(a);
    else if (one) k_share<4, SH_EITHER><<<SH_WORKERS + 1 + s.apart, SH_THREADS, 0, st>>>(a);
    else if (s.count == 2) k_share<2, SH_FFN><<<SH_WORKERS + 1 + s.apart, SH_THREADS, 0, st>>>(a);
    else k_share<4, SH_FFN><<<SH_WORKERS + 1 + s.apart, SH_THREADS, 0, st>>>(a);
    ck("share_ffn");
}
void share_sum(const StageShare& s, float* y, int T, const ShareMixing& before, cudaStream_t st, const Combine* from) {
    need_stage(s, T, "share_sum");
    need(y, "share_sum: this card's part");
    const ShareMix m = before.mix ? share_mixing(s, before, T, "share_sum") : ShareMix{};
    const int workers = std::min(40, T * (N / 2) / SH_THREADS), blocks = workers + (before.mix ? T : 0) + s.apart;
    need(!from || (from->part && from->gmask && from->sh && from->ps >= N && from->ps % 2 == 0 && from->shs >= N && from->shs % 2 == 0), "share_sum: the experts' rows, masks and the shared expert's");
    const Combine f = from ? *from : Combine{};   // (set 1: that of a stage_sum with an odd call, the FFN's)
    if (s.count == 2 && from) k_share_sum<2, true><<<blocks, SH_THREADS, 0, st>>>(s, y, T, 1, workers, m, f);
    else if (s.count == 2) k_share_sum<2, false><<<blocks, SH_THREADS, 0, st>>>(s, y, T, 1, workers, m, f);
    else if (from) k_share_sum<4, true><<<blocks, SH_THREADS, 0, st>>>(s, y, T, 1, workers, m, f);
    else k_share_sum<4, false><<<blocks, SH_THREADS, 0, st>>>(s, y, T, 1, workers, m, f);
    ck("share_sum");
}
void share_mixes(const StageShare& s, const ShareMixing& m, int T, cudaStream_t st) {
    if (!m.mix) return;
    k_share_mixes<<<T, SH_THREADS, 0, st>>>(share_mixing(s, m, T, "share_mixes"));
    ck("share_mixes");
}
void share_streams(const StageShare& s, float* R, int T, cudaStream_t st) {
    need_stage(s, T, "share_streams");
    need(R, "share_streams: the streams");
    const int blocks = std::min(80, T * (D / 2) / s.count / SH_THREADS) + s.apart;
    if (s.count == 2) k_share_streams<2><<<blocks, SH_THREADS, 0, st>>>(s, R, T);
    else k_share_streams<4><<<blocks, SH_THREADS, 0, st>>>(s, R, T);
    ck("share_streams");
}

// Matrix rows a warp. From three activation rows on, four matrix rows a warp share each load of the activations (16 rows of a layer's input: 31 us, 50 with one). Fewer: enough blocks to
// fill the memory's queue matter more. ahead (measured on a stage of four, 2026-12-23): one at one activation row; two from three on where there are fewer than 3,072 matrix rows, as four
// would leave SMs with nothing, and from six on everywhere, as four would fill an SM with one block
static int dense_layout(int T, int rows, bool ahead) {
    if (ahead && T == 1) return 1;
    if (ahead && T > 2 && T <= 8 && (rows < 3072 || T >= 6)) return 2;
    return T > 2 || rows >= 8192 ? 4 : rows >= 3072 ? 2 : 1;
}
void dense_rows(const DenseSeg* s, int n, int T, cudaStream_t st, int per_warp, bool halves, bool ahead, bool once) {
    need_rows(T, "dense_rows");
    need(s && n >= 1 && n <= DENSE_SEGS && (per_warp == 0 || per_warp == 1 || per_warp == 2 || per_warp == 4), "dense_rows: its arguments");
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        need(s[i].w.q && s[i].w.d && s[i].xq && s[i].xd && s[i].y && s[i].rows > 0 && s[i].cols > 0 && s[i].cols % 32 == 0 && s[i].xs >= s[i].cols &&
                 s[i].xs % 32 == 0 && s[i].ys >= s[i].rows && (size_t) s[i].w.q % 16 == 0 && (size_t) s[i].xq % 16 == 0,
             "dense_rows: a matrix, or rows not 16-byte aligned");
        rows += s[i].rows;
    }
    if (T > DR_ROWS) {   // two launches: 32 sums a matrix row leave an SM a block or two (a stage of two cards' last projection: 157 us, 101 so)
        DenseSeg rest[DENSE_SEGS];
        for (int i = 0; i < n; ++i) {
            rest[i] = s[i];
            rest[i].xq += (size_t) DR_ROWS * s[i].xs, rest[i].xd += (size_t) DR_ROWS * (s[i].xs / 32), rest[i].y += (size_t) DR_ROWS * s[i].ys;
        }
        dense_rows(s, n, DR_ROWS, st, per_warp, halves, ahead);   // (these weights are read again)
        return dense_rows(rest, n, T - DR_ROWS, st, per_warp, halves, ahead, once);
    }
    const int R = per_warp ? per_warp : dense_layout(T, rows, ahead), block = R * (DR_THREADS / 32);
    need(ahead || !once, "dense_rows: weights read once go with loads ahead of the sums");
    DenseArgs a{};
    a.T = T;
    a.once = once;
    int blocks = 0;
    for (int i = 0; i < DENSE_SEGS; ++i) {
        a.s[i] = s[std::min(i, n - 1)];
        if (i < n) blocks += (s[i].rows + block - 1) / block;
        a.end[i] = blocks;
    }
    if (R == 1) dense_launch<1>(a, blocks, st, halves, ahead);
    else if (R == 2) dense_launch<2>(a, blocks, st, halves, ahead);
    else dense_launch<4>(a, blocks, st, halves, ahead);
    ck("dense_rows");
}
void dense_rows_mixing(const DenseSeg* s, int n, int T, const StageShare& share, const ShareMixing& m, cudaStream_t st, bool halves, bool ahead, bool once) {
    if (!m.mix) return dense_rows(s, n, T, st, 0, halves, ahead, once);
    need(T >= 1 && T <= MAXT && T <= DR_ROWS && s && n >= 1 && n <= DENSE_SEGS, "dense_rows_mixing: its arguments");
    int rows = 0;
    for (int i = 0; i < n; ++i) rows += s[i].rows;
    const int R = dense_layout(T, rows, ahead), block = R * (DR_THREADS / 32);
    DenseArgs a{};
    a.T = T;
    a.once = once;
    a.mix = share_mixing(share, m, T, "dense_rows_mixing");
    int blocks = 0;
    for (int i = 0; i < DENSE_SEGS; ++i) {
        a.s[i] = s[std::min(i, n - 1)];
        if (i < n) blocks += (s[i].rows + block - 1) / block;
        a.end[i] = blocks;
    }
    if (R == 1) dense_launch<1, true>(a, blocks + T, st, halves, ahead);
    else if (R == 2) dense_launch<2, true>(a, blocks + T, st, halves, ahead);
    else dense_launch<4, true>(a, blocks + T, st, halves, ahead);
    ck("dense_rows_mixing");
}

void quantize_rows(const float* x, int xs, int n, void* q, int8_t* tq, float* td, int T, cudaStream_t st) {
    need_rows(T, "quantize_rows");
    need(x && (q || tq) && n > 0 && n % 32 == 0 && xs >= n && !tq == !td, "quantize_rows: its arguments");
    k_quantize_rows<<<dim3((n / 32 + 7) / 8, T), 256, 0, st>>>(x, xs, n, (block_q8_1*) q, tq, td);
    ck("quantize_rows");
}

void q81_f16(const void* q, int n, int T, uint16_t* y, cudaStream_t st) {
    need(T >= 1 && q && y && n > 0 && n % 32 == 0, "q81_f16: its arguments");
    k_q81_f16<<<dim3((n + 255) / 256, T), 256, 0, st>>>((const block_q8_1*) q, n / 32, (__half*) y);
    ck("q81_f16");
}

// ---- a matrix's longest row and largest element (ds41_attn_range.hpp)
__global__ void k_matrix_most(const int8_t* q, const uint16_t* d, int kb, int rows, unsigned* words) {   // a warp a row in turn, a lane a block
    const int lane = threadIdx.x & 31, warps = blockDim.x / 32;
    float longest = 0.0f, most = 0.0f;
    const auto more = [](float a, float b) { return isfinite(b) ? fmaxf(a, b) : INFINITY; };   // (what is not finite stays)
    for (int r = blockIdx.x * warps + (threadIdx.x >> 5); r < rows; r += gridDim.x * warps) {
        float sum = 0.0f;
        for (int b = lane; b < kb; b += 32) {
            const int4* v = reinterpret_cast<const int4*>(q + ((size_t) r * kb + b) * 32);
            int s = 0, top = 0;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int w[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s = __dp4a(w[j], w[j], s);
#pragma unroll
                    for (int k = 0; k < 32; k += 8) top = max(top, abs((int) (int8_t) (w[j] >> k)));
                }
            }
            const float scale = fabsf(__half2float(__ushort_as_half(d[(size_t) r * kb + b])));
            sum += scale * scale * (float) s, most = more(most, scale * (float) top);
        }
        longest = more(longest, wsum(sum));
    }
    atomicMax(words, __float_as_uint(longest)), atomicMax(words + 1, __float_as_uint(most));   // (floats that are not negative lie in the order of their bits)
}
MatrixMost matrix_most(const Q8S& w, int K, int rows, unsigned* words, cudaStream_t st) {
    need(w.q && w.d && words && K >= 32 && K % 32 == 0 && rows >= 1 && (size_t) w.q % 16 == 0, "matrix_most: Q8_0 rows in the split layout and two words");
    bool ok = cudaMemsetAsync(words, 0, 8, st) == cudaSuccess;
    k_matrix_most<<<std::min(640, (rows + 7) / 8), 256, 0, st>>>(w.q, w.d, K / 32, rows, words);
    ck("matrix_most");
    float got[2];
    ok = ok && cudaMemcpyAsync(got, words, 8, cudaMemcpyDeviceToHost, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
    need(ok, "matrix_most: its answer did not come back");
    return {std::sqrt(got[0]), got[1]};
}

}  // namespace fnx::ds41
