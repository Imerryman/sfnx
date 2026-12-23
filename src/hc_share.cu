#include "hc_share.hpp"
#include "modules.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "common.cuh"
#include "lost_word.cuh"
#include "weight_load.cuh"

namespace fnx {

struct Q8Twin {   // kernels.cu's
    const char* q8;
    size_t bytes;
    int8_t* tq;
    float* td;
};
std::vector<Q8Twin>& q8_twins();

namespace {

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float bf(uint16_t h) { return __uint_as_float((unsigned) h << 16); }
__device__ __forceinline__ float f16(uint16_t h) { return __half2float(__ushort_as_half(h)); }

}  // namespace

#include "hc.cuh"

namespace {

__host__ __device__ constexpr int lo0(int c) { return c * H_UB / NCARD; }   // card c's blocks of lo: [lo0(c), lo0(c + 1))
constexpr int rows_of(int c) { return (lo0(c + 1) - lo0(c)) * 32 + (c ? 0 : HC); }   // the inject rows are card 0's
constexpr int most_rows() {
    int m = 0;
    for (int c = 0; c < NCARD; ++c) m = rows_of(c) > m ? rows_of(c) : m;
    return m;
}
// a card's rows go to SH_SUB groups a slice of 512 columns, a block each; a warp holds four rows, so groups are of whole warps
constexpr int SH_BLOCKS = H_UBLOCKS, SH_SUB = SH_BLOCKS / H_NS, SH_RPG = ((most_rows() + SH_SUB - 1) / SH_SUB + 3) / 4 * 4;
constexpr int SH_DT = (SH_RPG * H_TPRD > H_UPC * H_TPRU ? SH_RPG * H_TPRD : H_UPC * H_TPRU) / 32 * 32 + 32, SH_W = SH_DT / 32;
static_assert(SH_SUB * H_NS == SH_BLOCKS && SH_W >= MAXT, "a block a slice and group; a warp a row at the end");
constexpr int LW = 9;   // words a block of lo: four int8 each, then its scale
constexpr size_t SET = (size_t) MAXT * (H_UB * LW + HC);

__device__ __forceinline__ void put(unsigned long long* p, unsigned v, unsigned tag) {
    *(volatile unsigned long long*) p = (unsigned long long) v | ((unsigned long long) tag << 32);
}
__device__ __forceinline__ unsigned take(const unsigned long long* p, unsigned tag, unsigned* err) {
    const long long t0 = clock64();
    for (;;) {
        const unsigned long long w = *(const volatile unsigned long long*) p;
        if ((unsigned) (w >> 32) == tag) return (unsigned) w;
        if (word_lost(t0, err)) return 0;
    }
}

// k_hc's steps, its comments there; what differs: the down rows are the card's own, and lo comes from every card
template <int T>
__global__ void __launch_bounds__(SH_DT, 1) k_hc_share(HcArgs a, HcShare h, const unsigned* tagp, int call) {
    __shared__ __align__(16) float xs[T][H_SL];
    __shared__ __align__(16) int8_t xq[T][H_SL];
    __shared__ float xd[T][H_SL / 32];
    __shared__ float red[T][SH_W];
    __shared__ __align__(4) int8_t bq[SH_W][32];
    __shared__ float bd[SH_W];
    HcUp<T>& up = *reinterpret_cast<HcUp<T>*>(&xs[0][0]);
    auto& lq = up.lq;
    auto& ld = up.ld;
    auto& rs = up.rs;
    auto& ms = up.ms;
    auto& gs = up.gs;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, b = blockIdx.x;
    const bool has_inj = a.w_inj || a.inj_q8;
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const size_t set = (tag & 1u) * SET;
    const int first = lo0(h.card), nb = lo0(h.card + 1) - first;
    const bool inj_mine = h.card == 0 && has_inj;
    // ---------------- down: slice s of 512 columns, the card's rows [grp * SH_RPG, ..) of it
    const int s = b / SH_SUB, grp = b % SH_SUB, col0 = s * H_SL, c = col0 / N, i0 = col0 - c * N;
    {
        float r[T];
        if (t < H_SL) {
            const float wn = a.w_norm[col0 + t];
#pragma unroll
            for (int k = 0; k < T; ++k) r[k] = rprime(a, k, c, i0 + t);
#pragma unroll
            for (int k = 0; k < T; ++k) xs[k][t] = r[k] * wn;
        }
        if (grp == 0) {
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float v = wsum(t < H_SL ? r[k] * r[k] : 0.f);
                if (lane == 0) red[k][warp] = v;
            }
        }
    }
    __syncthreads();
    if (grp == 0 && t < T) {
        float v = 0.f;
        for (int w = 0; w < H_SL / 32; ++w) v += red[t][w];
        a.ssp[(size_t) t * H_NS + s] = v;
    }
    for (int q = warp; q < T * (H_SL / 32); q += SH_W) {
        const int k = q / (H_SL / 32), blk = q % (H_SL / 32);
        q8_block(xs[k][blk * 32 + lane], &xq[k][blk * 32], &xd[k][blk]);
    }
    __syncthreads();
    {
        constexpr int NQ = H_SL / 8 / H_TPRD;
        const int j = t % H_TPRD, at = grp * SH_RPG + t / H_TPRD, mine = nb * 32 + (inj_mine ? HC : 0);
        const bool live = t / H_TPRD < SH_RPG && at < mine;
        const int row = at < nb * 32 ? first * 32 + at : LR + at - nb * 32, rr = live ? row : 0;
        if (rr < LR || a.inj_q8) {
            const uint2* w2 = reinterpret_cast<const uint2*>(a.w_down.q + (size_t) rr * D + col0);
            const uint16_t* wd = a.w_down.d + ((size_t) rr * D + col0) / 32;
            uint2 u[NQ];
            float sc[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                u[q] = weights_at(w2 + q * H_TPRD + j);
                sc[q] = f16(__ldg(wd + (q * H_TPRD + j) / 4));
            }
#pragma unroll 1
            for (int k = 0; k < T; ++k) {
                float acc = 0.f;
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const int ch = q * H_TPRD + j;
                    acc = fmaf(sc[q] * xd[k][ch / 4], (float) dot8i(u[q], *reinterpret_cast<const int2*>(&xq[k][ch * 8])), acc);
                }
                for (int o = 1; o < H_TPRD; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (live && j == 0) a.part[((size_t) s * T + k) * H_ROWS + row] = acc;
            }
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(a.w_inj + (size_t) (rr - LR) * D + col0);
            uint4 u[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) u[q] = weights_at(w4 + q * H_TPRD + j);
#pragma unroll 1
            for (int k = 0; k < T; ++k) {
                float acc = 0.f;
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const int ch = q * H_TPRD + j;
                    const uint16_t* hh = reinterpret_cast<const uint16_t*>(&u[q]);
                    const float4 x0 = *reinterpret_cast<const float4*>(&xs[k][ch * 8]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&xs[k][ch * 8 + 4]);
                    acc += bf(hh[0]) * x0.x + bf(hh[1]) * x0.y + bf(hh[2]) * x0.z + bf(hh[3]) * x0.w + bf(hh[4]) * x1.x +
                           bf(hh[5]) * x1.y + bf(hh[6]) * x1.z + bf(hh[7]) * x1.w;
                }
                for (int o = 1; o < H_TPRD; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (live && j == 0) a.part[((size_t) s * T + k) * H_ROWS + row] = acc;
            }
        }
    }
    const int uj = t % H_TPRU, udd = t / H_TPRU;
    const bool ulive = t < H_UPC * H_TPRU && uj < H_UB;
    uint4 wq[HC][2] = {};
    uint16_t wsh[HC] = {};
    if (ulive)
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            const size_t urow = (size_t) cc * N + b * H_UPC + udd;
            const uint4* wp = reinterpret_cast<const uint4*>(a.w_up.q + urow * LR + uj * 32);
            wq[cc][0] = weights_at(wp);
            wq[cc][1] = weights_at(wp + 1);
            wsh[cc] = __ldg(a.w_up.d + urow * (LR / 32) + uj);
        }
    grid_sync(a.bar, a.err, SH_BLOCKS);
    // ---------------- reduce: the card's items (token k, lo block) and its inject rows, a warp each, to every card
    for (int it = warp * SH_BLOCKS + b, n = T * nb + (inj_mine ? T : 0); it < n; it += SH_W * SH_BLOCKS) {
        const bool inj_item = it >= T * nb;
        const int k = inj_item ? it - T * nb : it / nb, lb = inj_item ? 0 : first + it % nb;
        const bool active = !inj_item || lane < HC;
        const int r = !active ? 0 : inj_item ? LR + lane : lb * 32 + lane;
        float pv[H_NS];
#pragma unroll
        for (int q = 0; q < H_NS; ++q) pv[q] = __ldcg(a.part + ((size_t) q * T + k) * H_ROWS + r);
        float sum = 0.f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            float p = 0.f;
#pragma unroll
            for (int ss = 0; ss < H_SPS; ++ss) p += pv[cc * H_SPS + ss];
            sum = fmaf(rs_of(a, k, cc), p, sum);
        }
        if (inj_item) {
            if (active)
#pragma unroll
                for (int g = 0; g < NCARD; ++g) put(h.peer[g] + set + (size_t) MAXT * H_UB * LW + k * HC + lane, __float_as_uint(sum), tag);
        } else {
            q8_block(silu_(sum / (float) HC), bq[warp], &bd[warp]);
            __syncwarp();
            if (lane < LW) {
                const unsigned v = lane < 8 ? reinterpret_cast<const unsigned*>(bq[warp])[lane] : __float_as_uint(bd[warp]);
#pragma unroll
                for (int g = 0; g < NCARD; ++g) put(h.peer[g] + set + (size_t) (k * H_UB + lb) * LW + lane, v, tag);
            }
        }
    }
    // ---------------- lo of every card (xs and xq are done with: every thread is past the barrier)
    if (t < T * HC) rs[t / HC][t % HC] = rs_of(a, t / HC, t % HC);
    for (int e = t; e < T * H_UB * LW; e += SH_DT) {
        const unsigned v = take(h.in + set + e, tag, a.err);
        const int k = e / (H_UB * LW), i = e % (H_UB * LW), lb = i / LW, w = i % LW;
        if (w < 8) reinterpret_cast<unsigned*>(&lq[k][lb * 32])[w] = v;
        else ld[k][lb] = __uint_as_float(v);
    }
    if (b == 0 && has_inj && t < T * HC) a.inject[t] = __uint_as_float(take(h.in + set + (size_t) MAXT * H_UB * LW + t, tag, a.err));
    __syncthreads();
    // ---------------- up, the block's 32 columns
    float wsc[HC];
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) wsc[cc] = ulive ? f16(wsh[cc]) : 0.f;
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        const int4* xp = reinterpret_cast<const int4*>(&lq[k][(ulive ? uj : 0) * 32]);
        const int4 x0 = xp[0], x1 = xp[1];
        const float dl = ld[k][ulive ? uj : 0];
        float acc[HC];
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            const uint4 w0 = wq[cc][0], w1 = wq[cc][1];
            int sacc = __dp4a((int) w0.x, x0.x, 0);
            sacc = __dp4a((int) w0.y, x0.y, sacc);
            sacc = __dp4a((int) w0.z, x0.z, sacc);
            sacc = __dp4a((int) w0.w, x0.w, sacc);
            sacc = __dp4a((int) w1.x, x1.x, sacc);
            sacc = __dp4a((int) w1.y, x1.y, sacc);
            sacc = __dp4a((int) w1.z, x1.z, sacc);
            sacc = __dp4a((int) w1.w, x1.w, sacc);
            acc[cc] = wsc[cc] * dl * (float) sacc;
        }
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
#pragma unroll
            for (int o = 1; o < H_TPRU; o <<= 1) acc[cc] += __shfl_xor_sync(0xffffffffu, acc[cc], o);
            if (t < H_UPC * H_TPRU && uj == 0) gs[k][cc][udd] = acc[cc];
        }
    }
    __syncthreads();
    for (int e = t; e < T * HC * H_UPC; e += SH_DT) {
        const int col = e % H_UPC, cc = (e / H_UPC) % HC, k = e / (H_UPC * HC), dc = b * H_UPC + col;
        const float rv = rprime(a, k, cc, dc);
        if (a.bo) a.R[(size_t) k * D + cc * N + dc] = rv;
        gs[k][cc][col] = sigm(gs[k][cc][col]) * (rv * a.w_norm[cc * N + dc] * rs[k][cc]);
    }
    __syncthreads();
    for (int e = t; e < T * H_UPC; e += SH_DT) {
        const int col = e % H_UPC, k = e / H_UPC;
        const float sum = (gs[k][0][col] + gs[k][1][col] + gs[k][2][col] + gs[k][3][col]) / (float) HC;
        a.mixed[(size_t) k * N + b * H_UPC + col] = sum;
        ms[k][col] = sum;
    }
    if (!a.q8) return;
    __syncthreads();
    if (warp < T) {
        const float xi = ms[warp][lane];
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float dq = amax / 127.0f;
        block_q8_1& yq = a.q8[(size_t) warp * (N / 32) + b];
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / dq);
        yq.qs[lane] = qv;
        if (lane == 0) yq.ds = make_half2(__float2half(dq), __float2half(sm));
        if (a.tq) {
            a.tq[(size_t) warp * N + b * 32 + lane] = qv;
            if (lane == 0) a.td[(size_t) warp * (N / 32) + b] = __half2float(__float2half(dq));
        }
    }
}

}  // namespace

size_t hc_share_words() { return 2 * SET; }

bool hc_share_fits() {
    int dev = 0, sms = 0;
    return NCARD > 1 && cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms >= SH_BLOCKS;
}

void hc_read_shared(float* R, const float* bo, const float* inj_prev, const float* w_norm, const Q8S& w_down, const Q8S& w_up, const uint16_t* w_inj,
                    bool inj_q8, float eps, float* mixed, float* inject, float* scratch, unsigned* err, int T, const HcShare& h, const unsigned* tag, int call,
                    void* st, void* q8) {
    if (w_down.h || w_up.h) throw std::runtime_error("hc_read_shared: a 16-bit matrix");
    if (T < 1 || T > MAXT || call < 0 || call >= RING_CALLS) throw std::runtime_error("hc_read_shared: " + std::to_string(T) + " rows, call " + std::to_string(call));
    HcArgs a{R, bo, inj_prev, w_norm, w_down, w_up, w_inj, inj_q8, eps, mixed, inject, nullptr, nullptr, nullptr, nullptr, nullptr, err, (block_q8_1*) q8};
    a.part = scratch;
    a.ssp = a.part + (size_t) H_NS * T * H_ROWS;
    a.bar = (unsigned*) (scratch + hc_scratch_floats(MAXT) - 1);   // hc_read's own counter: the same grid, so the same generations
    if (q8)
        for (const Q8Twin& w : q8_twins())
            if ((const char*) q8 >= w.q8 && (const char*) q8 < w.q8 + w.bytes) {
                const size_t r = (size_t) ((const char*) q8 - w.q8) / ((size_t) (N / 32) * sizeof(block_q8_1));
                a.tq = w.tq + r * N, a.td = w.td + r * (N / 32);
                break;
            }
    cudaStream_t s = (cudaStream_t) st;
    switch (T) {
#define FNX_T(n) case n: k_hc_share<n><<<SH_BLOCKS, SH_DT, 0, s>>>(a, h, tag, call); break;
        FNX_T(1) FNX_T(2) FNX_T(3) FNX_T(4) FNX_T(5) FNX_T(6) FNX_T(7) FNX_T(8)
        FNX_T(9) FNX_T(10) FNX_T(11) FNX_T(12) FNX_T(13) FNX_T(14) FNX_T(15) FNX_T(16)
#undef FNX_T
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("hc_read_shared: ") + cudaGetErrorString(e));
}

}  // namespace fnx

FNX_CODE_MODULE
