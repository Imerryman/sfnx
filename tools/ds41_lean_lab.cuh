// For ds41_iq_test alone: the kernels agent's lean experts (FNX_DS41_LEAN_EXPERTS), copied word for word from its lab branch
// ds41/window-next-20261223 at 84f4642 (src/ds41_mxs.cuh, ds41_kernels.cu, ds41_weights.cuh), so that experts_iq is timed against them as well.
// Not in the engine; gone once they are.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "../src/ds41_kernels.hpp"
namespace fnx::ds41::lean {
constexpr unsigned FULL = 0xffffffffu;
__device__ __forceinline__ int ggml_cuda_dp4a(int a, int b, int c) { return __dp4a(a, b, c); }   // (vecdotq.cuh's on sm_61 and later)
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

template <class V>   // int4 or uint4
__device__ __forceinline__ V weight16(const void* p, bool once) {
    V v;
    if (once) asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    else v = *static_cast<const V*>(p);
    return v;
}

constexpr int GU_THREADS = 256, GU_RPW = 2, GU_ROWS = GU_THREADS / 32 * GU_RPW, GU_KB = N / 32;
constexpr int DN_THREADS = 256, DN_WARPS = DN_THREADS / 32, DN_RPG = 4;

// prmt.b32: each nibble of sel's low half picks a byte of hi:lo by its low three bits; a set top bit gives that byte's
// sign over the whole byte instead: 0 for every table here (their bytes are below 128)
__device__ __forceinline__ int mxs_pick(unsigned lo, unsigned hi, unsigned sel) {
    int r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(sel));
    return r;
}
// ggml's MXFP4 table (E2M1 x 2) by a code's low three bits, and 12 +- it
constexpr unsigned MXS_M0 = 0x03020100u, MXS_M1 = 0x0c080604u;
constexpr unsigned MXS_P0 = 0x0f0e0d0cu, MXS_P1 = 0x18141210u;
constexpr unsigned MXS_N0 = 0x090a0b0cu, MXS_N1 = 0x00040608u;

// a weight block decoded for a job's rows. Few rows: the positive values and the negated negative ones apart (two
// products a word, no bias). More: every value + 12, the activation block's -12 x sum making it up
template <bool BIAS> struct MxsW {
    int v[BIAS ? 8 : 16];
    float d;
};
template <bool BIAS>
__device__ __forceinline__ MxsW<BIAS> mxs_w(const uint4& c, unsigned e) {
    MxsW<BIAS> w;
    const unsigned x[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned p = x[i], n = p ^ 0x88888888u;
        if constexpr (BIAS) {
            w.v[2 * i] = mxs_pick(MXS_P0, MXS_P1, p) | mxs_pick(MXS_N0, MXS_N1, n);
            w.v[2 * i + 1] = mxs_pick(MXS_P0, MXS_P1, p >> 16) | mxs_pick(MXS_N0, MXS_N1, n >> 16);
        } else {
            w.v[2 * i] = mxs_pick(MXS_M0, MXS_M1, p);
            w.v[2 * i + 1] = mxs_pick(MXS_M0, MXS_M1, p >> 16);
            w.v[8 + 2 * i] = mxs_pick(MXS_M0, MXS_M1, n);
            w.v[8 + 2 * i + 1] = mxs_pick(MXS_M0, MXS_M1, n >> 16);
        }
    }
    w.d = __uint_as_float(e << 23) * 0.5f;   // (e 0 is 2^-128: flushed to 0 here and in mx_blk alike)
    return w;
}
struct MxsY {
    int4 a, b;
    float d;
    int c;
};
__device__ __forceinline__ int mxs_bias(const int4& a, const int4& b) {
    constexpr int ONE = 0x01010101;
    int s = ggml_cuda_dp4a(ONE, a.x, 0);
    s = ggml_cuda_dp4a(ONE, a.y, s), s = ggml_cuda_dp4a(ONE, a.z, s), s = ggml_cuda_dp4a(ONE, a.w, s);
    s = ggml_cuda_dp4a(ONE, b.x, s), s = ggml_cuda_dp4a(ONE, b.y, s), s = ggml_cuda_dp4a(ONE, b.z, s), s = ggml_cuda_dp4a(ONE, b.w, s);
    return -12 * s;
}
__device__ __forceinline__ int mxs_dp(const int* v, const MxsY& y, int s) {
    s = ggml_cuda_dp4a(v[0], y.a.x, s), s = ggml_cuda_dp4a(v[1], y.a.y, s), s = ggml_cuda_dp4a(v[2], y.a.z, s);
    s = ggml_cuda_dp4a(v[3], y.a.w, s), s = ggml_cuda_dp4a(v[4], y.b.x, s), s = ggml_cuda_dp4a(v[5], y.b.y, s);
    return ggml_cuda_dp4a(v[7], y.b.w, ggml_cuda_dp4a(v[6], y.b.z, s));
}
template <bool BIAS>
__device__ __forceinline__ float mxs_dot(const MxsW<BIAS>& w, const MxsY& y) {
    int s;
    if constexpr (BIAS) s = mxs_dp(w.v, y, y.c);
    else s = mxs_dp(w.v, y, 0) - mxs_dp(w.v + 8, y, 0);
    return w.d * y.d * (float) s;
}

struct MxsArgs {
    const uint8_t* p;        // expert e's slice of the matrix, its two planes: at ep[e], or at p + e * stride
    size_t stride;
    const char* const* ep;
    int ffs;
    const Job* jobs;
    const int* njobs;
    const int8_t* x;         // gate|up: the window's rows of x, [T][N] int8 (16-byte aligned rows) and their [T][N / 32] scales
    const float* xd;
    float* gu;               // [pick][2 ffs]
    const float* pw;
    float lim;
    int8_t* h;               // [pick][ffs] int8 (16-byte aligned rows) and their [pick][ffs / 32] scales
    float* hd;
    float* out;              // [pick] rows at stride os
    int os;
    bool once = false;       // the lean products: weights as weight16 has them
};
// AHEAD (the lean kernels): the number of jobs and this block's own on their way together. A block past the last one reads what an earlier window left there, and leaves
template <bool AHEAD = false>
__device__ __forceinline__ const uint8_t* mxs_job(const MxsArgs& a, Job& jb) {
    if constexpr (AHEAD) {
        const unsigned jobs = *a.njobs;
        if (threadIdx.x == 0) jb = a.jobs[blockIdx.y];
        if (blockIdx.y >= jobs) return nullptr;
    } else {
        if (blockIdx.y >= *a.njobs) return nullptr;
        if (threadIdx.x == 0) jb = a.jobs[blockIdx.y];
    }
    __syncthreads();
    return a.ep ? reinterpret_cast<const uint8_t*>(a.ep[jb.w]) : a.p + (size_t) jb.w * a.stride;   // null: a cold expert's, no work here
}

// FNX_DS41_LEAN_EXPERTS: the same sums in the same order with all of a step's loads before them, held there by a warp's barrier: one round trip to the memory a step, where the kernel above
// takes two for one or two rows, five for four and nine for eight. A weight row decoded when its turn comes; more than four rows of a job in fours. Few jobs have more than two, and all blocks of
// a launch pay for the registers of the largest: so three and four rows two at a time, behind one load of the weights
template <int TT>
__device__ __forceinline__ void mxs_gu_ahead(const MxsArgs& a, const Job& jb, const uint8_t* m, int r0, int lane, int first) {
    constexpr bool BIAS = TT > 2;
    constexpr int AT = TT > 2 ? 2 : TT;
    const int n = jb.n;
    const uint8_t* scale = m + (size_t) 2 * a.ffs * GU_KB * 16;
    int from[TT];
    float acc[GU_RPW][TT];
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        from[j] = jb.y[min(first + j, n - 1)] * GU_KB;
#pragma unroll
        for (int r = 0; r < GU_RPW; ++r) acc[r][j] = 0.0f;
    }
#pragma unroll 1
    for (int b = lane; b < GU_KB; b += 32) {
        uint4 c[GU_RPW];
        unsigned e[GU_RPW];
#pragma unroll
        for (int r = 0; r < GU_RPW; ++r) {
            const size_t at = (size_t) (r0 + r) * GU_KB + b;
            c[r] = weight16<uint4>(m + at * 16, a.once), e[r] = scale[at];
        }
#pragma unroll
        for (int j0 = 0; j0 < TT; j0 += AT) {
            MxsY y[AT];
#pragma unroll
            for (int j = 0; j < AT; ++j) {
                const int at = from[j0 + j] + b;
                const int4* q = reinterpret_cast<const int4*>(a.x) + 2 * at;
                y[j].a = q[0], y[j].b = q[1], y[j].d = a.xd[at];
            }
            __syncwarp();
            if constexpr (BIAS)
#pragma unroll
                for (int j = 0; j < AT; ++j) y[j].c = mxs_bias(y[j].a, y[j].b);
#pragma unroll
            for (int r = 0; r < GU_RPW; ++r) {
                const MxsW<BIAS> w = mxs_w<BIAS>(c[r], e[r]);
#pragma unroll
                for (int j = 0; j < AT; ++j) acc[r][j0 + j] += mxs_dot<BIAS>(w, y[j]);
            }
        }
    }
    each_sum(acc, lane, [&](int r, int j, float v) { if (first + j < n) a.gu[(size_t) jb.out[first + j] * 2 * a.ffs + r0 + r] = v; });
}
template <int CAP>
__global__ void __launch_bounds__(GU_THREADS, 4) k_mxs_gu_ahead(MxsArgs a) {   // (four blocks an SM, whatever that costs the jobs with more than two rows: with them it took 101 registers)
    __shared__ Job jb;
    const uint8_t* m = mxs_job<true>(a, jb);
    if (!m) return;
    const int lane = threadIdx.x & 31, r0 = blockIdx.x * GU_ROWS + (threadIdx.x >> 5) * GU_RPW, n = jb.n;
    if (n == 1) mxs_gu_ahead<1>(a, jb, m, r0, lane, 0);
    else if constexpr (CAP > 1) {
        if (n == 2) mxs_gu_ahead<2>(a, jb, m, r0, lane, 0);
        else if constexpr (CAP > 2)
            for (int first = 0; first < n; first += 4) mxs_gu_ahead<4>(a, jb, m, r0, lane, first);
    }
}

// h as k_ffn_h's, a warp a (row, FF block) of the job in turn, into the two planes the down products read
constexpr int MXS_H_BLOCKS = 4;
template <bool AHEAD>
__global__ void __launch_bounds__(256) k_mxs_h(MxsArgs a) {
    __shared__ Job jb;
    if (!mxs_job<AHEAD>(a, jb)) return;
    const int nb = a.ffs / 32, lane = threadIdx.x & 31;
    for (int i = blockIdx.x * 8 + (threadIdx.x >> 5); i < nb * jb.n; i += MXS_H_BLOCKS * 8) {
        const int fb = i % nb, p = jb.out[i / nb];
        const float* g = a.gu + (size_t) p * 2 * a.ffs + 32 * fb + lane;
        const float gv = fminf(g[0], a.lim), uv = fminf(fmaxf(g[a.ffs], -a.lim), a.lim);
        const float v = gv * sigm(gv) * uv * a.pw[p];
        const float amax = wmax(fabsf(v)), d = amax / 127.0f;
        a.h[(size_t) p * a.ffs + 32 * fb + lane] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
        if (lane == 0) a.hd[(size_t) p * nb + fb] = __half2float(__float2half(d));
    }
}

// down: k_ffn_down's groups of gs lanes, four output rows at a time. The job's h rows in shared memory: [n][nb][2] int4,
// then their scales and (more than two rows) their -12 x sums
struct MxsH {
    const int4* q;
    const float* d;
    const int* c;
};
// LEAN: a weight row decoded when its turn comes and the job's rows read again for each: four rows' values at a time are most of the 128 registers that let two blocks run on an SM.
// And all of a step's loads before its sums, as many steps for every lane (k_dense_rows' ASK)
template <int TT, bool HALVES, bool LEAN = false>
__device__ __forceinline__ void mxs_down_rows(const MxsArgs& a, const Job& jb, const uint8_t* m, const MxsH& h, int row, int gl, int gs, int first) {
    constexpr bool BIAS = TT > 2;
    const int nb = a.ffs / 32, n = jb.n;
    const uint8_t* scale = m + (size_t) N * nb * 16;
    float acc[DN_RPG][TT];
#pragma unroll
    for (int r = 0; r < DN_RPG; ++r)
#pragma unroll
        for (int j = 0; j < TT; ++j) acc[r][j] = 0.0f;
    if constexpr (LEAN) {
#pragma unroll 1
        for (int first_u = 0; first_u < nb; first_u += gs) {
            const int u = first_u + gl;
            uint4 c[DN_RPG];
            unsigned e[DN_RPG];
#pragma unroll
            for (int r = 0; r < DN_RPG; ++r) {
                const size_t at = (size_t) (row + r) * nb + min(u, nb - 1);
                c[r] = weight16<uint4>(m + at * 16, a.once), e[r] = scale[at];
            }
            __syncwarp();
            if (u >= nb) continue;
#pragma unroll
            for (int r = 0; r < DN_RPG; ++r) {
                const MxsW<BIAS> w = mxs_w<BIAS>(c[r], e[r]);
#pragma unroll
                for (int j = 0; j < TT; ++j)
                    if (first + j < n) {
                        const int at = (first + j) * nb + u;
                        acc[r][j] += mxs_dot<BIAS>(w, MxsY{h.q[2 * at], h.q[2 * at + 1], h.d[at], BIAS ? h.c[at] : 0});
                    }
            }
        }
    } else
    for (int u = gl; u < nb; u += gs) {
        MxsW<BIAS> w[DN_RPG];
#pragma unroll
        for (int r = 0; r < DN_RPG; ++r) {
            const size_t at = (size_t) (row + r) * nb + u;
            w[r] = mxs_w<BIAS>(reinterpret_cast<const uint4*>(m)[at], scale[at]);
        }
#pragma unroll
        for (int j = 0; j < TT; ++j)
            if (first + j < n) {
                const int at = (first + j) * nb + u;
                const MxsY y{h.q[2 * at], h.q[2 * at + 1], h.d[at], BIAS ? h.c[at] : 0};
#pragma unroll
                for (int r = 0; r < DN_RPG; ++r) acc[r][j] += mxs_dot<BIAS>(w[r], y);
            }
    }
    if constexpr (HALVES)
        if (gs >= 16) {   // (the loop below takes eleven instructions a step: four rows' sums as many as their products)
            const auto put = [&](int r, int j, float v) { if (first + j < n) a.out[(size_t) jb.out[first + j] * a.os + row + r] = v; };
            if (gs == 32) return each_sum(acc, gl, put);
            return each_sum<16>(acc, gl, put);
        }
#pragma unroll
    for (int r = 0; r < DN_RPG; ++r)
#pragma unroll
        for (int j = 0; j < TT; ++j)
            if (first + j < n) {
                float v = acc[r][j];
                for (int o = gs / 2; o; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
                if (gl == 0) a.out[(size_t) jb.out[first + j] * a.os + row + r] = v;
            }
}
template <int CAP, bool HALVES, bool LEAN>
__device__ __forceinline__ void mxs_down_block(const MxsArgs& a, int gs, int rpb) {
    __shared__ Job jb;
    extern __shared__ int4 mxs_hs[];
    const uint8_t* m = mxs_job<LEAN>(a, jb);
    if (!m) return;
    const int tid = threadIdx.x, nb = a.ffs / 32, n = jb.n;
    float* hd = reinterpret_cast<float*>(mxs_hs + 2 * n * nb);
    int* hc = reinterpret_cast<int*>(hd + n * nb);
    if constexpr (LEAN) {   // a thread's piece of the rows and its scale together
#pragma unroll 1
        for (int i = tid; i < 2 * n * nb; i += DN_THREADS) {
            const bool scale = i < n * nb;
            const int4 q = reinterpret_cast<const int4*>(a.h + (size_t) jb.out[i / (2 * nb)] * a.ffs)[i % (2 * nb)];
            const float d = a.hd[scale ? (size_t) jb.out[i / nb] * nb + i % nb : (size_t) jb.out[0] * nb];
            mxs_hs[i] = q;   // (no barrier of the warp before it: its lanes have not all a piece)
            if (scale) hd[i] = d;
        }
    } else {
        for (int i = tid; i < 2 * n * nb; i += DN_THREADS) mxs_hs[i] = reinterpret_cast<const int4*>(a.h + (size_t) jb.out[i / (2 * nb)] * a.ffs)[i % (2 * nb)];
        for (int i = tid; i < n * nb; i += DN_THREADS) hd[i] = a.hd[(size_t) jb.out[i / nb] * nb + i % nb];
    }
    __syncthreads();
    if (n > 2) {
        for (int i = tid; i < n * nb; i += DN_THREADS) hc[i] = mxs_bias(mxs_hs[2 * i], mxs_hs[2 * i + 1]);
        __syncthreads();
    }
    const MxsH h{mxs_hs, hd, hc};
    const int lane = tid & 31, gpw = 32 / gs, gl = lane % gs;
    for (int rr = ((tid >> 5) * gpw + lane / gs) * DN_RPG; rr < rpb; rr += DN_WARPS * gpw * DN_RPG) {
        const int row = blockIdx.x * rpb + rr;
        if (n == 1) mxs_down_rows<1, HALVES, LEAN>(a, jb, m, h, row, gl, gs, 0);
        else if constexpr (CAP > 1) {
            if (n == 2) mxs_down_rows<2, HALVES, LEAN>(a, jb, m, h, row, gl, gs, 0);
            else if constexpr (CAP > 2) {
                if constexpr (LEAN) {   // (more than four rows pick one expert seldom: in fours, and no code or registers for eight)
                    for (int first = 0; first < n; first += 4) mxs_down_rows<4, HALVES, true>(a, jb, m, h, row, gl, gs, first);
                } else if (n <= 4) mxs_down_rows<4, HALVES>(a, jb, m, h, row, gl, gs, 0);
                else if constexpr (CAP > 4)
                    for (int first = 0; first < n; first += 8) mxs_down_rows<8, HALVES>(a, jb, m, h, row, gl, gs, first);
            }
        }
    }
}
template <int CAP, bool HALVES>
__global__ void __launch_bounds__(DN_THREADS) k_mxs_down(MxsArgs a, int gs, int rpb) { mxs_down_block<CAP, HALVES, false>(a, gs, rpb); }
// FNX_DS41_LEAN_EXPERTS: four blocks at once on an SM
template <int CAP>
__global__ void __launch_bounds__(DN_THREADS, 4) k_mxs_down_lean(MxsArgs a, int gs, int rpb) { mxs_down_block<CAP, true, true>(a, gs, rpb); }
inline size_t mxs_down_smem(int rows, int nb) { return (size_t) rows * nb * (2 * sizeof(int4) + sizeof(float) + sizeof(int)); }


static int mxs_cap(int T) {
    const int m = std::min(T, JOB_ROWS);
    return m <= 2 ? m : m <= 4 ? 4 : 8;
}
static void mxs_launch_lean(const MxsArgs& g, const MxsArgs& d, dim3 gu, dim3 dn, int jobs, int cap, int gs, int rpb, size_t smem, cudaStream_t st) {
    if (cap == 1) k_mxs_gu_ahead<1><<<gu, GU_THREADS, 0, st>>>(g);
    else if (cap == 2) k_mxs_gu_ahead<2><<<gu, GU_THREADS, 0, st>>>(g);
    else k_mxs_gu_ahead<4><<<gu, GU_THREADS, 0, st>>>(g);
    k_mxs_h<true><<<dim3(MXS_H_BLOCKS, jobs), 256, 0, st>>>(g);
    if (cap == 1) k_mxs_down_lean<1><<<dn, DN_THREADS, smem, st>>>(d, gs, rpb);
    else if (cap == 2) k_mxs_down_lean<2><<<dn, DN_THREADS, smem, st>>>(d, gs, rpb);
    else k_mxs_down_lean<4><<<dn, DN_THREADS, smem, st>>>(d, gs, rpb);
}

// experts_split as FNX_DS41_LEAN_EXPERTS launches it
inline void experts(const MxExperts& gu, const MxExperts& dn, int ffs, const Job* jobs, const int* njobs, int njobs_cap, int picks, const int8_t* xq, const float* xd, const float* topw,
                    float lim, float* gu_f32, void* hq, float* part, int ps, int T, cudaStream_t st, bool once = false) {
    const int nb = ffs / 32, cap = mxs_cap(T);
    int8_t* h = static_cast<int8_t*>(hq);
    MxsArgs g{(const uint8_t*) gu.p, gu.stride, gu.ep, ffs, jobs, njobs, xq, xd, gu_f32, topw, lim, h, reinterpret_cast<float*>(h + (size_t) picks * ffs), part, ps};
    g.once = once;
    MxsArgs d = g;
    d.p = (const uint8_t*) dn.p, d.stride = dn.stride, d.ep = dn.ep;
    const dim3 gu_grid(2 * ffs / GU_ROWS, njobs_cap);
    const int gs = nb <= 8 ? 8 : nb <= 16 ? 16 : 32, rpb = njobs_cap >= 8 ? 128 : 64;   // (the lean branch of experts_split's rule there)
    const dim3 dn_grid(N / rpb, njobs_cap);
    const size_t smem = mxs_down_smem(std::min(T, JOB_ROWS), nb);
    mxs_launch_lean(g, d, gu_grid, dn_grid, njobs_cap, cap, gs, rpb, smem, st);
}
}  // namespace fnx::ds41::lean
