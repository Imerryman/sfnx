// The routed experts' kernels over MXFP4 in two planes (FNX_DS41_MX_SPLIT=1; included by ds41_kernels.cu, inside its
// anonymous namespace). The arithmetic is k_ffn_gu / k_ffn_h / k_ffn_down's, sum for sum: the same bits.
//
// The GGUF's 17-byte blocks leave every block's codes at an odd address: a block-row costs 17 byte loads and a table
// lookup a value (130 instructions at one row an expert in sm_70's code), and the experts read 350-475 GB/s of a card
// that has 900. In two planes, the codes [rows][blocks][16 bytes] and then the E8M0 scales [rows][blocks], a block's
// codes are one 16-byte load; with value i of a block in nibble i, four values are one byte-permute whose selector is
// the packed codes themselves. The same 17 bytes a block, so an expert keeps its slot.

// prmt.b32: each nibble of sel's low half picks a byte of hi:lo by its low three bits; a set top bit gives that byte's
// sign over the whole byte instead: 0 for every table here (their bytes are below 128)
__device__ __forceinline__ int mxs_pick(unsigned lo, unsigned hi, unsigned sel) {
    int r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(sel));
    return r;
}
// ggml's MXFP4 table (E2M1 x 2) by a code's low three bits, and 12 +- it
// (Project Maya's MXFP4 kernels, https://github.com/mw00/project-maya, shift their table the same way. The idea is shared, no code is.)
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
    bool once = false;       // weights as weight16 has them
};
__device__ __forceinline__ const uint8_t* mxs_job(const MxsArgs& a, Job& jb) {
    if (blockIdx.y >= *a.njobs) return nullptr;
    if (threadIdx.x == 0) jb = a.jobs[blockIdx.y];
    __syncthreads();
    return a.ep ? reinterpret_cast<const uint8_t*>(a.ep[jb.w]) : a.p + (size_t) jb.w * a.stride;   // null: a cold expert's, no work here
}

// rows first .. first + TT of the job through a warp's two weight rows
template <int TT, bool HALVES>
__device__ __forceinline__ void mxs_gu_rows(const MxsArgs& a, const Job& jb, const uint8_t* m, int r0, int lane, int first) {
    constexpr bool BIAS = TT > 2;
    const int n = jb.n;
    const uint8_t* scale = m + (size_t) 2 * a.ffs * GU_KB * 16;
    float acc[GU_RPW][TT];
#pragma unroll
    for (int r = 0; r < GU_RPW; ++r)
#pragma unroll
        for (int j = 0; j < TT; ++j) acc[r][j] = 0.0f;
#pragma unroll 1
    for (int b = lane; b < GU_KB; b += 32) {
        MxsW<BIAS> w[GU_RPW];
#pragma unroll
        for (int r = 0; r < GU_RPW; ++r) {
            const size_t at = (size_t) (r0 + r) * GU_KB + b;
            w[r] = mxs_w<BIAS>(weight16<uint4>(m + at * 16, a.once), scale8(scale + at, a.once));
        }
#pragma unroll
        for (int j = 0; j < TT; ++j)
            if (first + j < n) {
                const size_t at = (size_t) jb.y[first + j] * GU_KB + b;
                const int4* q = reinterpret_cast<const int4*>(a.x) + 2 * at;
                MxsY y{q[0], q[1], a.xd[at], 0};
                if constexpr (BIAS) y.c = mxs_bias(y.a, y.b);
#pragma unroll
                for (int r = 0; r < GU_RPW; ++r) acc[r][j] += mxs_dot<BIAS>(w[r], y);
            }
    }
    if constexpr (HALVES)
        return each_sum(acc, lane, [&](int r, int j, float v) { if (first + j < n) a.gu[(size_t) jb.out[first + j] * 2 * a.ffs + r0 + r] = v; });
#pragma unroll
    for (int r = 0; r < GU_RPW; ++r)
#pragma unroll
        for (int j = 0; j < TT; ++j)
            if (first + j < n) {
                const float v = wsum(acc[r][j]);
                if (lane == 0) a.gu[(size_t) jb.out[first + j] * 2 * a.ffs + r0 + r] = v;
            }
}
// CAP: the most rows a job of this launch can have. Most jobs of a decode window have one or two: each takes the code
// of its own count, not the launch's
template <int CAP, bool HALVES>
__global__ void __launch_bounds__(GU_THREADS) k_mxs_gu(MxsArgs a) {
    __shared__ Job jb;
    const uint8_t* m = mxs_job(a, jb);
    if (!m) return;
    const int lane = threadIdx.x & 31, r0 = blockIdx.x * GU_ROWS + (threadIdx.x >> 5) * GU_RPW, n = jb.n;
    if (n == 1) mxs_gu_rows<1, HALVES>(a, jb, m, r0, lane, 0);
    else if constexpr (CAP > 1) {
        if (n == 2) mxs_gu_rows<2, HALVES>(a, jb, m, r0, lane, 0);
        else if constexpr (CAP > 2) {
            if (n <= 4) mxs_gu_rows<4, HALVES>(a, jb, m, r0, lane, 0);
            else if constexpr (CAP > 4)
                for (int first = 0; first < n; first += 8) mxs_gu_rows<8, HALVES>(a, jb, m, r0, lane, first);
        }
    }
}

// The shared expert's gate and up over x's split rows (FNX_DS41_SHARED_PLANES): k_ffn_gu's sums, lane for lane, the same bits. There an activation block comes in nine loads of four
// bytes, each row's by turns with its sums: 24 round trips one after another a step at eight rows. Here in three, and all of a step's loads before its sums
template <int TT>
__global__ void __launch_bounds__(GU_THREADS) k_shared_gu(const int8_t* wq, const uint16_t* wd, int ffs, const int8_t* xq, const float* xd, float* gu, int T, bool once) {
    const int lane = threadIdx.x & 31, r0 = blockIdx.x * GU_ROWS + (threadIdx.x >> 5) * GU_RPW;
#pragma unroll 1
    for (int first = 0; first < T; first += TT) {
        float acc[GU_RPW][TT];
#pragma unroll
        for (int r = 0; r < GU_RPW; ++r)
#pragma unroll
            for (int j = 0; j < TT; ++j) acc[r][j] = 0.0f;
#pragma unroll 1
        for (int b = lane; b < GU_KB; b += 32) {
            WBlk w[GU_RPW];
            YBlk y[TT];
#pragma unroll
            for (int r = 0; r < GU_RPW; ++r) w[r] = q8_blk(wq + (size_t) (r0 + r) * N + b * 32, wd + (size_t) (r0 + r) * GU_KB + b, once);
#pragma unroll
            for (int j = 0; j < TT; ++j) {
                const size_t at = (size_t) min(first + j, T - 1) * GU_KB + b;
                const int4 lo = reinterpret_cast<const int4*>(xq)[2 * at], hi = reinterpret_cast<const int4*>(xq)[2 * at + 1];
                y[j].v[0] = lo.x, y[j].v[1] = lo.y, y[j].v[2] = lo.z, y[j].v[3] = lo.w;
                y[j].v[4] = hi.x, y[j].v[5] = hi.y, y[j].v[6] = hi.z, y[j].v[7] = hi.w;
                y[j].d = xd[at];
            }
            __syncwarp();
#pragma unroll
            for (int j = 0; j < TT; ++j)
#pragma unroll
                for (int r = 0; r < GU_RPW; ++r) acc[r][j] += blk_dot(w[r], y[j]);
        }
        each_sum(acc, lane, [&](int r, int j, float v) { if (first + j < T) gu[(size_t) (first + j) * 2 * ffs + r0 + r] = v; });
    }
}

// h as k_ffn_h's, a warp a (row, FF block) of the job in turn, into the two planes the down products read
constexpr int MXS_H_BLOCKS = 4;
__global__ void __launch_bounds__(256) k_mxs_h(MxsArgs a) {
    __shared__ Job jb;
    if (!mxs_job(a, jb)) return;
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
template <int TT, bool HALVES>
__device__ __forceinline__ void mxs_down_rows(const MxsArgs& a, const Job& jb, const uint8_t* m, const MxsH& h, int row, int gl, int gs, int first) {
    constexpr bool BIAS = TT > 2;
    const int nb = a.ffs / 32, n = jb.n;
    const uint8_t* scale = m + (size_t) N * nb * 16;
    float acc[DN_RPG][TT];
#pragma unroll
    for (int r = 0; r < DN_RPG; ++r)
#pragma unroll
        for (int j = 0; j < TT; ++j) acc[r][j] = 0.0f;
    for (int u = gl; u < nb; u += gs) {
        MxsW<BIAS> w[DN_RPG];
#pragma unroll
        for (int r = 0; r < DN_RPG; ++r) {
            const size_t at = (size_t) (row + r) * nb + u;
            w[r] = mxs_w<BIAS>(weight16<uint4>(m + at * 16, a.once), scale8(scale + at, a.once));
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
template <int CAP, bool HALVES>
__global__ void __launch_bounds__(DN_THREADS) k_mxs_down(MxsArgs a, int gs, int rpb) {
    __shared__ Job jb;
    extern __shared__ int4 mxs_hs[];
    const uint8_t* m = mxs_job(a, jb);
    if (!m) return;
    const int tid = threadIdx.x, nb = a.ffs / 32, n = jb.n;
    float* hd = reinterpret_cast<float*>(mxs_hs + 2 * n * nb);
    int* hc = reinterpret_cast<int*>(hd + n * nb);
    for (int i = tid; i < 2 * n * nb; i += DN_THREADS) mxs_hs[i] = reinterpret_cast<const int4*>(a.h + (size_t) jb.out[i / (2 * nb)] * a.ffs)[i % (2 * nb)];
    for (int i = tid; i < n * nb; i += DN_THREADS) hd[i] = a.hd[(size_t) jb.out[i / nb] * nb + i % nb];
    __syncthreads();
    if (n > 2) {
        for (int i = tid; i < n * nb; i += DN_THREADS) hc[i] = mxs_bias(mxs_hs[2 * i], mxs_hs[2 * i + 1]);
        __syncthreads();
    }
    const MxsH h{mxs_hs, hd, hc};
    const int lane = tid & 31, gpw = 32 / gs, gl = lane % gs;
    for (int rr = ((tid >> 5) * gpw + lane / gs) * DN_RPG; rr < rpb; rr += DN_WARPS * gpw * DN_RPG) {
        const int row = blockIdx.x * rpb + rr;
        if (n == 1) mxs_down_rows<1, HALVES>(a, jb, m, h, row, gl, gs, 0);
        else if constexpr (CAP > 1) {
            if (n == 2) mxs_down_rows<2, HALVES>(a, jb, m, h, row, gl, gs, 0);
            else if constexpr (CAP > 2) {
                if (n <= 4) mxs_down_rows<4, HALVES>(a, jb, m, h, row, gl, gs, 0);
                else if constexpr (CAP > 4)
                    for (int first = 0; first < n; first += 8) mxs_down_rows<8, HALVES>(a, jb, m, h, row, gl, gs, first);
            }
        }
    }
}
inline size_t mxs_down_smem(int rows, int nb) { return (size_t) rows * nb * (2 * sizeof(int4) + sizeof(float) + sizeof(int)); }

// k_mxs_down<CAP, true> where a lane has one FF block at most (17 to 32 of them, a group is a warp) and a block DN_WIDE output rows, so windows of four rows and more (FNX_DS41_DOWN_REGS): the same
// owners, products and trees. Most jobs have one row. Its h comes straight to the lanes that need it, a block of it each, and stays in their registers for all four turns: nothing goes by shared
// memory, no index is divided, and no barrier is waited for
constexpr int DN_WIDE = 128;
constexpr bool down_wide(int nb, int rpb, int cap) { return nb > 16 && nb <= 32 && rpb == DN_WIDE && cap > 2; }
__device__ __forceinline__ void mxs_down_one(const MxsArgs& a, const Job& jb, const uint8_t* m, const uint8_t* scale, int nb, int lane, int row0) {
    const bool mine = lane < nb;
    const size_t p = jb.out[0];
    MxsY y{};
    if (mine) {
        const int4* q = reinterpret_cast<const int4*>(a.h + p * a.ffs) + 2 * lane;
        y.a = q[0], y.b = q[1], y.d = a.hd[p * nb + lane];
    }
#pragma unroll 1
    for (int row = row0; row < row0 + DN_WIDE; row += DN_WARPS * DN_RPG) {
        float acc[DN_RPG][1];
#pragma unroll
        for (int r = 0; r < DN_RPG; ++r) acc[r][0] = 0.0f;
        if (mine) {
            uint4 c[DN_RPG];
            unsigned e[DN_RPG];
#pragma unroll
            for (int r = 0; r < DN_RPG; ++r) {
                const size_t at = (size_t) (row + r) * nb + lane;
                c[r] = weight16<uint4>(m + at * 16, a.once), e[r] = scale8(scale + at, a.once);
            }
#pragma unroll
            for (int r = 0; r < DN_RPG; ++r) acc[r][0] += mxs_dot<false>(mxs_w<false>(c[r], e[r]), y);
        }
        each_sum(acc, lane, [&](int r, int, float v) { a.out[p * a.os + row + r] = v; });
    }
}
template <int TT>
__device__ __forceinline__ void mxs_down_lane(const MxsArgs& a, const Job& jb, const uint8_t* m, const uint8_t* scale, const MxsH& h, int nb, int lane, int row, int first) {
    constexpr bool BIAS = TT > 2;
    const int n = jb.n;
    float acc[DN_RPG][TT];
#pragma unroll
    for (int r = 0; r < DN_RPG; ++r)
#pragma unroll
        for (int j = 0; j < TT; ++j) acc[r][j] = 0.0f;
    if (lane < nb) {
        MxsW<BIAS> w[DN_RPG];
#pragma unroll
        for (int r = 0; r < DN_RPG; ++r) {
            const size_t at = (size_t) (row + r) * nb + lane;
            w[r] = mxs_w<BIAS>(weight16<uint4>(m + at * 16, a.once), scale8(scale + at, a.once));
        }
#pragma unroll
        for (int j = 0; j < TT; ++j)
            if (first + j < n) {
                const int at = (first + j) * nb + lane;
                const MxsY y{h.q[2 * at], h.q[2 * at + 1], h.d[at], BIAS ? h.c[at] : 0};
#pragma unroll
                for (int r = 0; r < DN_RPG; ++r) acc[r][j] += mxs_dot<BIAS>(w[r], y);
            }
    }
    each_sum(acc, lane, [&](int r, int j, float v) { if (first + j < n) a.out[(size_t) jb.out[first + j] * a.os + row + r] = v; });
}
template <int CAP>
__global__ void __launch_bounds__(DN_THREADS) k_mxs_down_wide(MxsArgs a) {
    __shared__ Job jb;
    extern __shared__ int4 mxs_wide_hs[];
    const uint8_t* m = mxs_job(a, jb);
    if (!m) return;
    const int tid = threadIdx.x, lane = tid & 31, nb = a.ffs / 32, n = jb.n, row0 = blockIdx.x * DN_WIDE + (tid >> 5) * DN_RPG;
    const uint8_t* scale = m + (size_t) N * nb * 16;
    if (n == 1) return mxs_down_one(a, jb, m, scale, nb, lane, row0);
    float* hd = reinterpret_cast<float*>(mxs_wide_hs + 2 * n * nb);
    int* hc = reinterpret_cast<int*>(hd + n * nb);
    for (int i = tid; i < 2 * n * nb; i += DN_THREADS) mxs_wide_hs[i] = reinterpret_cast<const int4*>(a.h + (size_t) jb.out[i / (2 * nb)] * a.ffs)[i % (2 * nb)];
    for (int i = tid; i < n * nb; i += DN_THREADS) hd[i] = a.hd[(size_t) jb.out[i / nb] * nb + i % nb];
    __syncthreads();
    if (n > 2) {
        for (int i = tid; i < n * nb; i += DN_THREADS) hc[i] = mxs_bias(mxs_wide_hs[2 * i], mxs_wide_hs[2 * i + 1]);
        __syncthreads();
    }
    const MxsH h{mxs_wide_hs, hd, hc};
#pragma unroll 1
    for (int row = row0; row < row0 + DN_WIDE; row += DN_WARPS * DN_RPG) {
        if (n == 2) mxs_down_lane<2>(a, jb, m, scale, h, nb, lane, row, 0);
        else if (n <= 4) mxs_down_lane<4>(a, jb, m, scale, h, nb, lane, row, 0);
        else if constexpr (CAP > 4)
            for (int first = 0; first < n; first += 8) mxs_down_lane<8>(a, jb, m, scale, h, nb, lane, row, first);
    }
}

// The shared expert behind k_shared_gu: its h into two planes like the routed experts' ([T][ffs] int8, [T][ffs / 32] scales) and its down product over them, k_ffn_h's and k_ffn_down's sums.
// There a block copies its rows in words of four bytes, one round trip for each 256 of them, and then takes four a step at one row
__global__ void __launch_bounds__(256) k_shared_h(const float* gu, int ffs, float lim, int8_t* h, float* hd, int T) {
    const int nb = ffs / 32, lane = threadIdx.x & 31, i = blockIdx.x * 8 + (threadIdx.x >> 5);   // a warp a (row, FF block)
    if (i >= T * nb) return;
    const float* g = gu + (size_t) (i / nb) * 2 * ffs + 32 * (i % nb) + lane;
    const float gv = fminf(g[0], lim), uv = fminf(fmaxf(g[ffs], -lim), lim);
    q8_put(gv * sigm(gv) * uv * 1.0f, nullptr, h + (size_t) i * 32, hd + i);
}
template <int TT>
__global__ void __launch_bounds__(DN_THREADS) k_shared_down(const int8_t* wq, const uint16_t* wd, int ffs, const int8_t* h, const float* hd, float* out, int os, int T, int gs, int rpb, bool once) {
    extern __shared__ int4 shared_hs[];   // this block's rows (JOB_ROWS of the T at most): [n][nb][2], then their scales
    const int tid = threadIdx.x, nb = ffs / 32, t0 = blockIdx.y * JOB_ROWS, n = min(JOB_ROWS, T - t0);
    float* sd = reinterpret_cast<float*>(shared_hs + 2 * n * nb);
#pragma unroll 1
    for (int i = tid; i < 2 * n * nb; i += DN_THREADS) {
        const bool scale = i < n * nb;
        const int4 q = reinterpret_cast<const int4*>(h + (size_t) t0 * ffs)[i];
        const float d = hd[(size_t) t0 * nb + (scale ? i : 0)];
        shared_hs[i] = q;   // (no barrier of the warp: its lanes have not all a piece)
        if (scale) sd[i] = d;
    }
    __syncthreads();
    const int lane = tid & 31, gpw = 32 / gs, gl = lane % gs;
#pragma unroll 1
    for (int rr = ((tid >> 5) * gpw + lane / gs) * DN_RPG; rr < rpb; rr += DN_WARPS * gpw * DN_RPG) {
        const int row = blockIdx.x * rpb + rr;
#pragma unroll 1
        for (int first = 0; first < n; first += TT) {
            float acc[DN_RPG][TT];
#pragma unroll
            for (int r = 0; r < DN_RPG; ++r)
#pragma unroll
                for (int j = 0; j < TT; ++j) acc[r][j] = 0.0f;
#pragma unroll 1
            for (int first_u = 0; first_u < nb; first_u += gs) {   // as many steps for every lane
                const int u = first_u + gl, at = min(u, nb - 1);
                int4 lo[DN_RPG], hi[DN_RPG];
                unsigned short e[DN_RPG];
#pragma unroll
                for (int r = 0; r < DN_RPG; ++r) {
                    const int8_t* p = wq + (size_t) (row + r) * ffs + at * 32;
                    lo[r] = weight16<int4>(p, once), hi[r] = weight16<int4>(p + 16, once), e[r] = scale16(wd + (size_t) (row + r) * nb + at, once);
                }
                __syncwarp();
                if (u >= nb) continue;
#pragma unroll
                for (int r = 0; r < DN_RPG; ++r) {
                    const WBlk w{{lo[r].x, lo[r].y, lo[r].z, lo[r].w, hi[r].x, hi[r].y, hi[r].z, hi[r].w}, __half2float(__ushort_as_half(e[r]))};
#pragma unroll
                    for (int j = 0; j < TT; ++j)
                        if (first + j < n) {
                            const int4 a = shared_hs[2 * ((first + j) * nb + u)], b = shared_hs[2 * ((first + j) * nb + u) + 1];
                            acc[r][j] += blk_dot(w, YBlk{{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}, sd[(first + j) * nb + u]});
                        }
                }
            }
            const auto put = [&](int r, int j, float v) { if (first + j < n) out[(size_t) (t0 + first + j) * os + row + r] = v; };
            if (gs == 32) each_sum(acc, gl, put);
            else if (gs == 16) each_sum<16>(acc, gl, put);
            else each_sum<8>(acc, gl, put);
        }
    }
}

// the GGUF's 17-byte blocks (the scale, then value j and j + 16 in byte j's nibbles) to the two planes, and back
__global__ void k_mxs_split(const uint8_t* src, uint8_t* dst, size_t blocks) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < blocks; i += (size_t) gridDim.x * blockDim.x) {
        const uint8_t* b = src + i * 17;
        unsigned o[4] = {0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const unsigned v = b[1 + j];
            o[j >> 3] |= (v & 15u) << (4 * (j & 7));
            o[2 + (j >> 3)] |= (v >> 4) << (4 * (j & 7));
        }
        reinterpret_cast<uint4*>(dst)[i] = make_uint4(o[0], o[1], o[2], o[3]);
        dst[blocks * 16 + i] = b[0];
    }
}
// A slice as the CPU pool's arena packs it (NumaArena's pack_mx8), units of 32 rows (gate, up) or of 32 columns (down) one after another,
// to the two planes: a group holds eight rows' blocks of the same 32 columns, their scales and then their codes, rows r and r + 4 in the
// halves of 32 bytes.
__device__ __forceinline__ unsigned mxs_nibbles(unsigned x) {   // the low half of each byte, side by side
    x &= 0x0f0f0f0fu;
    x = (x | x >> 4) & 0x00ff00ffu;
    return (x | x >> 8) & 0xffffu;
}
__global__ void k_mxs_unpack(const uint8_t* src, uint8_t* dst, int rows, int cols, bool columns) {
    const size_t all = (size_t) rows * cols;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < all; i += (size_t) gridDim.x * blockDim.x) {
        const int r = (int) (i / cols), k = (int) (i % cols);
        const uint8_t* g = src + (columns ? (size_t) k * (rows / 8) + r / 8 : (size_t) (r / 8) * cols + k) * 136;
        const uint2* p = reinterpret_cast<const uint2*>(g + 8 + (r & 3) * 32 + (r >> 2 & 1) * 16);
        const unsigned x[4] = {p[0].x, p[0].y, p[1].x, p[1].y};
        reinterpret_cast<uint4*>(dst)[i] = make_uint4(mxs_nibbles(x[0]) | mxs_nibbles(x[1]) << 16, mxs_nibbles(x[2]) | mxs_nibbles(x[3]) << 16,
                                                      mxs_nibbles(x[0] >> 4) | mxs_nibbles(x[1] >> 4) << 16, mxs_nibbles(x[2] >> 4) | mxs_nibbles(x[3] >> 4) << 16);
        dst[all * 16 + i] = g[r & 7];
    }
}
__global__ void k_mxs_join(const uint8_t* src, uint8_t* dst, size_t blocks) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < blocks; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 c = reinterpret_cast<const uint4*>(src)[i];
        const unsigned x[4] = {c.x, c.y, c.z, c.w};
        uint8_t* b = dst + i * 17;
        b[0] = src[blocks * 16 + i];
#pragma unroll
        for (int j = 0; j < 16; ++j) b[1 + j] = (uint8_t) ((x[j >> 3] >> (4 * (j & 7)) & 15u) | (x[2 + (j >> 3)] >> (4 * (j & 7)) & 15u) << 4);
    }
}
