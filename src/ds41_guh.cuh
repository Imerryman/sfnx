// Gate, up and h of the routed experts over two planes in one launch (FNX_DS41_H_INSIDE; included by ds41_kernels.cu behind ds41_mxs.cuh, inside its anonymous namespace). k_mxs_gu's sums
// and k_mxs_h's h, bit for bit. A block takes an FF block of a job: 32 rows of gate and the 32 of up that go with them. It keeps their sums in shared memory and makes h's 32 values of them.
// So h needs no launch of its own, and g and u go neither to the card's memory nor back. The idea is Astra's (A21, 2026-12-24)

// h of the block's FF block for a pass's rows, a warp a row. gu: [the block's row, 32 of gate and then 32 of up][pitch: the pass's rows, and what it leaves empty]
__device__ __forceinline__ void guh_h(const MxsArgs& a, const Job& jb, int first, int n, const float* gu, int pitch) {
    const int lane = threadIdx.x & 31, j = threadIdx.x >> 5;
    if (j >= n) return;
    const size_t p = jb.out[first + j];
    const float gv = fminf(gu[lane * pitch + j], a.lim), uv = fminf(fmaxf(gu[(32 + lane) * pitch + j], -a.lim), a.lim);
    const float v = gv * sigm(gv) * uv * a.pw[p];
    const float amax = wmax(fabsf(v)), d = amax / 127.0f;
    a.h[p * a.ffs + 32 * blockIdx.x + lane] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    if (lane == 0) a.hd[p * (a.ffs / 32) + blockIdx.x] = __half2float(__float2half(d));
}
// rows first .. first + CAP of the job. A step's weights are on their way while the step before is summed. kb is GU_KB, but the compiler must not know: where it can count the steps of both
// loops, it writes them all out, up to five times the code.
// LIVE (FNX_DS41_LIVE_SUMS): most jobs have one row or two, and a warp then adds up only those rows' sums, not all CAP of them, which others have no use for (two rows of weights by eight: 16 exchanges
// between the lanes; by one 5, by two 6). Each sum is made by the same tree. And h's lanes read an odd number of floats apart, or next to each other: from every bank, where eight apart they read from four
template <int CAP, bool LIVE>
__device__ __forceinline__ void guh_rows(const MxsArgs& a, int kb, const Job& jb, const uint8_t* m, int first, float* gu) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n = min(CAP, jb.n - first), pitch = !LIVE ? CAP : n == 1 ? 1 : CAP + 1;
    const uint8_t* scale = m + (size_t) 2 * a.ffs * GU_KB * 16;
    struct Raw { uint4 c[GU_RPW]; unsigned e[GU_RPW]; };
    const auto ask = [&](int at, int b) {   // at: a row of the block, 32 of gate and then 32 of up; b: a unit of it
        const int row = blockIdx.x * 32 + (at & 31) + (at >= 32 ? a.ffs : 0);
        Raw s;
#pragma unroll
        for (int r = 0; r < GU_RPW; ++r) {
            const size_t i = (size_t) (row + r) * GU_KB + b;
            s.c[r] = weight16<uint4>(m + i * 16, a.once), s.e[r] = scale8(scale + i, a.once);
        }
        return s;
    };
    if (first) __syncthreads();   // (the pass before has read what its h is made of)
    Raw next = ask(warp * GU_RPW, lane);
#pragma unroll 1
    for (int turn = 0; turn < 64; turn += GU_ROWS) {
        const int at = turn + warp * GU_RPW;
        float acc[GU_RPW][CAP];
#pragma unroll
        for (int r = 0; r < GU_RPW; ++r)
#pragma unroll
            for (int j = 0; j < CAP; ++j) acc[r][j] = 0.0f;
#pragma unroll 1
        for (int b = lane; b < kb; b += 32) {
            const Raw s = next;
            const bool same = b + 32 < kb;
            if (same || turn + GU_ROWS < 64) next = ask(same ? at : at + GU_ROWS, same ? b + 32 : lane);
            __syncwarp();   // the loads before the sums
            MxsW<true> w[GU_RPW];
#pragma unroll
            for (int r = 0; r < GU_RPW; ++r) w[r] = mxs_w<true>(s.c[r], s.e[r]);
#pragma unroll
            for (int j = 0; j < CAP; ++j) {
                if (j && j >= n) break;
                const size_t i = (size_t) jb.y[first + j] * GU_KB + b;
                const int4* q = reinterpret_cast<const int4*>(a.x) + 2 * i;
                MxsY y{q[0], q[1], a.xd[i], 0};
                y.c = mxs_bias(y.a, y.b);
#pragma unroll
                for (int r = 0; r < GU_RPW; ++r) acc[r][j] += mxs_dot<true>(w[r], y);
            }
        }
        const auto keep = [&](int r, int j, float v) { gu[(at + r) * pitch + j] = v; };   // (a row that the pass has not: nobody reads it)
        if (LIVE && n <= 2) {
            float few[GU_RPW][2];
#pragma unroll
            for (int r = 0; r < GU_RPW; ++r) few[r][0] = acc[r][0], few[r][1] = acc[r][1];
            if (n == 2) each_sum(few, lane, keep);
            else {
                float one[GU_RPW][1];
#pragma unroll
                for (int r = 0; r < GU_RPW; ++r) one[r][0] = few[r][0];
                each_sum(one, lane, keep);
            }
        } else each_sum(acc, lane, keep);
    }
    __syncthreads();
    guh_h(a, jb, first, n, gu, pitch);
}
// B blocks an SM: 26 a job on the widest slice, 10 jobs in a window of two rows. Three an SM have room for 240 of them, and the last 20 would make a second round
constexpr int guh_blocks(int cap) { return cap == 2 ? 4 : 3; }
template <int CAP, bool LIVE = false, int B = guh_blocks(CAP)>
__global__ void __launch_bounds__(GU_THREADS, B) k_mxs_guh(MxsArgs a, int kb) {
    __shared__ Job jb;
    extern __shared__ float guh_sm[];
    const uint8_t* m = mxs_job(a, jb);
    if (!m) return;
#pragma unroll 1
    for (int first = 0; first < jb.n; first += CAP) guh_rows<CAP, LIVE>(a, kb, jb, m, first, guh_sm);
}
constexpr size_t guh_smem(int cap, bool live = false) { return (size_t) 64 * (cap + live) * sizeof(float); }
