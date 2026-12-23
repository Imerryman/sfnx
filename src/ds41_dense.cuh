// Several Q8_0 matrices in one launch (FNX_DS41_DENSE_FAST=1; included by ds41_kernels.cu, inside its anonymous
// namespace). The arithmetic is q8s_block's (dense.cuh) over split rows, sum for sum: the same bits.
//
// A layer's projections are small: alone, one of 1,024 rows fills 1.6 blocks an SM, and the launch waits for memory
// instead of streaming it. The seven or eight of a layer read 38 MB in 167 us, a quarter of the card's bandwidth. The
// ones whose inputs are ready together run as one grid here.

constexpr int DR_THREADS = 256, DR_CHUNK = 4;   // activation rows held at a time
constexpr int DR_ROWS = 16;                     // rows a launch: more are taken in several
static_assert(DR_THREADS == SH_THREADS, "its spare blocks make mixing numbers");
struct DenseArgs {
    DenseSeg s[DENSE_SEGS];
    int end[DENSE_SEGS];   // each segment's blocks end here
    int T;
    ShareMix mix;          // MIX: the blocks from there on, one a row, make a boundary's mixing numbers (ds41_share.cuh)
};
template <int TM, int R, bool MIX = false, bool HALVES = false>
__global__ void __launch_bounds__(DR_THREADS) k_dense_rows(DenseArgs a) {
    const int bx = blockIdx.x;
    if constexpr (MIX)
        if (bx >= a.end[DENSE_SEGS - 1]) return share_mix(a.mix, bx - a.end[DENSE_SEGS - 1]);
    // by constant indices: a run-time one would put the arguments in local memory
    DenseSeg s = a.s[0];
    int first = 0;
#pragma unroll
    for (int i = 1; i < DENSE_SEGS; ++i)
        if (bx >= a.end[i - 1]) s = a.s[i], first = a.end[i - 1];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, T = a.T, nb = s.cols / 32;
    const int row0 = ((bx - first) * (DR_THREADS / 32) + warp) * R, live = min(R, s.rows - row0);
    if (live <= 0) return;
    const int8_t* wq = s.w.q + (size_t) row0 * s.cols;
    const uint16_t* wd = s.w.d + (size_t) row0 * nb;
    float acc[R][TM];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TM; ++t) acc[r][t] = 0.f;
#pragma unroll 1
    for (int c = lane * 16; c < s.cols; c += 512) {
        const int b = c >> 5;
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = min(r, live - 1);
            w[r] = __ldg(reinterpret_cast<const int4*>(wq + (size_t) rr * s.cols + c));
            dw[r] = __half2float(__ushort_as_half(__ldg(wd + (size_t) rr * nb + b)));
        }
#pragma unroll
        for (int t0 = 0; t0 < TM; t0 += DR_CHUNK) {
            constexpr int TC = TM < DR_CHUNK ? TM : DR_CHUNK;
            int4 v[TC];
            float d[TC];
#pragma unroll
            for (int k = 0; k < TC; ++k) {
                const int t = min(t0 + k, T - 1);
                v[k] = *reinterpret_cast<const int4*>(s.xq + (size_t) t * s.xs + c);
                d[k] = s.xd[(size_t) t * (s.xs / 32) + b];
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int k = 0; k < TC; ++k) {
                    if (t0 + k >= TM) break;
                    int p = __dp4a(w[r].x, v[k].x, 0);
                    p = __dp4a(w[r].y, v[k].y, p);
                    p = __dp4a(w[r].z, v[k].z, p);
                    p = __dp4a(w[r].w, v[k].w, p);
                    acc[r][t0 + k] = fmaf(dw[r] * d[k], (float) p, acc[r][t0 + k]);
                }
        }
    }
    if constexpr (HALVES && R * TM > 1)
        return each_sum(acc, lane, [&](int r, int t, float x) { if (r < live && t < T) s.y[(size_t) t * s.ys + row0 + r] = x; });
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            float x = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
            if (lane == 0 && r < live && t < T) s.y[(size_t) t * s.ys + row0 + r] = x;
        }
}
template <int R, bool MIX, bool HALVES>
void dense_launch_as(const DenseArgs& a, int blocks, cudaStream_t st) {
    switch (a.T) {
        case 1: k_dense_rows<1, R, MIX, HALVES><<<blocks, DR_THREADS, 0, st>>>(a); break;
        case 2: k_dense_rows<2, R, MIX, HALVES><<<blocks, DR_THREADS, 0, st>>>(a); break;
        case 3: k_dense_rows<3, R, MIX, HALVES><<<blocks, DR_THREADS, 0, st>>>(a); break;
        case 4: k_dense_rows<4, R, MIX, HALVES><<<blocks, DR_THREADS, 0, st>>>(a); break;
        case 5: k_dense_rows<5, R, MIX, HALVES><<<blocks, DR_THREADS, 0, st>>>(a); break;
        case 6: k_dense_rows<6, R, MIX, HALVES><<<blocks, DR_THREADS, 0, st>>>(a); break;
        case 7: case 8: k_dense_rows<8, R, MIX, HALVES><<<blocks, DR_THREADS, 0, st>>>(a); break;
        default:
            if (a.T <= 12) k_dense_rows<12, R, MIX, HALVES><<<blocks, DR_THREADS, 0, st>>>(a);
            else k_dense_rows<DR_ROWS, R, MIX, HALVES><<<blocks, DR_THREADS, 0, st>>>(a);
    }
}
template <int R, bool MIX = false>
void dense_launch(const DenseArgs& a, int blocks, cudaStream_t st) {
    if (sum_halves_.load(std::memory_order_acquire)) dense_launch_as<R, MIX, true>(a, blocks, st);
    else dense_launch_as<R, MIX, false>(a, blocks, st);
}
