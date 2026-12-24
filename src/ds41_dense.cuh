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
    bool once;             // the weights as weight16 has them (with AHEAD)
    SumSlots to;           // SEND
    ShareMix mix;          // MIX: the blocks from there on, one a row, make a boundary's mixing numbers (ds41_share.cuh)
};
// AHEAD (FNX_DS41_LOADS_FIRST): all of a step's loads before its sums, held there by a warp's barrier. Else as the compiler puts them, by turns with the sums that they are for: up to six
// round trips to the memory one after another for each 512 columns (4 x 4 rows; 5 x 4 have one). The same sums in the same order
// SEND (FNX_DS41_SEND_EARLY): attention's last projection. Two neighbouring rows are two columns of its output, a word of the sum between the four cards: the lanes that hold them put them together and
// write them where pairs would have put them in its first loop, from a row that it read again. The idea is Astra's (B9, 2026-12-24)
template <int TM, int R, bool MIX = false, bool HALVES = false, bool AHEAD = false, bool SEND = false>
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
    if constexpr (AHEAD) {
        constexpr int CH = TM <= 12 ? TM : 8;   // activation rows held at a time
        struct Step { int4 w[R]; unsigned short dw[R]; };   // (as they were loaded: to make a float of a scale here would be to wait for it)
        struct Rows { int4 v[CH]; float d[CH]; };
        const auto weights = [&](Step& o, int c) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = min(r, live - 1);
                o.w[r] = weight16<int4>(wq + (size_t) rr * s.cols + c, a.once);   // (no __ldg: the compiler has put those behind the barrier, to have the registers for less time)
                o.dw[r] = scale16(wd + (size_t) rr * nb + (c >> 5), a.once);
            }
        };
        const auto rows = [&](Rows& o, int t0, int c) {
#pragma unroll
            for (int k = 0; k < CH; ++k) {
                const int t = min(t0 + k, T - 1);
                o.v[k] = *reinterpret_cast<const int4*>(s.xq + (size_t) t * s.xs + c);
                o.d[k] = s.xd[(size_t) t * (s.xs / 32) + (c >> 5)];
            }
        };
        const auto add = [&](const Step& w, const Rows& x, int t0) {
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int k = 0; k < CH; ++k) {
                    if (t0 + k >= TM) break;
                    int p = __dp4a(w.w[r].x, x.v[k].x, 0);
                    p = __dp4a(w.w[r].y, x.v[k].y, p);
                    p = __dp4a(w.w[r].z, x.v[k].z, p);
                    p = __dp4a(w.w[r].w, x.v[k].w, p);
                    acc[r][t0 + k] = fmaf(__half2float(__ushort_as_half(w.dw[r])) * x.d[k], (float) p, acc[r][t0 + k]);
                }
        };
        // As many steps for every lane, where 1280 columns have two and a half: the barrier waits for all 32. A lane that is past the end loads its row's last columns and adds nothing
        const int last = s.cols - 16;
#pragma unroll 1
        for (int at = 0; at < s.cols; at += 512) {
            const int c = at + lane * 16;
            Step w;
            weights(w, min(c, last));
#pragma unroll
            for (int t0 = 0; t0 < TM; t0 += CH) {
                Rows x;
                rows(x, t0, min(c, last));
                __syncwarp();
                if (c <= last) add(w, x, t0);
            }
        }
    } else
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
    if constexpr (SEND) {
        static_assert(HALVES && AHEAD && R % 2 == 0, "whole pairs a warp");
        float by_row[TM][R];   // (a value and its neighbour's then lie side by side: their sums are made in the same tree wherever they lie)
#pragma unroll
        for (int t = 0; t < TM; ++t)
#pragma unroll
            for (int r = 0; r < R; ++r) by_row[t][r] = acc[r][t];
        return each_pair(by_row, lane, [&](int t, int r, float x, float y) {
            constexpr int LEN = N / 2 / 4;
            if (t >= T) return;
            const int w = (row0 + r) / 2, c = w / LEN, k = a.to.card + 3 - c & 3;
            if (c == a.to.card) *reinterpret_cast<float2*>(s.y + (size_t) t * s.ys + row0 + r) = make_float2(x, y);
            else put_pair(a.to.peer_in[c] + a.to.in0 + ((size_t) k * a.to.pitch + t) * LEN + w % LEN, x, y, a.to.err);
        });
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
template <int R, bool MIX, bool HALVES, bool AHEAD, bool SEND = false>
void dense_launch_as(const DenseArgs& a, int blocks, cudaStream_t st) {
#define ROWS(n) case n: k_dense_rows<n, R, MIX, HALVES, AHEAD, SEND><<<blocks, DR_THREADS, 0, st>>>(a); break;
    switch (a.T) {
        ROWS(1) ROWS(2) ROWS(3) ROWS(4) ROWS(5) ROWS(6)
#undef ROWS
        case 7: case 8: k_dense_rows<8, R, MIX, HALVES, AHEAD, SEND><<<blocks, DR_THREADS, 0, st>>>(a); break;
        default:
            if (a.T <= 12) k_dense_rows<12, R, MIX, HALVES, AHEAD, SEND><<<blocks, DR_THREADS, 0, st>>>(a);
            else k_dense_rows<DR_ROWS, R, MIX, HALVES, AHEAD, SEND><<<blocks, DR_THREADS, 0, st>>>(a);
    }
}
template <int R, bool MIX = false>
void dense_launch(const DenseArgs& a, int blocks, cudaStream_t st, bool halves, bool ahead) {
    if (ahead) dense_launch_as<R, MIX, true, true>(a, blocks, st);
    else if (halves) dense_launch_as<R, MIX, true, false>(a, blocks, st);
    else dense_launch_as<R, MIX, false, false>(a, blocks, st);
}
