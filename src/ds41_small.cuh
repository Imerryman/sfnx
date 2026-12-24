// What stands between a layer's projections, a few launches in place of fifteen to twenty (FNX_DS41_MERGE=1; included by ds41_attn.cu, inside
// its anonymous namespace). The arithmetic is that of the kernels each one stands for, sum for sum: the same bits.
//
// Most of these kernels take 2 to 6 us, whatever the window's rows: that is the launch and one trip to memory, and another 1 us passes between
// any two. In a window of one row they were 55 of a layer's 217 us before its attention's sum, more than the attention itself.

// quantize_rows is compiled with fast math (ds41_kernels.cu), this file is not: its division
__device__ __forceinline__ float div_fast(float a, float b) {
    float q;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(a), "f"(b));
    return q;
}
// a warp's 32 values as a block of quantize_rows' split rows
__device__ __forceinline__ void q8_lane(float v, int8_t* q, float* scale) {
    const float most = lanes_max<32>(fabsf(v)), d = div_fast(most, 127.f);
    *q = most == 0.f ? int8_t(0) : int8_t(roundf(div_fast(v, d)));
    if (!(threadIdx.x & 31)) *scale = __half2float(__float2half(d));
}
// sum() for a block's WARPS warps, in its order (the upper half on the lower, over and over), with one barrier; every thread gets it
template <int WARPS>
__device__ __forceinline__ float block_sum(float v) {
    static_assert(WARPS == 4 || WARPS == 8);
    __shared__ float part[WARPS][32];
    const int lane = threadIdx.x & 31;
    part[threadIdx.x >> 5][lane] = v;
    __syncthreads();
    if constexpr (WARPS == 8)
        v = ((part[0][lane] + part[4][lane]) + (part[2][lane] + part[6][lane])) + ((part[1][lane] + part[5][lane]) + (part[3][lane] + part[7][lane]));
    else v = (part[0][lane] + part[2][lane]) + (part[1][lane] + part[3][lane]);
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return __shfl_sync(0xffffffffu, v, 0);
}

// ---- after the first projections, a block a row of each kind (blockIdx.y):
//   0  the queries' low-rank row: k_rms, then its split q8 row
//   1  K = V: k_rms and k_window_fast. Nobody reads the row outside the ring, and it is left as it was
//   2  a source layer's compressor: k_raw, k_compress, k_cstore_fast, then the latent's split q8 row
constexpr int QUERY_RANK = 1280;
struct NormArgs {
    Norms n;
    int slots;
    bool yarn;
    float eps;
};
template <bool CARRY>
__device__ __forceinline__ void norms_block(const NormArgs& a) {
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5;
    const Norms& n = a.n;
    if (blockIdx.y == 0) {
        constexpr int K = QUERY_RANK / 256;
        static_assert(QUERY_RANK % 256 == 0);
        const float* x = n.qr + size_t(t) * QUERY_RANK + tid;
        float v[K], ss = 0.f;
#pragma unroll
        for (int k = 0; k < K; ++k) v[k] = x[256 * k], ss += v[k] * v[k];
        const float r = rsqrtf(block_sum<8>(ss) / QUERY_RANK + a.eps);
#pragma unroll
        for (int k = 0; k < K; ++k)
            q8_lane(v[k] * (r * n.qr_norm[tid + 256 * k]), n.qr_q + size_t(t) * QUERY_RANK + tid + 256 * k, n.qr_d + size_t(t) * (QUERY_RANK / 32) + warp + 8 * k);
        return;
    }
    const Row row = n.rows[t];
    if (blockIdx.y == 1) {
        const float* x = n.kv + size_t(t) * HD + tid;
        const float v[2] = {x[0], x[256]};
        const float r = rsqrtf(block_sum<8>(v[0] * v[0] + v[1] * v[1]) / HD + a.eps);
        Window* to = row.ring + row.pos % a.slots;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int d = tid + 256 * k;
            float y = v[k] * (r * n.kv_norm[d]);
            if (d >= 448) y = rotate_lane(y, d - 448, row.pos, a.yarn, false);
            int e;
            unsigned c;
            round_lane<Grid::WindowFP8, CARRY>(y, e, c);
            to->code[d] = uint8_t(c);
            if (d % 32 == 0) to->scale[d / 32] = int16_t(e);
        }
        return;
    }
    // k_compress' 128 threads, four columns each
    if (tid >= 128) return;
    const int ratio = n.ratio;
    const bool complete = (row.pos + 1) % ratio == 0;
    const size_t slot = size_t(row.pos % a.slots) * HD;
    // the row before: of this window, where a lane's rows lie side by side, or in the ring since an earlier one
    const bool here = t > 0 && n.rows[t - 1].raw_a == row.raw_a && n.rows[t - 1].pos == row.pos - 1;
    const float *pa = here ? n.ca + size_t(t - 1) * HD : row.raw_a + size_t((row.pos - 1) % a.slots) * HD, *pg = here ? n.cg + size_t(t - 1) * HD : row.raw_g + size_t((row.pos - 1) % a.slots) * HD;
    float v[4], ss = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = tid + 128 * k;
        float x = n.ca[size_t(t) * HD + d];
        row.raw_a[slot + d] = x;
        if (ratio == 2) {
            const float g1 = n.cg[size_t(t) * HD + d];
            row.raw_g[slot + d] = g1;
            if (complete) {
                const float g0 = pg[d], m = fmaxf(g0, g1), w0 = expf(g0 - m), w1 = expf(g1 - m);
                x = (pa[d] * w0 + x * w1) / (w0 + w1);
            }
        }
        v[k] = complete ? x : 0.f;
        ss += v[k] * v[k];
    }
    const float s = rsqrtf(block_sum<4>(ss) / HD + 1e-20f);
    const int j = row.pos / ratio;
    Compressed* to = complete ? row.compressed[j / PAGE] + j % PAGE : nullptr;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = tid + 128 * k;
        float y = v[k] * s * n.latent_norm[d];
        q8_lane(y, n.latent_q + size_t(t) * HD + d, n.latent_d + size_t(t) * (HD / 32) + warp + 4 * k);
        if (!complete) continue;   // (of the whole block)
        if (d >= 448) y = rotate_lane(y, d - 448, j * ratio, true, false);
        const unsigned sc = fp8_code(lanes_max<16>(fmaxf(6 * 0x1p-9f, fabsf(y))) / 6);
        const unsigned c = fp4_code(fabsf(y) / fp8_value(sc)) | (signbit(y) ? 8u : 0u), o = __shfl_xor_sync(0xffffffffu, c, 1);
        if (d % 2 == 0) to->code[d / 2] = uint8_t(c | o << 4);
        if (d % 16 == 0) to->scale[d / 16] = uint8_t(sc);
    }
}
__global__ void __launch_bounds__(256) k_norms(NormArgs a) { norms_block<false>(a); }
__global__ void __launch_bounds__(256) k_norms_carry(NormArgs a) { norms_block<true>(a); }
// an index key projected from its latent: k_rms and k_kstore_fast
template <bool CARRY = false>
__global__ void __launch_bounds__(128) k_key_row(const float* key, const float* norm, const Row* rows, int ratio, float eps) {
    const int t = blockIdx.x, d = threadIdx.x;
    const Row r = rows[t];
    if ((r.pos + 1) % ratio) return;
    const float x = key[size_t(t) * ID + d];
    const float s = rsqrtf(block_sum<4>(x * x) / ID + eps);
    const int j = r.pos / ratio;
    float v = x * (s * norm[d]);
    if (d >= 64) v = rotate_lane(v, d - 64, j * ratio, true, false);
    int k;
    unsigned c;
    round_lane<Grid::IndexFP4, CARRY>(v, k, c);
    const unsigned o = __shfl_xor_sync(0xffffffffu, c, 1);
    IndexKey* y = r.keys[j / PAGE] + j % PAGE;
    if (d % 2 == 0) y->code[d / 2] = uint8_t(c | o << 4);
    if (d % 32 == 0) y->scale[d / 32] = uint8_t(k + 127);
}
// a head's splits to the split q8 row of the output's projection: k_merge_fast, k_output_fast, quantize_rows. AHEAD (FNX_DS41_LEAN_ATTENTION): what it reads of all its splits on the way
// together, the same sums behind it; the two loops go to memory a dozen times one after another for ten splits
template <bool AHEAD = false, bool CARRY = false>
__global__ void __launch_bounds__(HD) k_attn_out(const float* part, const float* sinks, const Row* rows, int heads, int splits, bool yarn, int8_t* tq, float* td) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* p = part + (size_t(t) * heads + h) * PARTS * (HD + 2);
    float m, den, acc = 0.f;
    int pos;
    if constexpr (AHEAD) {
        float top[PARTS], sum[PARTS], val[PARTS];
        const float sink = sinks[h];
        pos = rows[t].pos;
#pragma unroll
        for (int j = 0; j < PARTS; ++j) {
            const float* s = p + min(j, splits - 1) * (HD + 2);
            top[j] = s[HD], sum[j] = s[HD + 1], val[j] = s[d];
        }
        __syncwarp();
        m = sink;
#pragma unroll
        for (int j = 0; j < PARTS; ++j) if (j < splits) m = fmaxf(m, top[j]);
        den = expf(sink - m);
#pragma unroll
        for (int j = 0; j < PARTS; ++j)
            if (j < splits) {
                const float w = expf(top[j] - m);
                den = fmaf(w, sum[j], den);
                acc = fmaf(w, val[j], acc);
            }
    } else {
        m = sinks[h];
        for (int j = 0; j < splits; ++j) m = fmaxf(m, p[j * (HD + 2) + HD]);
        den = expf(sinks[h] - m);
        for (int j = 0; j < splits; ++j) {
            const float* s = p + j * (HD + 2);
            const float w = expf(s[HD] - m);
            den = fmaf(w, s[HD + 1], den);
            acc = fmaf(w, s[d], acc);
        }
        pos = d >= 448 ? rows[t].pos : 0;
    }
    float v = acc / den;
    if (d >= 448) v = rotate_lane(v, d - 448, pos, yarn, true);
    int k;
    unsigned c;
    v = round_lane<Grid::WindowFP8, CARRY>(v, k, c);
    const size_t at = (size_t(t) * heads + h) * HD + d;
    q8_lane(v, tq + at, td + at / 32);
}
// k_expand<false> by sixteen blocks a row
__global__ void k_expand_wide(const int* blocks, const Row* rows, int* entries, int* counts) {
    const int t = blockIdx.y, n = rows[t].pos + 1;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < CAND * 8; j += gridDim.x * blockDim.x) {
        const int b = blocks[size_t(t) * CAND + j / 8], id = b * 8 + j % 8;
        entries[size_t(t) * CAND * 8 + j] = b >= 0 && id < n ? id : -1;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) counts[t] = CAND * 8;
}
