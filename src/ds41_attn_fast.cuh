// The attention's kernels written for speed (FNX_DS41_ATTN_FAST=1; included by ds41_attn.cu, inside its anonymous
// namespace). The caches they write are the same bytes, the grids the same values; scores and attention sums are F32 as
// before, added in another order (tools/ds41_attn_test.cu holds both ways to the CPU reference at the same bars). What a
// query gets does not depend on the rows beside it: every split and order below is fixed by the query alone.
//
// Measured on the six cards with the kernels they replace, a verify window of 6 rows: attention 8 ms a stage at 150
// positions and 19-23 ms at 2,100, the FP8 grids 1.6 ms and the window's store 1.6 ms on the first stage. All 64 heads
// read one 512-wide K = V row, and every head decoded it again, a byte at a time, with a block-wide sum a key.

// A code's exponent and mantissa in a float's own fields: the grid's subnormals are then the float's, and one power of
// two scales every code right. (Denormals are kept: this file is built without -use_fast_math.)
__device__ __forceinline__ float fp8_value(unsigned c) { return __uint_as_float((c & 0x80u) << 24 | (c & 0x7fu) << 20) * 0x1p120f; }
__device__ __forceinline__ float fp4_value(unsigned c) { return __uint_as_float((c & 8u) << 28 | (c & 7u) << 22) * 0x1p126f; }
// 2^k, k in -126 .. 127
__device__ __forceinline__ float pow2(int k) { return __uint_as_float(unsigned(k + 127) << 23); }
// the nearest magnitude code to a >= 0, ties to the even code (code()'s answer): steps of 2^(e - 3) from 2^-9 up to code
// 126, and of 2^(e - 1) from 1/2 up to code 7
__device__ __forceinline__ unsigned fp8_code(float a) {
    const int e = max(int(__float_as_uint(a) >> 23) - 127, -6);
    return min((e + 6) * 8 + int(rintf(a * pow2(3 - e))), 126);
}
__device__ __forceinline__ unsigned fp4_code(float a) {
    const int e = max(int(__float_as_uint(a) >> 23) - 127, 0);
    return min(e * 2 + int(rintf(a * pow2(1 - e))), 7);
}
template <int LANES>
__device__ __forceinline__ float lanes_max(float v) {
#pragma unroll
    for (int o = LANES / 2; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float lanes_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// rotate() with a lane a value: i is the value's place among the row's last 64, its pair the lane beside it
__device__ __forceinline__ float rotate_lane(float v, int i, int pos, bool yarn, bool inv) {
    const float f = frequencies[(yarn ? 32 : 0) + i / 2];
    const float angle = float(pos) * f, c = cosf(angle), s = sinf(angle) * (inv ? -1 : 1);
    const float o = __shfl_xor_sync(0xffffffffu, v, 1);
    return i & 1 ? o * s + v * c : v * c - o * s;
}
// a warp's 32 values on their grid (a power-of-two scale from their largest): the value; k, c: the scale's exponent and
// the value's code
// CARRY (FNX_DS41_GRID_CARRY): the exponent without a division. a is a normal number m x 2^E, and ceil(log2(a / 6)) is E - 2, one more where m > 1.5; ceil(log2(a / 448)) is E - 8, one more
// where m > 1.75. A number that stops one short of the carry at that very mantissa, added to a's bits, carries for every larger one. (a / 6 and a / 448 round to a power of two at that mantissa
// alone: its neighbours' quotients lie more than half a step off.) An infinite a has today's 128, whose scale is infinite and whose inverse 0; a is never NaN, fmaxf drops one.
// The product with 2^-k is the quotient by 2^k, rounded once either way, below the normal numbers too
template <Grid G, bool CARRY = false>
__device__ __forceinline__ float round_lane(float v, int& k, unsigned& c) {
    constexpr bool fp8 = G == Grid::WindowFP8;
    const float a = lanes_max<32>(fmaxf(fp8 ? 1e-4f : 6 * 0x1p-126f, fabsf(v)));
    if constexpr (CARRY) {
        const unsigned bits = __float_as_uint(a);
        k = bits >= 0x7f800000u ? 128 : fp8 ? int((bits + 0x001fffffu) >> 23) - 135 : int((bits + 0x003fffffu) >> 23) - 129;
        const float s = __uint_as_float(unsigned(k + 127) << 23), u = fabsf(v) * __uint_as_float(unsigned(max(127 - k, 0)) << 23);
        c = fp8 ? fp8_code(u) : fp4_code(u);
        if (signbit(v)) c |= fp8 ? 128u : 8u;
        return (fp8 ? fp8_value(c) : fp4_value(c)) * s;
    }
    k = scale_exp(ldexpf(1.f, log2_ceil(a / (fp8 ? 448 : 6))));
    const float s = ldexpf(1.f, k), u = fabsf(v) / s;
    c = fp8 ? fp8_code(u) : fp4_code(u);
    if (signbit(v)) c |= fp8 ? 128u : 8u;
    return (fp8 ? fp8_value(c) : fp4_value(c)) * s;
}
template <Grid G, bool CARRY = false>
__global__ void k_round_fast(float* x, int n) {
    const int b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (b >= n / 32) return;
    float* p = x + size_t(blockIdx.y) * n + b * 32 + (threadIdx.x & 31);
    int k;
    unsigned c;
    *p = round_lane<G, CARRY>(*p, k, c);
}
// output_input in one launch: a head a block
template <bool CARRY = false>
__global__ void __launch_bounds__(512) k_output_fast(float* x, const Row* rows, int heads, bool yarn) {
    const int d = threadIdx.x;
    float* p = x + (size_t(blockIdx.x) * heads + blockIdx.y) * 512 + d;
    float v = *p;
    if (d >= 448) v = rotate_lane(v, d - 448, rows[blockIdx.x].pos, yarn, true);
    int k;
    unsigned c;
    *p = round_lane<Grid::WindowFP8, CARRY>(v, k, c);
}
template <bool CARRY = false>
__global__ void __launch_bounds__(512) k_window_fast(float* x, const Row* rows, int slots, bool yarn) {
    const int d = threadIdx.x;
    const Row r = rows[blockIdx.x];
    float* p = x + size_t(blockIdx.x) * 512 + d;
    float v = *p;
    if (d >= 448) v = rotate_lane(v, d - 448, r.pos, yarn, false);
    Window* dst = r.ring + r.pos % slots;
    int k;
    unsigned c;
    *p = round_lane<Grid::WindowFP8, CARRY>(v, k, c);
    dst->code[d] = uint8_t(c);
    if (d % 32 == 0) dst->scale[d / 32] = int16_t(k);
}
__global__ void __launch_bounds__(512) k_cstore_fast(const float* latent, const Row* rows, int ratio) {
    const int d = threadIdx.x;
    const Row r = rows[blockIdx.x];
    if ((r.pos + 1) % ratio) return;
    const int j = r.pos / ratio;
    float v = latent[size_t(blockIdx.x) * 512 + d];
    if (d >= 448) v = rotate_lane(v, d - 448, j * ratio, true, false);
    // 16 values a scale, itself an FP8 value
    const unsigned sc = fp8_code(lanes_max<16>(fmaxf(6 * 0x1p-9f, fabsf(v))) / 6);
    const unsigned c = fp4_code(fabsf(v) / fp8_value(sc)) | (signbit(v) ? 8u : 0u), o = __shfl_xor_sync(0xffffffffu, c, 1);
    Compressed* y = r.compressed[j / PAGE] + j % PAGE;
    if (d % 2 == 0) y->code[d / 2] = uint8_t(c | o << 4);
    if (d % 16 == 0) y->scale[d / 16] = uint8_t(sc);
}
template <bool CARRY = false>
__global__ void __launch_bounds__(128) k_kstore_fast(const float* key, const Row* rows, int ratio) {
    const int d = threadIdx.x;
    const Row r = rows[blockIdx.x];
    if ((r.pos + 1) % ratio) return;
    const int j = r.pos / ratio;
    float v = key[size_t(blockIdx.x) * 128 + d];
    if (d >= 64) v = rotate_lane(v, d - 64, j * ratio, true, false);
    int k;
    unsigned c;
    round_lane<Grid::IndexFP4, CARRY>(v, k, c);
    const unsigned o = __shfl_xor_sync(0xffffffffu, c, 1);
    IndexKey* y = r.keys[j / PAGE] + j % PAGE;
    if (d % 2 == 0) y->code[d / 2] = uint8_t(c | o << 4);
    if (d % 32 == 0) y->scale[d / 32] = uint8_t(k + 127);
}

// ---- the indexer's scores. Both sides are E2M1 values times a power of two a 32-value group, so a group's products are
// small integers: summed exactly by dp4a, then the four groups and 32 heads in F32. A thread a key, 256 keys a block, the
// query's heads as int8 in shared memory
__device__ __forceinline__ int fp4_pick(unsigned lo, unsigned hi, unsigned sel) {
    int r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(sel));
    return r;
}
// 12 + 2 v for four packed codes (their low 16 bits): 12 + |2v| where the sign bit is clear, 12 - |2v| where it is set
// (Project Maya's MXFP4 kernels, https://github.com/mw00/project-maya, shift their table the same way. The idea is shared, no code is.)
__device__ __forceinline__ int fp4_biased(unsigned c) {
    return fp4_pick(0x0f0e0d0cu, 0x18141210u, c) | fp4_pick(0x090a0b0cu, 0x00040608u, c ^ 0x8888u);
}
__device__ __forceinline__ int dp4(int a, int b, int c) { return __dp4a(a, b, c); }
constexpr int SCORE_KEYS = 256;
// A row's query as the blocks below keep it in shared memory, made once (FNX_DS41_QUERY_ONCE): 4,096 int8, then 128 steps and 128 offsets. A block of eight warps makes eight of its 128 groups
constexpr int QUERY_BYTES = 32 * 128 + 128 * 4 + 128 * 4, QUERY_BLOCKS = 16;
template <bool CARRY>
__global__ void __launch_bounds__(256) k_index_query(const float* qi, const Row* rows, char* room) {
    const int t = blockIdx.y, lane = threadIdx.x & 31, g = blockIdx.x * 8 + (threadIdx.x >> 5);
    char* to = room + size_t(t) * QUERY_BYTES;
    float v = qi[size_t(t) * 32 * 128 + g * 32 + lane], unit;
    if (g & 2) v = rotate_lane(v, (g & 1) * 32 + lane, rows[t].pos, true, false);
    int k, i;
    unsigned code;
    v = round_lane<Grid::IndexFP4, CARRY>(v, k, code);
    if (CARRY && k >= -110 && k <= 110) {   // (score_block's two ways)
        const int twice = fp4_pick(0x03020100u, 0x0c080604u, code & 7u);
        i = code & 8u ? -twice : twice, unit = pow2(k - 2);
    } else {
        const float a = lanes_max<32>(fabsf(v)), u = a > 0.f ? ldexpf(1.f, ilogbf(a) - 3) : 0.f;
        i = a > 0.f ? int(rintf(v / u)) : 0, unit = u * 0.5f;
    }
    to[g * 32 + lane] = char(i);
    int s = i;
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) reinterpret_cast<float*>(to + 4096)[g] = unit, reinterpret_cast<int*>(to + 4096 + 512)[g] = -12 * s;
}
// RAW: the queries and weights as they were projected: rope(), round() and the weights' 1/64 are done here too (FNX_DS41_MERGE)
// first: the block's first key
// CARRY, with RAW: also the queries' int8 from their codes at once. A code's value x 2 is 0 to 12, and the step 2^(k - 1). Below, a group whose largest is 3 x its scale has numbers twice as large and
// half the step: the same products, since both factors are exact. Groups near either end of the exponents (all zeros is one) go the old way
// READY, with RAW: qi is what k_index_query made of the queries
template <bool RAW, bool CARRY = false, bool READY = false>
__device__ __forceinline__ void score_block(const float* qi, const float* w, const Row* rows, int ratio, const int* entries, const int* counts, float* scores, int stride, int first) {
    __shared__ int4 q8[32][8];       // [head][32 words]
    __shared__ float unit[32][4];    // a group's int8 step x 1/2 (the keys' codes are 2 v)
    __shared__ int bias[32][4];      // -12 x its sum
    const int t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, c = first + tid;
    const int vis = (rows[t].pos + 1) / ratio, n = counts ? counts[t] : stride;
    float* out = scores + size_t(t) * stride;
    if (first >= max(entries ? n : min(n, vis), 0)) {
        if (c < stride) out[c] = -INFINITY;
        return;
    }
    if constexpr (!READY) qi += size_t(t) * 32 * 128;
    w += size_t(t) * 32;
    if constexpr (READY) {
        static_assert(SCORE_KEYS * sizeof(int4) == 4096, "a thread sixteen of the query's bytes");
        const char* ready = reinterpret_cast<const char*>(qi) + size_t(t) * QUERY_BYTES;
        const int4 q = reinterpret_cast<const int4*>(ready)[tid];
        if (tid < 128) {
            const float u = reinterpret_cast<const float*>(ready + 4096)[tid];
            const int b = reinterpret_cast<const int*>(ready + 4096 + 512)[tid];
            unit[tid / 4][tid % 4] = u, bias[tid / 4][tid % 4] = b;
        }
        q8[tid / 8][tid % 8] = q;
    } else
    for (int g = tid >> 5; g < 128; g += SCORE_KEYS / 32) {
        float v = qi[g * 32 + lane];
        if constexpr (RAW) {
            if (g & 2) v = rotate_lane(v, (g & 1) * 32 + lane, rows[t].pos, true, false);
            int k;
            unsigned code;
            v = round_lane<Grid::IndexFP4, CARRY>(v, k, code);
            if constexpr (CARRY)
                if (k >= -110 && k <= 110) {   // (the same for the whole warp)
                    const int twice = fp4_pick(0x03020100u, 0x0c080604u, code & 7u), i = code & 8u ? -twice : twice;
                    reinterpret_cast<int8_t*>(&q8[0][0])[g * 32 + lane] = int8_t(i);
                    int s = i;
#pragma unroll
                    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                    if (lane == 0) unit[g / 4][g % 4] = pow2(k - 2), bias[g / 4][g % 4] = -12 * s;
                    continue;
                }
        }
        const float a = lanes_max<32>(fabsf(v));
        // The grid's largest value is 3, 4 or 6 times the group's scale, so 1/8 of the power of two at or below it
        // divides every value, 15 times at most.
        const float u = a > 0.f ? ldexpf(1.f, ilogbf(a) - 3) : 0.f;
        const int i = a > 0.f ? int(rintf(v / u)) : 0;
        reinterpret_cast<int8_t*>(&q8[0][0])[g * 32 + lane] = int8_t(i);
        int s = i;
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) unit[g / 4][g % 4] = u * 0.5f, bias[g / 4][g % 4] = -12 * s;
    }
    __syncthreads();
    if (c >= stride) return;
    const int id = c < n ? (entries ? entries[size_t(t) * stride + c] : c) : -1;
    if (id < 0 || id >= vis) {
        out[c] = -INFINITY;
        return;
    }
    const unsigned* k = reinterpret_cast<const unsigned*>(rows[t].keys[id / PAGE] + id % PAGE);   // 68 bytes a key: words
    static_assert(sizeof(IndexKey) == 68 && offsetof(IndexKey, scale) == 64, "a key's 16 code words, then its scales");
    int kv[32];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const unsigned x = k[i];
        kv[2 * i] = fp4_biased(x), kv[2 * i + 1] = fp4_biased(x >> 16);
    }
    float ks[4];
    const unsigned e = k[16];
#pragma unroll
    for (int g = 0; g < 4; ++g) ks[g] = ldexpf(1.f, int(e >> (8 * g) & 255u) - 127);
    float total = 0.f;
#pragma unroll 1
    for (int h = 0; h < 32; ++h) {
        float dot = 0.f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int4 a = q8[h][2 * g], b = q8[h][2 * g + 1];
            const int* v = kv + 8 * g;
            int s = dp4(v[0], a.x, bias[h][g]);
            s = dp4(v[1], a.y, s), s = dp4(v[2], a.z, s), s = dp4(v[3], a.w, s);
            s = dp4(v[4], b.x, s), s = dp4(v[5], b.y, s), s = dp4(v[6], b.z, s), s = dp4(v[7], b.w, s);
            dot = fmaf(float(s) * unit[h][g], ks[g], dot);
        }
        total = fmaf(RAW ? w[h] * 0x1p-6f : w[h], fmaxf(dot, 0.f), total);
    }
    out[c] = total;
}
template <bool RAW, bool CARRY = false, bool READY = false>
__global__ void __launch_bounds__(SCORE_KEYS) k_scores_fast(const float* qi, const float* w, const Row* rows, int ratio, const int* entries, const int* counts, float* scores, int stride) {
    score_block<RAW, CARRY, READY>(qi, w, rows, ratio, entries, counts, scores, stride, blockIdx.x * SCORE_KEYS);
}

// ---- the attention: a block a query, eight heads and 64 keys; a thread two of the 512 columns. The keys come 16 at a
// time: decoded once for the eight heads, their products summed to a lane a key within each warp (15 shuffles for the 16
// sums) and across the warps in shared memory; then warp h holds head h's softmax so far, and every thread adds the
// weighted columns. k_merge's sum over the splits follows, the sink in its denominator alone
constexpr int AF_PASS = 16, AF_KEYS = 64, AF_HEADS = 8, AF_THREADS = 256;
constexpr int AF_PICKS = TOP / AF_KEYS;                                        // the selected rows' splits
constexpr int af_window(int ahead) { return (128 + ahead + AF_KEYS - 1) / AF_KEYS; }   // the window's
static_assert(AF_PICKS + af_window(0) <= PARTS && AF_THREADS / 32 == AF_HEADS && AF_THREADS * 2 == HD, "the splits' room; a warp a head");

__global__ void __launch_bounds__(AF_THREADS) k_attn_fast(const float* q, const Row* rows, int slots, int ratio, const int* sel, float* part,
                                                          int heads, int ahead, int wsplits) {
    __shared__ float red[AF_HEADS][AF_HEADS][AF_PASS];   // [warp][head][key]
    __shared__ float4 wt[AF_HEADS][AF_PASS / 4];
    __shared__ float keep[AF_HEADS];
    const int t = blockIdx.x, h0 = blockIdx.y * AF_HEADS, split = blockIdx.z, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const Row r = rows[t];
    const bool win = split < wsplits;
    const int first = max(0, r.pos - 127), nw = r.pos + ahead - first + 1, base = first % slots, vis = ratio ? (r.pos + 1) / ratio : 0;
    const int j0 = (win ? split : split - wsplits) * AF_KEYS;
    float qv[AF_HEADS][2], acc[AF_HEADS][2];
#pragma unroll
    for (int h = 0; h < AF_HEADS; ++h) {
        const float* p = q + (size_t(t) * heads + h0 + h) * HD + tid;
        qv[h][0] = p[0], qv[h][1] = p[AF_THREADS];
        acc[h][0] = acc[h][1] = 0.f;
    }
    float m = -INFINITY, den = 0.f;   // head `warp`'s, on every lane of its warp
    for (int j = j0; j < j0 + AF_KEYS; j += AF_PASS) {
        float v[AF_PASS][2];
        unsigned on = 0;
#pragma unroll
        for (int k = 0; k < AF_PASS; ++k) {
            v[k][0] = v[k][1] = 0.f;
            if (win) {
                if (j + k < nw) {
                    int s = base + j + k;
                    if (s >= slots) s -= slots;
                    const Window* y = r.ring + s;
                    v[k][0] = fp8_value(y->code[tid]) * pow2(y->scale[warp]);
                    v[k][1] = fp8_value(y->code[tid + AF_THREADS]) * pow2(y->scale[warp + AF_THREADS / 32]);
                    on |= 1u << k;
                }
            } else {
                const int id = sel[size_t(t) * TOP + j + k];
                if (id >= 0 && id < vis) {
                    const Compressed* y = r.compressed[id / PAGE] + id % PAGE;
                    const int sh = 4 * (tid & 1);
                    v[k][0] = fp4_value(y->code[tid / 2] >> sh) * fp8_value(y->scale[tid / 16]);
                    v[k][1] = fp4_value(y->code[(tid + AF_THREADS) / 2] >> sh) * fp8_value(y->scale[(tid + AF_THREADS) / 16]);
                    on |= 1u << k;
                }
            }
        }
        if (!on) continue;   // the same for every thread
#pragma unroll
        for (int h = 0; h < AF_HEADS; ++h) {
            float s[AF_PASS];
#pragma unroll
            for (int k = 0; k < AF_PASS; ++k) s[k] = fmaf(qv[h][1], v[k][1], qv[h][0] * v[k][0]);
            // lane l keeps the sums of the keys whose number has l's bits, half as many a step
#pragma unroll
            for (int o = AF_PASS / 2; o; o >>= 1) {
                const bool up = lane & o;
#pragma unroll
                for (int k = 0; k < o; ++k) {
                    const float mine = up ? s[k + o] : s[k], other = up ? s[k] : s[k + o];
                    s[k] = mine + __shfl_xor_sync(0xffffffffu, other, o);
                }
            }
            s[0] += __shfl_xor_sync(0xffffffffu, s[0], AF_PASS);
            if (lane < AF_PASS) red[warp][h][lane] = s[0];
        }
        __syncthreads();
        float s = -INFINITY;
        if (lane < AF_PASS && (on >> lane & 1u)) {
            s = 0.f;
#pragma unroll
            for (int w = 0; w < AF_HEADS; ++w) s += red[w][warp][lane];
            s *= 0.04419417382415922f;
        }
        const float nm = fmaxf(m, lanes_max<32>(s)), old = expf(m - nm), w = expf(s - nm);
        den = fmaf(den, old, lanes_sum(w));
        m = nm;
        if (lane < AF_PASS) reinterpret_cast<float*>(wt[warp])[lane] = w;
        if (lane == 0) keep[warp] = old;
        __syncthreads();
#pragma unroll
        for (int h = 0; h < AF_HEADS; ++h) {
            const float o = keep[h];
            acc[h][0] *= o, acc[h][1] *= o;
#pragma unroll
            for (int i = 0; i < AF_PASS / 4; ++i) {
                const float4 c = wt[h][i];
#pragma unroll
                for (int d = 0; d < 2; ++d) {
                    acc[h][d] = fmaf(c.x, v[4 * i][d], acc[h][d]);
                    acc[h][d] = fmaf(c.y, v[4 * i + 1][d], acc[h][d]);
                    acc[h][d] = fmaf(c.z, v[4 * i + 2][d], acc[h][d]);
                    acc[h][d] = fmaf(c.w, v[4 * i + 3][d], acc[h][d]);
                }
            }
        }
    }
    float* dst = part + ((size_t(t) * heads + h0) * PARTS + split) * (HD + 2);
#pragma unroll
    for (int h = 0; h < AF_HEADS; ++h) {
        dst[tid] = acc[h][0], dst[tid + AF_THREADS] = acc[h][1];
        if (h == warp && lane == 0) dst[HD] = m, dst[HD + 1] = den;
        dst += size_t(PARTS) * (HD + 2);
    }
}
__global__ void k_merge_fast(const float* part, const float* sinks, float* out, int heads, int splits) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* p = part + (size_t(t) * heads + h) * PARTS * (HD + 2);
    float m = sinks[h];
    for (int j = 0; j < splits; ++j) m = fmaxf(m, p[j * (HD + 2) + HD]);
    float den = expf(sinks[h] - m), acc[4] = {};
    for (int j = 0; j < splits; ++j) {
        const float* s = p + j * (HD + 2);
        const float w = expf(s[HD] - m);
        den = fmaf(w, s[HD + 1], den);
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[k] = fmaf(w, s[d + 128 * k], acc[k]);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) out[(size_t(t) * heads + h) * HD + d + 128 * k] = acc[k] / den;
}
