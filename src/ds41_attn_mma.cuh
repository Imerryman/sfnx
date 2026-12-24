// The attention on the tensor cores (included by ds41_attn.cu, inside its anonymous namespace). All 64 heads read one 512-wide K = V row, so
// even a single query is a real matrix product: 16 heads by 32 keys at a time, decoded to fp16 once a tile, through the tensor cores twice.
// In a block a query and its 16 heads (a prompt read in bulk, thousands of rows at a time), or with the keys split over ten blocks as
// k_attn_fast's are, for a window's few rows, where what counts is how long the longest block takes.
#include "mx_half.cuh"
constexpr int BA_KEYS = 32, BA_HEADS = 16, BA_THREADS = 256, BA_DIM = HD;
constexpr int BA_LD = BA_DIM + 8, BA_LDF = BA_DIM + 4, BA_PLD = BA_KEYS + 8;   // a few past the rows: fewer bank conflicts
constexpr size_t BA_SMEM = sizeof(__half) * (BA_HEADS * BA_LD + BA_KEYS * BA_LD + BA_HEADS * BA_PLD) + sizeof(float) * (BA_HEADS * BA_LDF + 3 * BA_HEADS);
constexpr int BA_SEG = BA_KEYS * BA_DIM / BA_THREADS, BA_SEGS = BA_DIM / BA_SEG;   // a thread's values of a tile, 64 of one row
constexpr int BA_SPLIT = AF_KEYS / BA_KEYS;   // tiles a split block takes
static_assert(BA_SEG == 64 && BA_SEGS == 8 && BA_SMEM <= 96 * 1024 && sizeof(Window) % 16 == 0 && sizeof(Compressed) % 16 == 0, "a tile's loads");

// E4M3's magnitude bits moved to fp16's exponent and mantissa are its value over 2^8, subnormals too; b: two codes in the low bytes
// of two halves
__device__ __forceinline__ __half2 e4_pair(unsigned b, __half2 by) {
    const unsigned h = (b & 0x007f007fu) << 7 | (b & 0x00800080u) << 8;
    return __hmul2(*reinterpret_cast<const __half2*>(&h), by);
}
__device__ __forceinline__ float two_to(int k) { return __uint_as_float(unsigned(k + 127) << 23); }
// f(0) .. f(N - 1), side by side; ONCE: one copy of the code gone through N times. A tile's loop is 19 KB of straight code, and a window of one row has ten blocks of it, each on an SM of its own
// that fetches all of it again in every layer (FNX_DS41_LEAN_ATTENTION, k_attn_tiles' SMALL)
template <bool ONCE, int N, class F>
__device__ __forceinline__ void tile_steps(F f) {
    if constexpr (ONCE) {
#pragma unroll 1
        for (int i = 0; i < N; ++i) f(i);
    } else {
#pragma unroll
        for (int i = 0; i < N; ++i) f(i);
    }
}
struct KeySeg {
    uint4 c[4];      // the window's 64 codes, or a picked row's in the first two
    unsigned scale;  // the window's two exponents, or the row's four scales
    int kind;        // 0: no key, 1: of the window, 2: picked
    // Which key and which 64 of its values a thread has. BY_KEY (FNX_DS41_TILE_BY_KEY): eight neighbours have eight keys. Store i of segment s of key k lies at 16 bytes x (65 k + 8 s + i), and
    // shared memory has eight groups of banks of that width: the eight segments of one key are all in one of them, the same segment of eight keys is in all eight
    template <bool BY_KEY> __device__ __forceinline__ static int key_of(unsigned tid) { return BY_KEY ? (tid >> 6) * 8 + (tid & 7) : tid / BA_SEGS; }
    template <bool BY_KEY> __device__ __forceinline__ static int seg_of(unsigned tid) { return BY_KEY ? tid >> 3 & 7 : tid % BA_SEGS; }
    template <bool BY_KEY>
    __device__ __forceinline__ void fetch(const Row& r, int slots, const int* picks, int vis, int first, int nw, int tile, int wtiles) {
        const int k = key_of<BY_KEY>(threadIdx.x), seg = seg_of<BY_KEY>(threadIdx.x);
        kind = 0;
        if (tile < wtiles) {
            const int j = tile * BA_KEYS + k;
            if (j >= nw) return;
            const Window* y = r.ring + (first + j) % slots;
            const uint4* q = reinterpret_cast<const uint4*>(y->code + seg * BA_SEG);
#pragma unroll
            for (int i = 0; i < 4; ++i) c[i] = q[i];
            scale = reinterpret_cast<const unsigned*>(y->scale)[seg];
            kind = 1;
        } else {
            const int id = picks[(tile - wtiles) * BA_KEYS + k];
            if (id < 0 || id >= vis) return;
            const Compressed* y = r.compressed[id / PAGE] + id % PAGE;
            const uint4* q = reinterpret_cast<const uint4*>(y->code + seg * BA_SEG / 2);
            c[0] = q[0], c[1] = q[1], c[2] = c[3] = make_uint4(0, 0, 0, 0);   // (put() moves all four down)
            scale = reinterpret_cast<const unsigned*>(y->scale)[seg];
            kind = 2;
        }
    }
    template <bool ONCE, bool BY_KEY>
    __device__ __forceinline__ void put(__half* kv) const {
        const int k = key_of<BY_KEY>(threadIdx.x), seg = seg_of<BY_KEY>(threadIdx.x);
        uint4* to = reinterpret_cast<uint4*>(kv + k * BA_LD + seg * BA_SEG);
        if (kind == 0) return tile_steps<ONCE, BA_SEG / 8>([&](int i) { to[i] = make_uint4(0, 0, 0, 0); });
        uint4 next[4] = {c[0], c[1], c[2], c[3]};   // (ONCE: moved down as they are used up; by an index known only as it runs they would lie in memory)
        tile_steps<ONCE, BA_SEG / 8>([&](int i) {   // eight values a store
            __half2 h[4];
            if (kind == 1) {
                const uint4 q = ONCE ? next[0] : c[i >> 1];
                if (ONCE && (i & 1)) next[0] = next[1], next[1] = next[2], next[2] = next[3];
                const unsigned a = i & 1 ? q.z : q.x, b = i & 1 ? q.w : q.y;
                const __half2 by = __float2half2_rn(two_to(int(short(scale >> (i >= 4 ? 16 : 0))) + 8));
                h[0] = e4_pair(__byte_perm(a, 0, 0x4140), by), h[1] = e4_pair(__byte_perm(a, 0, 0x4342), by);
                h[2] = e4_pair(__byte_perm(b, 0, 0x4140), by), h[3] = e4_pair(__byte_perm(b, 0, 0x4342), by);
            } else {   // E2M1 codes, two a byte, and an E4M3 scale for sixteen
                const uint4 q = ONCE ? next[0] : c[i >> 2];
                if (ONCE && (i & 3) == 3) next[0] = next[1];
                const unsigned x = (i & 3) == 0 ? q.x : (i & 3) == 1 ? q.y : (i & 3) == 2 ? q.z : q.w, e = scale >> (i >> 1) * 8 & 255u;
                const unsigned d = (e & 127u) << 7 | (e & 128u) << 8;
                const __half2 by = __hmul2(__half2half2(__ushort_as_half((unsigned short) d)), __float2half2_rn(256.f));
                mx_put4<false>(x, by, h), mx_put4<false>(x >> 16, by, h + 2);
            }
            to[i] = *reinterpret_cast<const uint4*>(h);
        });
    }
};
// PART: two tiles of the keys a block (blockIdx.z; the first wsplits blocks have the window's), and out is attention()'s part, for k_merge_fast.
// TURN: the queries come as they were projected, and rope() is done here (FNX_DS41_MERGE)
template <bool PART, bool TURN = false, bool SMALL = false, bool BY_KEY = false>
__global__ void __launch_bounds__(BA_THREADS) k_attn_tiles(const float* __restrict__ q, const Row* __restrict__ rows, int slots, int ratio,
                                                          const int* __restrict__ picks, const float* __restrict__ sinks, float* __restrict__ out, int heads, int wsplits) {
    using namespace nvcuda;
    extern __shared__ __align__(16) unsigned char ba_smem[];
    __half* qh = reinterpret_cast<__half*>(ba_smem);               // [16][BA_LD]
    __half* kv = qh + BA_HEADS * BA_LD;                            // [32][BA_LD]
    __half* ph = kv + BA_KEYS * BA_LD;                             // [16][BA_PLD]
    float* st = reinterpret_cast<float*>(ph + BA_HEADS * BA_PLD);  // [16][BA_LDF]: the warps' parts of the scores, then the tile's P V
    float* sm = st + BA_HEADS * BA_LDF;                            // [16]: a head's largest score so far
    float* sz = sm + BA_HEADS;                                     // [16]: its sum
    float* ssc = sz + BA_HEADS;                                    // [16]: what this tile scales the earlier ones by
    const int t = blockIdx.x, h0 = blockIdx.y * BA_HEADS, tid = threadIdx.x, warp = tid >> 5;
    const Row r = rows[t];
    const int first = max(0, r.pos - 127), nw = r.pos - first + 1, vis = ratio ? (r.pos + 1) / ratio : 0;
    const int wtiles = PART ? wsplits * BA_SPLIT : (nw + BA_KEYS - 1) / BA_KEYS;
    const int from = PART ? int(blockIdx.z) * BA_SPLIT : 0, tiles = PART ? from + BA_SPLIT : wtiles + (ratio ? TOP / BA_KEYS : 0);
    if (picks) picks += (size_t) t * TOP;
    q += ((size_t) t * heads + h0) * BA_DIM;
    if constexpr (TURN || SMALL) {   // a head's last 64 columns are the last threads' second ones
        const bool last = TURN && tid >= BA_THREADS - 64;
        float c = 1.f, s = 0.f;
        if (last) {
            const float angle = float(r.pos) * frequencies[(ratio ? 32 : 0) + (tid - (BA_THREADS - 64)) / 2];
            c = cosf(angle), s = sinf(angle);
        }
        if constexpr (SMALL) {   // all 32 of a thread's values on their way together (the loop below waits for each: 32 round trips one after another), and a rotated one's partner is its neighbour's
            constexpr int VALUES = BA_HEADS * BA_DIM / BA_THREADS;
            static_assert(BA_DIM == 2 * BA_THREADS, "a head's row in two steps, the rotated columns in the second");
            float v[VALUES];
#pragma unroll
            for (int i = 0; i < VALUES; ++i) v[i] = q[tid + i * BA_THREADS];
            __syncwarp();
#pragma unroll
            for (int i = 0; i < VALUES; ++i) {
                if (last && (i & 1)) {
                    const float o = __shfl_xor_sync(0xffffffffu, v[i], 1);
                    v[i] = tid & 1 ? o * s + v[i] * c : v[i] * c - o * s;
                }
                qh[i / 2 * BA_LD + tid + (i & 1) * BA_THREADS] = __float2half_rn(v[i]);
            }
        } else
        for (int e = tid; e < BA_HEADS * BA_DIM; e += BA_THREADS) {
            float v = q[e];
            if (last && e % BA_DIM >= BA_DIM - 64) {
                const float o = q[e ^ 1];
                v = e & 1 ? o * s + v * c : v * c - o * s;
            }
            qh[e / BA_DIM * BA_LD + e % BA_DIM] = __float2half_rn(v);
        }
    } else {
        for (int e = tid; e < BA_HEADS * BA_DIM; e += BA_THREADS) qh[e / BA_DIM * BA_LD + e % BA_DIM] = __float2half_rn(q[e]);
    }
    if (tid < BA_HEADS) sm[tid] = -INFINITY, sz[tid] = 0.f;
    const int row = tid / 16, col = tid % 16;   // this thread's: head `row`; keys col and col + 16; columns col + 16 j
    float o[BA_DIM / 16];
#pragma unroll
    for (int j = 0; j < BA_DIM / 16; ++j) o[j] = 0.f;
    KeySeg seg;
    seg.fetch<BY_KEY>(r, slots, picks, vis, first, nw, from, wtiles);
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) wmma::load_matrix_sync(fq[k], qh + warp * 64 + k * 16, BA_LD);
    for (int i = from; i < tiles; ++i) {
        seg.put<SMALL, BY_KEY>(kv);
        if (i + 1 < tiles) seg.fetch<BY_KEY>(r, slots, picks, vis, first, nw, i + 1, wtiles);
        __syncthreads();   // (and the tile before is out of st)
        {   // warp w: columns 64 w .. 64 w + 63 of q K^T, for two tiles of 16 keys
            tile_steps<SMALL, 2>([&](int u) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fk;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
                wmma::fill_fragment(fs, 0.f);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    wmma::load_matrix_sync(fk, kv + u * 16 * BA_LD + warp * 64 + k * 16, BA_LD);
                    wmma::mma_sync(fs, fq[k], fk, fs);
                }
                wmma::store_matrix_sync(st + warp * BA_KEYS + u * 16, fs, BA_LDF, wmma::mem_row_major);
            });
        }
        __syncthreads();
        {   // the softmax so far, 16 lanes a head
            float s[2], top = -INFINITY;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                float v = 0.f;
#pragma unroll
                for (int w = 0; w < BA_THREADS / 32; ++w) v += st[row * BA_LDF + w * BA_KEYS + u * 16 + col];
                const int j = u * 16 + col;
                bool on;
                if (i < wtiles) on = i * BA_KEYS + j < nw;
                else {
                    const int id = picks[(i - wtiles) * BA_KEYS + j];
                    on = id >= 0 && id < vis;
                }
                s[u] = on ? v * 0.04419417382415922f : -INFINITY;
                top = fmaxf(top, s[u]);
            }
#pragma unroll
            for (int off = 8; off; off >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, off, 16));
            const float was = sm[row], now = fmaxf(was, top);
            float sum = 0.f;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const float p = s[u] == -INFINITY ? 0.f : expf(s[u] - now);
                sum += p;
                ph[row * BA_PLD + u * 16 + col] = __float2half_rn(p);
            }
#pragma unroll
            for (int off = 8; off; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
            __syncwarp();
            if (col == 0) {
                const float by = was == -INFINITY ? 0.f : expf(was - now);
                ssc[row] = by, sz[row] = sz[row] * by + sum, sm[row] = now;
            }
        }
        __syncthreads();
        {   // P V, the same rows as values: warp w's four tiles of 16 columns
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) wmma::load_matrix_sync(fp[k], ph + k * 16, BA_PLD);
            tile_steps<SMALL, 4>([&](int c) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo;
                const int d = warp * 64 + c * 16;
                wmma::fill_fragment(fo, 0.f);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    wmma::load_matrix_sync(fv, kv + k * 16 * BA_LD + d, BA_LD);
                    wmma::mma_sync(fo, fp[k], fv, fo);
                }
                wmma::store_matrix_sync(st + d, fo, BA_LDF, wmma::mem_row_major);
            });
        }
        __syncthreads();
        const float by = ssc[row];
#pragma unroll
        for (int j = 0; j < BA_DIM / 16; ++j) o[j] = fmaf(o[j], by, st[row * BA_LDF + col + 16 * j]);
    }
    if (h0 + row >= heads) return;
    if constexpr (PART) {
        out += (((size_t) t * heads + h0 + row) * PARTS + blockIdx.z) * (HD + 2);
#pragma unroll
        for (int j = 0; j < BA_DIM / 16; ++j) out[16 * j + col] = o[j];
        if (col == 0) out[HD] = sm[row], out[HD + 1] = sz[row];
        return;
    }
    // the sink counts in the sum alone
    const float sink = sinks[h0 + row], m = fmaxf(sm[row], sink), by = expf(sm[row] - m) / (sz[row] * expf(sm[row] - m) + expf(sink - m));
    out += ((size_t) t * heads + h0 + row) * BA_DIM + col;
#pragma unroll
    for (int j = 0; j < BA_DIM / 16; ++j) out[16 * j] = o[j] * by;
}
