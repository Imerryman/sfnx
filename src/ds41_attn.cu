#include "ds41_attn.hpp"
#include "ds41_index_warp.hpp"
#include "ds41_index_prefix.hpp"
#include "ds41_score_grid.hpp"
#include "ds41_attn_tree.hpp"
#include "ds41_tries.hpp"
#include "ds41_words.cuh"
#include <cuda_fp16.h>
#include <mma.h>
#include <atomic>
#include <cmath>
#include <climits>
#include <stdexcept>
#include <string>

namespace fnx::ds41_attn {
namespace {
// Initialized once per device, outside capture. Identical F32 frequencies in every
// launch avoid a device pow approximation being amplified at million-token positions.
__constant__ float frequencies[64];
std::atomic<bool> initialized[64]{};
void need(bool b, const char* s) {
    if (!b)
        throw std::runtime_error(s);
}
void ck(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
void launched() {
    ck(cudaGetLastError());
}
int device() {
    int d = -1;
    ck(cudaGetDevice(&d));
    need(d >= 0 && d < 64, "ds41 attention: unsupported device ordinal");
    return d;
}
void ready() {
    need(initialized[device()].load(std::memory_order_acquire), "ds41 attention: call init() before capture or launch");
}
void shape(int T) {
    need(T > 0 && T <= 8192, "ds41 attention: rows must be 1..8192");
}
void ratio_ok(int r) {
    need(r == 1 || r == 2, "ds41 attention: ratio must be 1 or 2");
}
void groups_ok(int g) {
    need(g >= 1 && g <= 8, "ds41 attention: whole output groups, 1..8");
}
__device__ float sum(float v) {
    __shared__ float s[256];
    int t = threadIdx.x;
    s[t] = v;
    __syncthreads();
    for (int d = blockDim.x / 2; d; d /= 2) {
        if (t < d)
            s[t] += s[t + d];
        __syncthreads();
    }
    float result = s[0];
    __syncthreads();
    return result;
}
__device__ float e4(unsigned c) {
    int e = c >> 3, m = c & 7;
    return e ? ldexpf(1 + float(m) / 8, e - 7) : ldexpf(float(m), -9);
}
__device__ float e2(unsigned c) {
    const float v[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return (c & 8) ? -v[c & 7] : v[c & 7];
}
__device__ unsigned code(float x, bool fp4) {
    float a = fabsf(x);
    unsigned lo = 0, hi = fp4 ? 7 : 126;
    while (lo < hi) {
        unsigned m = (lo + hi) / 2;
        if ((fp4 ? e2(m) : e4(m)) < a)
            lo = m + 1;
        else
            hi = m;
    }
    unsigned c = lo;
    if (lo) {
        float dl = fabsf(a - (fp4 ? e2(lo - 1) : e4(lo - 1))), dh = fabsf(a - (fp4 ? e2(lo) : e4(lo)));
        if (dl < dh || (dl == dh && !((lo - 1) & 1)))
            c = lo - 1;
    }
    return c | (signbit(x) ? (fp4 ? 8 : 128) : 0);
}
__device__ float decode(unsigned c, bool fp4) {
    return fp4 ? e2(c) : ((c & 128) ? -e4(c & 127) : e4(c));
}
// ceil(log2 p), exact: kernel.py:22-33 (fast_log2_ceil) reads the exponent field, and ilogbf
// reads the same one. log2f is specified to ~1 ulp rather than exact, and int()/ceilf() then
// fall on the wrong side of a power of two -- twice over: at p == 2^k itself, and for the p up to
// 33 floats above 2^k whose log2 rounds back to exactly k (measured; the band is empty for |k|<=4,
// widest at |k|=126 where the index grid lives). One bit-exact ilogbf settles both: floor(log2 p)
// is the answer only when p is that power of two. p is never subnormal here -- the floors in
// scale() keep it >= 2^-126, the smallest normal -- so this matches the field rule outright.
__device__ int log2_ceil(float p) {
    int e = ilogbf(p); // INT_MAX for inf and INT_MIN for 0/NaN: ldexpf(1,e) reproduces p
    return p == ldexpf(1.f, e) ? e : e + 1;
}
// The exponent goes to storage as an E8M0 byte (IndexKey, biased 127) or an int16 (Window), and
// every finite grid lands inside [-127,128]. A non-finite amax is already outside the grid's
// domain; saturating keeps the stored scale defined instead of wrapping into a plausible other one.
__device__ int scale_exp(float s) {
    int k = log2_ceil(s);
    return k < -127 ? -127 : k > 128 ? 128 : k;
}
__device__ float scale(const float* x, int n, Grid g) {
    bool fp4 = g != Grid::WindowFP8, es = g == Grid::CompressedFP4;
    float a = es ? 6 * ldexpf(1.f, -9) : (fp4 ? 6 * ldexpf(1.f, -126) : 1e-4f);
    for (int i = 0; i < n; ++i)
        a = fmaxf(a, fabsf(x[i]));
    // A too-high scale halves the whole block against the value written back to x.
    return es ? decode(code(a / 6, false), false) : ldexpf(1.f, log2_ceil(a / (fp4 ? 6 : 448)));
}
__device__ void rotate(float* x, int width, int pos, bool yarn, bool inv) {
    for (int i = threadIdx.x; i < 32; i += blockDim.x) {
        float f = frequencies[(yarn ? 32 : 0) + i];
        float angle = float(pos) * f, c = cosf(angle), s = sinf(angle) * (inv ? -1 : 1), a = x[width - 64 + 2 * i],
              b = x[width - 63 + 2 * i];
        x[width - 64 + 2 * i] = a * c - b * s;
        x[width - 63 + 2 * i] = a * s + b * c;
    }
}
__device__ void pack_c(const float* x, Compressed* y) {
    for (int b = threadIdx.x; b < 32; b += blockDim.x) {
        float s = scale(x + 16 * b, 16, Grid::CompressedFP4);
        y->scale[b] = code(s, false);
        for (int i = 0; i < 16; i += 2)
            y->code[8 * b + i / 2] = code(x[16 * b + i] / s, true) | (code(x[16 * b + i + 1] / s, true) << 4);
    }
}
__device__ void pack_k(const float* x, IndexKey* y) {
    for (int b = threadIdx.x; b < 4; b += blockDim.x) {
        float s = scale(x + 32 * b, 32, Grid::IndexFP4);
        y->scale[b] = unsigned(scale_exp(s) + 127); // s is exactly a power of two
        for (int i = 0; i < 32; i += 2)
            y->code[16 * b + i / 2] = code(x[32 * b + i] / s, true) | (code(x[32 * b + i + 1] / s, true) << 4);
    }
}
__device__ float load(const Compressed* x, int d) {
    return e2((x->code[d / 2] >> (4 * (d & 1))) & 15) * e4(x->scale[d / 16]);
}
__device__ float load(const IndexKey* x, int d) {
    return e2((x->code[d / 2] >> (4 * (d & 1))) & 15) * ldexpf(1.f, int(x->scale[d / 32]) - 127);
}
__device__ float load(const Window* x, int d) {
    return ldexpf(decode(x->code[d], false), x->scale[d / 32]);
}
__global__ void k_linear(const float* x, const float* w, float* y, int in, int out) {
    int o = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (o >= out)
        return;
    float v = 0;
    for (int i = 0; i < in; ++i)
        v += x[size_t(t) * in + i] * w[size_t(o) * in + i];
    y[size_t(t) * out + o] = v;
}
__global__ void k_rms(float* x, const float* norm, int n, float eps) {
    x += size_t(blockIdx.x) * n;
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        ss += x[i] * x[i];
    float r = rsqrtf(sum(ss) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        x[i] *= r * norm[i];
}
__global__ void k_rope(float* x, const Row* rows, int n, int heads, bool yarn, bool inverse) {
    rotate(x + (size_t(blockIdx.x) * heads + blockIdx.y) * n, n, rows[blockIdx.x].pos, yarn, inverse);
}
__global__ void k_round(float* x, int n, Grid g) {
    int b = blockIdx.x * blockDim.x + threadIdx.x, bs = g == Grid::CompressedFP4 ? 16 : 32;
    if (b >= n / bs)
        return;
    x += size_t(blockIdx.y) * n + b * bs;
    float s = scale(x, bs, g);
    bool fp4 = g != Grid::WindowFP8;
    for (int i = 0; i < bs; ++i)
        x[i] = decode(code(x[i] / s, fp4), fp4) * s;
}
__global__ void k_window(float* x, const Row* rows, int slots, bool yarn) {
    int t = blockIdx.x;
    __shared__ float v[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x)
        v[i] = x[size_t(t) * 512 + i];
    __syncthreads();
    rotate(v, 512, rows[t].pos, yarn, false);
    __syncthreads();
    Window* dst = rows[t].ring + rows[t].pos % slots;
    for (int b = threadIdx.x; b < 16; b += blockDim.x) {
        float s = scale(v + b * 32, 32, Grid::WindowFP8);
        dst->scale[b] = scale_exp(s); // s is exactly a power of two
        for (int i = 0; i < 32; ++i) {
            unsigned c = code(v[b * 32 + i] / s, false);
            dst->code[b * 32 + i] = c;
            x[size_t(t) * 512 + b * 32 + i] = decode(c, false) * s;
        }
    }
}
__global__ void k_raw(const float* a, const float* g, const Row* rows, int slots, int ratio) {
    int t = blockIdx.x;
    Row r = rows[t];
    size_t o = size_t(r.pos % slots) * 512;
    for (int d = threadIdx.x; d < 512; d += blockDim.x) {
        r.raw_a[o + d] = a[size_t(t) * 512 + d];
        if (ratio == 2)
            r.raw_g[o + d] = g[size_t(t) * 512 + d];
    }
}
__global__ void k_compress(const Row* rows, const float* norm, float* latent, int slots, int ratio) {
    int t = blockIdx.x;
    Row r = rows[t];
    float v[4], ss = 0;
    bool complete = (r.pos + 1) % ratio == 0;
    for (int k = 0; k < 4; ++k) {
        int d = threadIdx.x + 128 * k;
        float a = r.raw_a[size_t(r.pos % slots) * 512 + d];
        if (ratio == 2 && complete) {
            size_t prev = size_t((r.pos - 1) % slots) * 512 + d, cur = size_t(r.pos % slots) * 512 + d;
            float g0 = r.raw_g[prev], g1 = r.raw_g[cur], m = fmaxf(g0, g1), w0 = expf(g0 - m), w1 = expf(g1 - m);
            a = (r.raw_a[prev] * w0 + a * w1) / (w0 + w1);
        }
        v[k] = complete ? a : 0;
        ss += v[k] * v[k];
    }
    float s = rsqrtf(sum(ss) / 512 + 1e-20f);
    for (int k = 0; k < 4; ++k) {
        int d = threadIdx.x + 128 * k;
        latent[size_t(t) * 512 + d] = v[k] * s * norm[d];
    }
}
__global__ void k_cstore(const float* latent, const Row* rows, int ratio) {
    int t = blockIdx.x;
    Row r = rows[t];
    if ((r.pos + 1) % ratio)
        return;
    int j = r.pos / ratio;
    __shared__ float v[512];
    for (int d = threadIdx.x; d < 512; d += blockDim.x)
        v[d] = latent[size_t(t) * 512 + d];
    __syncthreads();
    rotate(v, 512, j * ratio, true, false);
    __syncthreads();
    pack_c(v, r.compressed[j / PAGE] + j % PAGE);
}
__global__ void k_kstore(const float* key, const Row* rows, int ratio) {
    int t = blockIdx.x;
    Row r = rows[t];
    if ((r.pos + 1) % ratio)
        return;
    int j = r.pos / ratio;
    __shared__ float v[128];
    v[threadIdx.x] = key[size_t(t) * 128 + threadIdx.x];
    __syncthreads();
    rotate(v, 128, j * ratio, true, false);
    __syncthreads();
    pack_k(v, r.keys[j / PAGE] + j % PAGE);
}
__device__ __forceinline__ void score_column(const float* qi, const float* w, const Row* rows, int ratio, const int* entries,
                                                const int* counts, float* scores, int stride, int t, int c) {
    int j = entries ? entries[size_t(t) * stride + c] : c;
    bool valid = j >= 0 && j < (rows[t].pos + 1) / ratio && (!counts || c < counts[t]);
    if (!valid) {
        if (!threadIdx.x)
            scores[size_t(t) * stride + c] = -INFINITY;
        return;
    }
    const IndexKey* key = rows[t].keys[j / PAGE] + j % PAGE;
    float total = 0;
    for (int h = 0; h < 32; ++h) {
        float p = qi[(size_t(t) * 32 + h) * 128 + threadIdx.x] * load(key, threadIdx.x);
        float dot = sum(p);
        if (!threadIdx.x)
            total += w[size_t(t) * 32 + h] * fmaxf(dot, 0.f);
    }
    if (!threadIdx.x)
        scores[size_t(t) * stride + c] = total;
}
__global__ void k_scores(const float* qi, const float* w, const Row* rows, int ratio, const int* entries,
                         const int* counts, float* scores, int stride) {
    int t = blockIdx.y, c = blockIdx.x;
    if (c < stride) score_column(qi, w, rows, ratio, entries, counts, scores, stride, t, c);
}
__global__ void k_score_grid(const float* qi, const float* w, const Row* rows, int ratio, const int* entries,
                             const int* counts, float* scores, int stride) {
    const int t = blockIdx.y;
    const int end = score_end(stride, (rows[t].pos + 1) / ratio, entries != nullptr, counts ? counts[t] : stride);
    // Disjoint ranges. The suffix needs one store per column, not a CTA.
    for (size_t c = size_t(end) + blockIdx.x * blockDim.x + threadIdx.x; c < size_t(stride); c += gridDim.x * blockDim.x)
        scores[size_t(t) * stride + c] = -INFINITY;
    // Every thread in the CTA visits the same sequence of columns. sum()
    // ends in a CTA barrier before the same scratch can be used again.
    for (size_t c = blockIdx.x; c < size_t(end); c += gridDim.x)
        score_column(qi, w, rows, ratio, entries, counts, scores, stride, t, int(c));
}
// One warp owns one (query, candidate). All branches before shuffle are
// uniform within that warp. Four independent warps can share a CTA without
// a block-wide reduction or a dependency on another candidate.
constexpr int score_warps = 4;
__global__ void k_scores_warp(const float* qi, const float* w, const Row* rows, int ratio, const int* entries,
                              const int* counts, float* scores, int stride) {
    const int t = blockIdx.y, c = blockIdx.x * score_warps + threadIdx.x / 32;
    if (c >= stride) return;
    const int lane = threadIdx.x % 32;
    const size_t dst = size_t(t) * stride + c;
    const int j = counts && c >= counts[t] ? -1 : entries ? entries[dst] : c;
    if (j < 0 || j >= (rows[t].pos + 1) / ratio) {
        if (lane == 0) scores[dst] = -INFINITY;
        return;
    }
    const IndexKey* key = rows[t].keys[j / PAGE] + j % PAGE;
    const float k0 = load(key, lane), k32 = load(key, lane + 32);
    const float k64 = load(key, lane + 64), k96 = load(key, lane + 96);
    float total = 0;
    #pragma unroll 4
    for (int h = 0; h < 32; ++h) {
        float dot = score_lane(qi + (size_t(t) * 32 + h) * 128 + lane, k0, k32, k64, k96);
        #pragma unroll
        for (int d = 16; d; d /= 2)
            dot += __shfl_down_sync(0xffffffffu, dot, d);
        if (lane == 0) total += w[size_t(t) * 32 + h] * fmaxf(dot, 0.f);
    }
    if (lane == 0) scores[dst] = total;
}
__device__ unsigned long long order(float s, int id) {
    if (s == -INFINITY || id < 0)
        return 0;
    unsigned u = __float_as_uint(s == 0 ? 0.f : s);
    u = (u & 0x80000000u) ? ~u : u ^ 0x80000000u;
    return (static_cast<unsigned long long>(u) << 32) | unsigned(INT_MAX - id);
}
// Cache 8192 ordering keys in 64 KiB dynamic shared memory. Bigger lists stream
// through the same radix threshold; memory is bounded independent of context.
template <bool Trim>
__global__ void k_top(const float* scores, const int* ids, const int* n, int stride, int k, int* out) {
    extern __shared__ unsigned long long cache[];
    __shared__ int reduce[256], chosen[2048], used;
    TopExtent extent;
    int t = blockIdx.x, tid = threadIdx.x, N = n[t], valid = 0;
    scores += size_t(t) * stride;
    if (ids)
        ids += size_t(t) * stride;
    for (int j = tid; j < N; j += 256) {
        auto key = order(scores[j], ids ? ids[j] : j);
        if (j < 8192)
            cache[j] = key;
        valid += key != 0;
        if constexpr (Trim) extent.visit(j, ids ? ids[j] : j, key != 0);
    }
    reduce[tid] = valid;
    if constexpr (Trim) {
        // Reuse the first 256 entries of the later sort buffer. The block
        // vote is also the barrier publishing these and the valid counts.
        chosen[tid] = extent.end;
        extent.identity = __syncthreads_and(extent.identity);
    } else {
        __syncthreads();
    }
    for (int d = 128; d; d /= 2) {
        if (tid < d) {
            reduce[tid] += reduce[tid + d];
            if constexpr (Trim) chosen[tid] = max(chosen[tid], chosen[tid + d]);
        }
        __syncthreads();
    }
    int want = min(k, reduce[0]);
    if constexpr (Trim) {
        // The suffix consists entirely of zero keys. A positive radix
        // trial never counts them, including in the non-identity case.
        N = extent.end = chosen[0];
        if (extent.direct(reduce[0], k)) {
            for (int j = tid; j < k; j += 256)
                out[size_t(t) * k + j] = j < N ? j : -1;
            return;
        }
    }
    __syncthreads();
    unsigned long long prefix = 0;
    for (int bit = 63; bit >= 0; --bit) {
        unsigned long long trial = prefix | (1ull << bit);
        int count = 0;
        for (int j = tid; j < N; j += 256) {
            auto key = j < 8192 ? cache[j] : order(scores[j], ids ? ids[j] : j);
            count += key >= trial;
        }
        reduce[tid] = count;
        __syncthreads();
        for (int d = 128; d; d /= 2) {
            if (tid < d)
                reduce[tid] += reduce[tid + d];
            __syncthreads();
        }
        if (reduce[0] >= want && want)
            prefix = trial;
        __syncthreads();
    }
    for (int j = tid; j < 2048; j += 256)
        chosen[j] = INT_MAX;
    if (!tid)
        used = 0;
    __syncthreads();
    for (int j = tid; j < N; j += 256) {
        auto key = j < 8192 ? cache[j] : order(scores[j], ids ? ids[j] : j);
        if (want && key >= prefix) {
            int dst = atomicAdd(&used, 1);
            if (dst < k)
                chosen[dst] = ids ? ids[j] : j;
        }
    }
    __syncthreads();
    int padded = 1;
    while (padded < k)
        padded *= 2;
    for (int sz = 2; sz <= padded; sz *= 2)
        for (int step = sz / 2; step; step /= 2) {
            for (int j = tid; j < padded; j += 256) {
                int other = j ^ step;
                if (other > j) {
                    int a = chosen[j], b = chosen[other];
                    if ((a > b) == ((j & sz) == 0)) {
                        chosen[j] = b;
                        chosen[other] = a;
                    }
                }
            }
            __syncthreads();
        }
    for (int j = tid; j < k; j += 256)
        out[size_t(t) * k + j] = chosen[j] == INT_MAX ? -1 : chosen[j];
}
__global__ void k_candidates(const float* scores, const Row* rows, float* bs, int* nb, int stride, int blocks) {
    int t = blockIdx.y, b = blockIdx.x * blockDim.x + threadIdx.x, n = rows[t].pos + 1;
    if (b >= blocks)
        return;
    // top() reads nb[t] <= stride elements per row of bs, and pos lives only on the
    // device, so an under-sized blocks (below ceil(visible/8)) clamps the list to what
    // fits: the newest blocks drop out instead of nb[t] running past every bs row.
    int nblk = (n + 7) / 8, N = nblk < blocks ? nblk : blocks;
    float s = -INFINITY;
    for (int j = b * 8; j < min(n, (b + 1) * 8); ++j)
        s = fmaxf(s, scores[size_t(t) * stride + j]);
    if (b == N - 1 && N == nblk) // the newest visible block, and only while it is in the list
        s = INFINITY;
    bs[size_t(t) * blocks + b] = s;
    if (!b)
        nb[t] = N;
}
template<bool Trim>
__global__ void k_expand(const int* blocks, const Row* rows, int* entries, int* counts) {
    int t = blockIdx.x, n = rows[t].pos + 1;
    int end = 0;
    // Preserve fixed eight slots per block, including the newest partial block.
    for (int j = threadIdx.x; j < CAND * 8; j += blockDim.x) {
        int b = blocks[size_t(t) * CAND + j / 8], id = b * 8 + j % 8;
        const bool valid = b >= 0 && id < n;
        entries[size_t(t) * CAND * 8 + j] = valid ? id : -1;
        if constexpr (Trim) {
            if (valid) end = j + 1;
        }
    }
    if constexpr (Trim) {
        // Four whole warps. Keep the extent, not the number of valid IDs.
        __shared__ int ends[4];
        for (int d = 16; d; d /= 2)
            end = max(end, __shfl_down_sync(0xffffffffu, end, d));
        if (threadIdx.x % 32 == 0) ends[threadIdx.x / 32] = end;
        __syncthreads();
        if (!threadIdx.x) counts[t] = max(max(ends[0], ends[1]), max(ends[2], ends[3]));
    } else if (!threadIdx.x)
        counts[t] = CAND * 8;
}
// Exactly 128 threads. Each warp computes the same 32 partials, then
// follows the original 16..1 strides. Every thread needs lane zero's sum.
// The second barrier protects the reads before reuse on the next key.
__device__ __forceinline__ float attn_tree_sum(float dot) {
    __shared__ float values[128];
    const int lane = threadIdx.x & 31;
    values[threadIdx.x] = dot;
    __syncthreads();
    float x = attn_tree_lane(values, lane);
    __syncthreads();
#pragma unroll
    for (int d = 16; d; d /= 2)
        x += __shfl_down_sync(0xffffffffu, x, d);
    return __shfl_sync(0xffffffffu, x, 0);
}

// ds41 WP11: ahead > 0 also reads the ring's rows at positions pos + 1 .. pos + ahead (DSpark's block rows, which every
// query of the block sees: get_dspark_topk_idxs); the trunk passes 0
template <bool Tree>
__global__ void k_attn(const float* q, const float* sinks, const Row* rows, int slots, int ratio, const int* sel,
                       float* part, int heads, int ahead) {
    int t = blockIdx.x, h = blockIdx.y, split = blockIdx.z, d = threadIdx.x;
    Row r = rows[t];
    float acc[4] = {}, qv[4];
    for (int k = 0; k < 4; ++k)
        qv[k] = q[(size_t(t) * heads + h) * 512 + d + 128 * k];
    float m = -INFINITY, den = 0;
    int first = max(0, r.pos - 127), nw = r.pos + ahead - first + 1;
    // Window-only layers pass ratio 0. Take the compressed visibility by hand: the
    // division is loop-invariant, so nvcc hoists it above the short-circuit and hardware
    // divides 0 without trapping (an unspecified bound then admits rows to attend).
    int vis = ratio ? (r.pos + 1) / ratio : 0;
    for (int j = split; j < nw + (ratio ? 512 : 0); j += SPLIT) {
        int id = j < nw ? first + j : sel[size_t(t) * 512 + j - nw];
        if (j >= nw && (id < 0 || id >= vis))
            continue;
        float v[4], dot = 0;
        for (int k = 0; k < 4; ++k) {
            int e = d + 128 * k;
            v[k] = j < nw ? load(r.ring + id % slots, e) : load(r.compressed[id / PAGE] + id % PAGE, e);
            dot += qv[k] * v[k];
        }
        float s = (Tree ? attn_tree_sum(dot) : sum(dot)) * 0.04419417382415922f;
        float nm = fmaxf(m, s), old = expf(m - nm), w = expf(s - nm);
        den = den * old + w;
        for (int k = 0; k < 4; ++k)
            acc[k] = acc[k] * old + w * v[k];
        m = nm;
    }
    float* dst = part + ((size_t(t) * heads + h) * SPLIT + split) * 514;
    for (int k = 0; k < 4; ++k)
        dst[d + 128 * k] = acc[k];
    if (!d) {
        dst[512] = m;
        dst[513] = den;
    }
    (void)sinks;
}
__global__ void k_merge(const float* part, const float* sinks, float* out, int heads) {
    int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* p = part + (size_t(t) * heads + h) * SPLIT * 514;
    float m = sinks[h];
    for (int j = 0; j < SPLIT; ++j)
        m = fmaxf(m, p[j * 514 + 512]);
    float den = expf(sinks[h] - m), acc[4] = {};
    for (int j = 0; j < SPLIT; ++j) {
        float w = expf(p[j * 514 + 512] - m);
        den += w * p[j * 514 + 513];
        for (int k = 0; k < 4; ++k)
            acc[k] += w * p[j * 514 + d + 128 * k];
    }
    for (int k = 0; k < 4; ++k)
        out[(size_t(t) * heads + h) * 512 + d + 128 * k] = acc[k] / den;
}
#include "ds41_attn_fast.cuh"
#include "ds41_attn_mma.cuh"
#include "ds41_pick.cuh"
#include "ds41_small.cuh"
#include "ds41_pick_share.cuh"
std::atomic<bool> fast_{false}, pick_{false}, mma_{false};
} // namespace
void set_fast(bool on) { fast_.store(on, std::memory_order_release); }
bool fast() { return fast_.load(std::memory_order_acquire); }
void set_mma(bool on) { mma_.store(on, std::memory_order_release); }
bool mma() { return mma_.load(std::memory_order_acquire); }
void set_pick(bool on) { pick_.store(on, std::memory_order_release); }
void init() {
    int d = device();
    float f[64];
    for (int kind = 0; kind < 2; ++kind)
        for (int i = 0; i < 32; ++i) {
            float v = 1 / std::pow(kind ? 160000.f : 10000.f, float(2 * i) / 64);
            float ramp = std::fmin(1.f, std::fmax(0.f, float(i - 15) / 10));
            f[kind * 32 + i] = kind ? v * (1 - ramp) + v / 16 * ramp : v;
        }
    ck(cudaMemcpyToSymbol(frequencies, f, sizeof(f)));
    ck(cudaFuncSetAttribute(k_top<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    ck(cudaFuncSetAttribute(k_top<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    ck(cudaFuncSetAttribute(k_pick, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    ck(cudaFuncSetAttribute(k_pick_share, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    ck(cudaFuncSetAttribute(k_attn_tiles<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(BA_SMEM)));
    ck(cudaFuncSetAttribute(k_attn_tiles<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(BA_SMEM)));
    ck(cudaFuncSetAttribute((k_attn_tiles<true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, int(BA_SMEM)));
    ck(cudaFuncSetAttribute((k_attn_tiles<true, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, int(BA_SMEM)));
    ck(cudaFuncSetAttribute((k_attn_tiles<false, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, int(BA_SMEM)));
    ck(cudaFuncSetAttribute((k_attn_tiles<true, true, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, int(BA_SMEM)));
    ck(cudaFuncSetAttribute((k_attn_tiles<true, true, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, int(BA_SMEM)));
    initialized[d].store(true, std::memory_order_release);
}
void linear(const float* x, const float* w, float* y, int in, int out, int T, cudaStream_t s) {
    shape(T);
    need(in > 0 && out > 0, "ds41 linear geometry");
    k_linear<<<dim3((out + 127) / 128, T), 128, 0, s>>>(x, w, y, in, out);
    launched();
}
void rms(float* x, const float* w, int n, int T, float eps, cudaStream_t s) {
    shape(T);
    need(n > 0 && eps > 0, "ds41 rms geometry");
    k_rms<<<T, 256, 0, s>>>(x, w, n, eps);
    launched();
}
void rope(float* x, const Row* rows, int n, int heads, int T, bool yarn, bool inv, cudaStream_t s) {
    shape(T);
    need((n == 128 || n == 512) && heads > 0 && heads <= 64, "ds41 rope geometry");
    ready();
    k_rope<<<dim3(T, heads), 32, 0, s>>>(x, rows, n, heads, yarn, inv);
    launched();
}
void round(float* x, int n, int T, Grid g, cudaStream_t s) {
    shape(T);
    need(n > 0 && n % 32 == 0, "ds41 grid geometry");
    if (fast() && g != Grid::CompressedFP4) {
        const dim3 grid((n / 32 + 7) / 8, T);
        if (ds41::tried(ds41::TRY_GRID_CARRY)) {
            if (g == Grid::WindowFP8) k_round_fast<Grid::WindowFP8, true><<<grid, 256, 0, s>>>(x, n);
            else k_round_fast<Grid::IndexFP4, true><<<grid, 256, 0, s>>>(x, n);
        } else if (g == Grid::WindowFP8) k_round_fast<Grid::WindowFP8><<<grid, 256, 0, s>>>(x, n);
        else k_round_fast<Grid::IndexFP4><<<grid, 256, 0, s>>>(x, n);
        return launched();
    }
    k_round<<<dim3((n / 16 + 127) / 128, T), 128, 0, s>>>(x, n, g);
    launched();
}
void q_lora(const float* x, const float* a, const float* w, const float* b, float* qr, float* q, const Row* rows,
            int in, int rank, int groups, int T, bool yarn, cudaStream_t s) {
    groups_ok(groups);
    ready();
    linear(x, a, qr, in, rank, T, s);
    rms(qr, w, rank, T, 1e-20f, s);
    linear(qr, b, q, rank, groups * 4096, T, s);
    rope(q, rows, 512, groups * 8, T, yarn, false, s);
}
void window_store(float* x, const Row* rows, int slots, int T, bool yarn, cudaStream_t s) {
    shape(T);
    need(slots >= 256, "ds41 window: reserve at least 256 slots and bound lane chunk span");
    ready();
    if (fast() && ds41::tried(ds41::TRY_GRID_CARRY)) k_window_fast<true><<<T, 512, 0, s>>>(x, rows, slots, yarn);
    else if (fast()) k_window_fast<false><<<T, 512, 0, s>>>(x, rows, slots, yarn);
    else k_window<<<T, 128, 0, s>>>(x, rows, slots, yarn);
    launched();
}
void compress(const float* a, const float* g, const float* norm, float* latent, const Row* rows, int slots, int ratio,
              int T, cudaStream_t s) {
    shape(T);
    ratio_ok(ratio);
    need(slots >= 256 && (ratio == 1 || g), "ds41 compressor ring/gate");
    k_raw<<<T, 128, 0, s>>>(a, g, rows, slots, ratio);
    k_compress<<<T, 128, 0, s>>>(rows, norm, latent, slots, ratio);
    launched();
}
void compressed_store(const float* x, const Row* r, int ratio, int T, cudaStream_t s) {
    shape(T);
    ratio_ok(ratio);
    ready();
    if (fast()) k_cstore_fast<<<T, 512, 0, s>>>(x, r, ratio);
    else k_cstore<<<T, 128, 0, s>>>(x, r, ratio);
    launched();
}
void key_store(const float* x, const Row* r, int ratio, int T, cudaStream_t s) {
    shape(T);
    ratio_ok(ratio);
    ready();
    if (fast() && ds41::tried(ds41::TRY_GRID_CARRY)) k_kstore_fast<true><<<T, 128, 0, s>>>(x, r, ratio);
    else if (fast()) k_kstore_fast<false><<<T, 128, 0, s>>>(x, r, ratio);
    else k_kstore<<<T, 128, 0, s>>>(x, r, ratio);
    launched();
}
void index_scores(const float* q, const float* w, const Row* r, int ratio, const int* ids, const int* n, float* scores,
                  int stride, int T, cudaStream_t s, bool warp, bool grid) {
    shape(T);
    ratio_ok(ratio);
    need(stride > 0 && !(grid && warp), "ds41 score stride or incompatible scorer");
    if (fast())
        k_scores_fast<false><<<dim3(1 + (stride - 1) / SCORE_KEYS, T), SCORE_KEYS, 0, s>>>(q, w, r, ratio, ids, n, scores, stride);
    else if (grid)
        k_score_grid<<<dim3(stride < score_blocks ? stride : score_blocks, T), 128, 0, s>>>(q, w, r, ratio, ids, n, scores, stride);
    else if (warp)
        k_scores_warp<<<dim3(1 + (stride - 1) / score_warps, T), 32 * score_warps, 0, s>>>(q, w, r, ratio, ids, n, scores, stride);
    else
        k_scores<<<dim3(stride, T), 128, 0, s>>>(q, w, r, ratio, ids, n, scores, stride);
    launched();
}
void top(const float* scores, const int* ids, const int* n, int stride, int k, int* out, int T, cudaStream_t s, bool prefix, void* scratch) {
    shape(T);
    need(k > 0 && k <= 2048 && stride > 0, "ds41 top geometry");
    ready();
    if (pick_.load(std::memory_order_acquire)) {
        if (ids || stride <= PICK_KEYS) scratch = nullptr;
        if (scratch) {
            const int width = std::max(4096, (stride + PICK_BLOCKS - 1) / PICK_BLOCKS);
            const dim3 grid((stride + width - 1) / width, T);
            k_pick_best<<<grid, 256, 0, s>>>(scores, n, stride, width, scratch);
            k_pick_count<<<grid, 256, 0, s>>>(scores, n, stride, width, scratch);
            k_pick_keep<<<grid, 256, 0, s>>>(scores, n, stride, width, k, scratch);
        }
        k_pick<<<T, 256, PICK_KEYS * sizeof(unsigned long long), s>>>(scores, ids, n, stride, k, out, scratch);
        return launched();
    }
    if (prefix) k_top<true><<<T, 256, 65536, s>>>(scores, ids, n, stride, k, out);
    else k_top<false><<<T, 256, 65536, s>>>(scores, ids, n, stride, k, out);
    launched();
}
void candidate_scores(const float* scores, const Row* rows, float* bs, int* n, int stride, int blocks, int T,
                      cudaStream_t s) {
    shape(T);
    need(blocks > 0 && stride >= blocks * 8, "ds41 candidate score capacity");
    k_candidates<<<dim3((blocks + 127) / 128, T), 128, 0, s>>>(scores, rows, bs, n, stride, blocks);
    launched();
}
void candidate_expand(const int* blocks, const Row* r, int* ids, int* n, int T, cudaStream_t s, bool trim) {
    shape(T);
    if (trim) k_expand<true><<<T, 128, 0, s>>>(blocks, r, ids, n);
    else k_expand<false><<<T, 128, 0, s>>>(blocks, r, ids, n);
    launched();
}
void attention_many(const float* q, const float* sinks, const Row* rows, int slots, int ratio, const int* picks, float* out, int heads, int T, cudaStream_t s) {
    need(q && sinks && rows && out && slots >= 256 && ratio >= 0 && ratio <= 2 && (!ratio || picks) && heads > 0 && heads % BA_HEADS == 0 && T > 0 && T <= 4096, "ds41 attention_many");
    const dim3 grid(T, heads / BA_HEADS);
    if (ds41::tried(ds41::TRY_TILE_BY_KEY)) k_attn_tiles<false, false, false, true><<<grid, BA_THREADS, BA_SMEM, s>>>(q, rows, slots, ratio, picks, sinks, out, heads, 0);
    else k_attn_tiles<false><<<grid, BA_THREADS, BA_SMEM, s>>>(q, rows, slots, ratio, picks, sinks, out, heads, 0);
    launched();
}
void attention(const float* q, const float* sink, const Row* r, int slots, int ratio, const int* sel, float* part,
               float* out, int groups, int T, cudaStream_t s, bool tree) {
    shape(T);
    groups_ok(groups);
    need(slots >= 256 && ratio >= 0 && ratio <= 2 && (!ratio || sel), "ds41 attention storage/ratio");
    if (fast()) {
        const int w = af_window(0), splits = w + (ratio ? AF_PICKS : 0);
        if (mma_.load(std::memory_order_acquire) && groups * 8 % BA_HEADS == 0)
            k_attn_tiles<true><<<dim3(T, groups * 8 / BA_HEADS, splits), BA_THREADS, BA_SMEM, s>>>(q, r, slots, ratio, sel, nullptr, part, groups * 8, w);
        else
            k_attn_fast<<<dim3(T, groups, splits), AF_THREADS, 0, s>>>(q, r, slots, ratio, sel, part, groups * 8, 0, w);
        k_merge_fast<<<dim3(T, groups * 8), 128, 0, s>>>(part, sink, out, groups * 8, splits);
        return launched();
    }
    if (tree)
        k_attn<true><<<dim3(T, groups * 8, SPLIT), 128, 0, s>>>(q, sink, r, slots, ratio, sel, part, groups * 8, 0);
    else
        k_attn<false><<<dim3(T, groups * 8, SPLIT), 128, 0, s>>>(q, sink, r, slots, ratio, sel, part, groups * 8, 0);
    k_merge<<<dim3(T, groups * 8), 128, 0, s>>>(part, sink, out, groups * 8);
    launched();
}
// ds41 WP11 (DSpark): the window ending at each row's pos plus `ahead` ring rows after it, no compressed rows
void attention_window(const float* q, const float* sink, const Row* r, int slots, int ahead, float* part, float* out, int groups,
                      int T, cudaStream_t s) {
    shape(T);
    groups_ok(groups);
    need(ahead >= 0 && slots >= 256 && 128 + ahead <= slots, "ds41 attention_window: the window and its rows ahead in the ring");
    if (fast()) {
        const int w = af_window(ahead);
        need(w <= PARTS, "ds41 attention_window: rows ahead past the splits' room");
        k_attn_fast<<<dim3(T, groups, w), AF_THREADS, 0, s>>>(q, r, slots, 0, nullptr, part, groups * 8, ahead, w);
        k_merge_fast<<<dim3(T, groups * 8), 128, 0, s>>>(part, sink, out, groups * 8, w);
        return launched();
    }
    k_attn<false><<<dim3(T, groups * 8, SPLIT), 128, 0, s>>>(q, sink, r, slots, 0, nullptr, part, groups * 8, ahead);
    k_merge<<<dim3(T, groups * 8), 128, 0, s>>>(part, sink, out, groups * 8);
    launched();
}
void norms(const Norms& n, int slots, int T, bool yarn, float eps, cudaStream_t s) {
    shape(T);
    ready();
    need(slots >= 256 && eps > 0 && n.qr && n.qr_norm && n.qr_q && n.qr_d && n.kv && n.kv_norm && n.rows &&
             (!n.ratio || (n.ca && (n.ratio == 1 || (n.ratio == 2 && n.cg)) && n.latent_norm && n.latent_q && n.latent_d)),
         "ds41 norms: rows, norms and places");
    const dim3 grid(T, n.ratio ? 3 : 2);
    if (ds41::tried(ds41::TRY_GRID_CARRY)) k_norms_carry<<<grid, 256, 0, s>>>({n, slots, yarn, eps});
    else k_norms<<<grid, 256, 0, s>>>({n, slots, yarn, eps});
    launched();
}
void key_rows(const float* key, const float* norm, const Row* r, int ratio, int T, float eps, cudaStream_t s) {
    shape(T);
    ratio_ok(ratio);
    ready();
    if (ds41::tried(ds41::TRY_GRID_CARRY)) k_key_row<true><<<T, ID, 0, s>>>(key, norm, r, ratio, eps);
    else k_key_row<false><<<T, ID, 0, s>>>(key, norm, r, ratio, eps);
    launched();
}
void index_scores_raw(const float* q, const float* w, const Row* r, int ratio, const int* ids, const int* n, float* scores, int stride, int T, cudaStream_t s, bool made) {
    shape(T);
    ratio_ok(ratio);
    ready();
    need(stride > 0 && (!made || uintptr_t(q) % 16 == 0), "ds41 score stride");
    const dim3 grid(1 + (stride - 1) / SCORE_KEYS, T);
    if (made) k_scores_fast<true, false, true><<<grid, SCORE_KEYS, 0, s>>>(q, w, r, ratio, ids, n, scores, stride);
    else if (ds41::tried(ds41::TRY_GRID_CARRY)) k_scores_fast<true, true><<<grid, SCORE_KEYS, 0, s>>>(q, w, r, ratio, ids, n, scores, stride);
    else k_scores_fast<true><<<grid, SCORE_KEYS, 0, s>>>(q, w, r, ratio, ids, n, scores, stride);
    launched();
}
void index_query(const float* q, const Row* r, void* room, int T, cudaStream_t s) {
    static_assert(QUERY_BYTES == INDEX_QUERY_BYTES);
    shape(T);
    ready();
    need(q && r && room && uintptr_t(room) % 16 == 0, "ds41 index_query: its rows and room");
    if (ds41::tried(ds41::TRY_GRID_CARRY)) k_index_query<true><<<dim3(QUERY_BLOCKS, T), 256, 0, s>>>(q, r, static_cast<char*>(room));
    else k_index_query<false><<<dim3(QUERY_BLOCKS, T), 256, 0, s>>>(q, r, static_cast<char*>(room));
    launched();
}
static int most_run(int stride, const PickShare& p, int T, int per) {   // the longest run a card has of a list of stride elements
    need((p.count == 2 || p.count == 4) && p.card >= 0 && p.card < p.count && T <= p.rows && p.in && p.local && p.err, "ds41 shared picks: two or four cards, their words, and room for the rows");
    for (int c = 0; c < p.count; ++c) need(p.peer[c], "ds41 shared picks: a peer's words missing");
    const int unit = SHARE_UNIT / per;
    return std::max(SHARE_ALONE / per, (stride + p.count * unit - 1) / (p.count * unit) * unit);
}
void index_scores_share(const float* q, const float* w, const Row* r, int ratio, const int* ids, const int* n, float* scores, int stride, int T, const PickShare& p, cudaStream_t s, bool made) {
    shape(T);
    ratio_ok(ratio);
    ready();
    need(stride > 0 && !ids == !n && (!made || uintptr_t(q) % 16 == 0), "ds41 score stride");
    const dim3 grid((most_run(stride, p, T, 1) + SCORE_KEYS - 1) / SCORE_KEYS, T);
    if (made) k_scores_share<false, true><<<grid, SCORE_KEYS, 0, s>>>(q, w, r, ratio, ids, n, scores, stride, p);
    else if (ds41::tried(ds41::TRY_GRID_CARRY)) k_scores_share<true><<<grid, SCORE_KEYS, 0, s>>>(q, w, r, ratio, ids, n, scores, stride, p);
    else k_scores_share<false><<<grid, SCORE_KEYS, 0, s>>>(q, w, r, ratio, ids, n, scores, stride, p);
    launched();
}
void candidate_scores_share(const float* scores, const Row* r, float* bs, int* n, int stride, int blocks, int T, const PickShare& p, cudaStream_t s) {
    shape(T);
    need(blocks > 0 && stride >= blocks * 8, "ds41 candidate score capacity");
    k_candidates_share<<<dim3((most_run(blocks, p, T, 8) + 127) / 128, T), 128, 0, s>>>(scores, r, bs, n, stride, blocks, p);
    launched();
}
void top_share(const float* scores, const int* ids, const int* n, int stride, int k, int* out, int T, const PickShare& p, int set, int use, bool blocks, cudaStream_t s) {
    shape(T);
    ready();
    const int per = blocks ? 8 : 1, parts = (most_run(stride, p, T, per) + ORDER_KEYS - 1) / ORDER_KEYS;
    need(k > 0 && k % 256 == 0 && k <= PICK_SHARE_MOST && (set == 0 || set == 1) && parts <= SHARE_CHUNKS && (parts == 1 || parts * k <= PICK_SHARE_LOCAL), "ds41 shared picks: too long a list, or picks not by the 256");
    bool turns = p.in && p.err && p.turns.in && p.turns.tag;
    for (int c = 0; turns && c < p.count; ++c) turns = p.peer[c] && p.turns.peer[c];
    need(turns, "ds41 shared picks: every card's words and turns");
    k_pick_share<<<dim3(parts, T), 256, ORDER_KEYS * sizeof(unsigned), s>>>(scores, ids, n, stride, k, out, p, set, per, use);
    launched();
}
void candidate_expand_wide(const int* blocks, const Row* r, int* ids, int* n, int T, cudaStream_t s) {
    shape(T);
    k_expand_wide<<<dim3(16, T), 256, 0, s>>>(blocks, r, ids, n);
    launched();
}
void attention_rows(float* q, const float* sink, const Row* r, int slots, int ratio, const int* sel, float* part, int8_t* tq, float* td, int groups, int T, cudaStream_t s, bool lean) {
    shape(T);
    groups_ok(groups);
    ready();
    need(slots >= 256 && ratio >= 0 && ratio <= 2 && (!ratio || sel) && q && sink && r && part && tq && td, "ds41 attention_rows storage/ratio");
    const int w = af_window(0), splits = w + (ratio ? AF_PICKS : 0), heads = groups * 8;
    const dim3 blocks(T, heads / BA_HEADS, splits);
    const bool by_key = ds41::tried(ds41::TRY_TILE_BY_KEY), carry = ds41::tried(ds41::TRY_GRID_CARRY);
    if (heads % BA_HEADS == 0 && lean && by_key) k_attn_tiles<true, true, true, true><<<blocks, BA_THREADS, BA_SMEM, s>>>(q, r, slots, ratio, sel, nullptr, part, heads, w);
    else if (heads % BA_HEADS == 0 && by_key) k_attn_tiles<true, true, false, true><<<blocks, BA_THREADS, BA_SMEM, s>>>(q, r, slots, ratio, sel, nullptr, part, heads, w);
    else if (heads % BA_HEADS == 0 && lean) k_attn_tiles<true, true, true><<<blocks, BA_THREADS, BA_SMEM, s>>>(q, r, slots, ratio, sel, nullptr, part, heads, w);
    else if (heads % BA_HEADS == 0) k_attn_tiles<true, true><<<blocks, BA_THREADS, BA_SMEM, s>>>(q, r, slots, ratio, sel, nullptr, part, heads, w);
    else {   // an odd group of eight heads: the tiles take sixteen
        rope(q, r, HD, heads, T, ratio != 0, false, s);
        k_attn_fast<<<dim3(T, groups, splits), AF_THREADS, 0, s>>>(q, r, slots, ratio, sel, part, heads, 0, w);
    }
    if (carry && lean) k_attn_out<true, true><<<dim3(T, heads), HD, 0, s>>>(part, sink, r, heads, splits, ratio != 0, tq, td);
    else if (carry) k_attn_out<false, true><<<dim3(T, heads), HD, 0, s>>>(part, sink, r, heads, splits, ratio != 0, tq, td);
    else if (lean) k_attn_out<true><<<dim3(T, heads), HD, 0, s>>>(part, sink, r, heads, splits, ratio != 0, tq, td);
    else k_attn_out<false><<<dim3(T, heads), HD, 0, s>>>(part, sink, r, heads, splits, ratio != 0, tq, td);
    launched();
}
void output_input(float* out, const Row* r, int groups, int T, bool yarn, cudaStream_t s) {
    groups_ok(groups);
    if (fast()) {
        shape(T);
        ready();
        if (ds41::tried(ds41::TRY_GRID_CARRY)) k_output_fast<true><<<dim3(T, groups * 8), 512, 0, s>>>(out, r, groups * 8, yarn);
        else k_output_fast<false><<<dim3(T, groups * 8), 512, 0, s>>>(out, r, groups * 8, yarn);
        return launched();
    }
    rope(out, r, 512, groups * 8, T, yarn, true, s);
    round(out, groups * 4096, T, Grid::WindowFP8, s);
}
} // namespace fnx::ds41_attn
