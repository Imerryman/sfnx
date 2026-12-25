// ds41_bulk_kernels.hpp's kernels and launchers. The experts' products are moe_mma.cuh's (the prompt path of the other models), with
// tiles for the two places DeepSeek's MXFP4 comes from: the planes in VRAM and the CPU arena's packed groups.
#include "ds41_bulk_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "ggml.h"
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include "pf_common.cuh"
#include "xs_units.hpp"

namespace fnx {
namespace {
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + __expf(-x)); }
#include "moe_w.cuh"
}  // namespace
#include "moe_mma.cuh"
namespace {

constexpr int T_MX_PLANES = 1000, T_MX_PACKED_ROWS = 1001, T_MX_PACKED_COLS = 1002;

#include "mx_half.cuh"
// ggml's E8M0 times a half, for the doubled codes; 0 gives 0, as the windows' kernels have it
__device__ __forceinline__ __half2 mx_scale(unsigned e) { return __float2half2_rn(__uint_as_float(e << 23) * 0.5f); }

// value i of a block in nibble i, a block's codes 16-byte aligned, every row's scales after all the codes
template <> struct MmTile<T_MX_PLANES> {
    uint4 c;
    unsigned e;
    bool live, item;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int kc) {
        const int u = threadIdx.x % MM_TPR, row = row0 + threadIdx.x / MM_TPR;
        item = u * 32 < kc;
        live = item && row < nrows;
        if (!live) return;
        const size_t b = (size_t) row * (row_a / 16) + k0 / 32 + u;
        c = reinterpret_cast<const uint4*>(we)[b];
        e = reinterpret_cast<const uint8_t*>(we)[(size_t) nrows * row_a + b];
    }
    __device__ __forceinline__ void put(int, int, __half* sw) const {
        if (!item) return;
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        __half2 h[16];
        if (live) {
            const __half2 d = mx_scale(e);
            const unsigned x[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) mx_put4(x[w], d, h + 4 * w), mx_put4(x[w] >> 16, d, h + 4 * w + 2);
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) h[i] = __float2half2_rn(0.f);
        }
        mm_store8(sw + r * MM_LD + u * 32, h);
        mm_store8(sw + r * MM_LD + u * 32 + 16, h + 8);
    }
};
// The arena's group (NumaArena's pack_mx8): eight rows' blocks of the same 32 columns, 136 bytes: their eight scales, then their codes,
// rows r and r + 4 in the halves of 32 bytes. A block's byte i holds value i in its low half and value i + 16 in its high half.
struct MxPacked {
    uint2 q[2];
    unsigned e;
    bool live, item;
    // group: this thread's, its rows' first being a multiple of eight
    __device__ __forceinline__ void load(const uint8_t* group, int row) {
        const uint2* p = reinterpret_cast<const uint2*>(group + 8 + (row & 3) * 32 + (row >> 2 & 1) * 16);
        q[0] = p[0], q[1] = p[1];
        e = group[row & 7];
    }
    static __device__ __forceinline__ unsigned nibbles(unsigned x) {   // the low half of each byte, side by side
        x &= 0x0f0f0f0fu;
        x = (x | x >> 4) & 0x00ff00ffu;
        return (x | x >> 8) & 0xffffu;
    }
    __device__ __forceinline__ void put(int, int, __half* sw) const {
        if (!item) return;
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        __half2 lo[8], hi[8];
        if (live) {
            const __half2 d = mx_scale(e);
            const unsigned x[4] = {q[0].x, q[0].y, q[1].x, q[1].y};
#pragma unroll
            for (int w = 0; w < 4; ++w) mx_put4(nibbles(x[w]), d, lo + 2 * w), mx_put4(nibbles(x[w] >> 4), d, hi + 2 * w);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) lo[i] = hi[i] = __float2half2_rn(0.f);
        }
        mm_store8(sw + r * MM_LD + u * 32, lo);
        mm_store8(sw + r * MM_LD + u * 32 + 16, hi);
    }
};
constexpr size_t MX_GROUP = 8 * 17;
template <> struct MmTile<T_MX_PACKED_ROWS> : MxPacked {   // eight rows' groups side by side along the columns
    __device__ __forceinline__ void fetch(const char* we, size_t, int nrows, int row0, int k0, int kc) {
        const int u = threadIdx.x % MM_TPR, row = row0 + threadIdx.x / MM_TPR;
        item = u * 32 < kc;
        live = item && row < nrows;
        if (live) load(reinterpret_cast<const uint8_t*>(we) + ((size_t) (row / 8) * (N / 32) + k0 / 32 + u) * MX_GROUP, row);
    }
};
template <> struct MmTile<T_MX_PACKED_COLS> : MxPacked {   // all of the rows for one block of columns, then the next
    __device__ __forceinline__ void fetch(const char* we, size_t, int nrows, int row0, int k0, int kc) {
        const int u = threadIdx.x % MM_TPR, row = row0 + threadIdx.x / MM_TPR;
        item = u * 32 < kc;
        live = item && row < nrows;
        if (live) load(reinterpret_cast<const uint8_t*>(we) + ((size_t) (k0 / 32 + u) * (nrows / 8) + row / 8) * MX_GROUP, row);
    }
};

#include "ds41_moe_short.cuh"

__device__ __forceinline__ bool past_f16(float v) { return !(fabsf(v) <= 65504.f); }
__global__ void k_to_f16(const float* __restrict__ x, int xs, int n, size_t all, __half* __restrict__ y, unsigned* err) {
    bool bad = false;
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < all; e += (size_t) gridDim.x * blockDim.x) {
        const float v = xs == n ? x[e] : x[e / n * xs + e % n];
        bad |= past_f16(v);
        y[e] = __float2half_rn(v);
    }
    if (bad) atomicOr(err, 2u);
}
__global__ void k_swiglu(const float* __restrict__ gu, int ffs, size_t all, const float* __restrict__ pw, float lim, __half* __restrict__ h) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < all; e += (size_t) gridDim.x * blockDim.x) {
        const size_t p = e / ffs;
        const float* g = gu + p * 2 * ffs + e % ffs;
        const float gv = fminf(g[0], lim), uv = fminf(fmaxf(g[ffs], -lim), lim);
        const float s = gv / (1.0f + expf(-gv));
        h[e] = __float2half_rn(s * uv * (pw ? pw[p] : 1.f));
    }
}
__global__ void k_add_items(float* __restrict__ bo, const float* __restrict__ part, const int* __restrict__ row, const int* __restrict__ at,
                            const int* __restrict__ item) {
    const int i = blockIdx.x, a = at[i], b = at[i + 1];
    float* dst = bo + (size_t) row[i] * N;
    for (int e = threadIdx.x; e < N; e += blockDim.x) {
        float v = dst[e];
        for (int k = a; k < b; ++k) v += part[(size_t) item[k] * N + e];
        dst[e] = v;
    }
}
__global__ void k_add(float* dst, const float* a, const float* b, size_t n) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) dst[e] = a[e] + b[e];
}
// y = a + b as fp16; b16, b32: either, or null
__global__ void k_add_f16(__half* __restrict__ y, const float* __restrict__ a, const __half* __restrict__ b, size_t n, unsigned* err) {
    bool bad = false;
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) {
        const float v = b ? a[e] + __half2float(b[e]) : a[e];
        bad |= past_f16(v);
        y[e] = __float2half_rn(v);
    }
    if (bad) atomicOr(err, 2u);
}
__global__ void k_add_to(float* __restrict__ dst, const float* __restrict__ a, const __half* __restrict__ b, size_t n) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) dst[e] = a[e] + __half2float(b[e]);
}
__global__ void k_add_rows(float* __restrict__ dst, const float* __restrict__ src, const unsigned char* __restrict__ on) {
    const int t = blockIdx.x;
    if (!on[t]) return;
    for (int e = threadIdx.x; e < N; e += blockDim.x) dst[(size_t) t * N + e] += src[(size_t) t * N + e];
}
__global__ void k_add_rows_once(float* __restrict__ dst, ds41::bulk::CpuRows from) {
    dst += (size_t) blockIdx.x * N;
    for (int i = 0; i < from.pieces; ++i) {
        const size_t row = (size_t) i * from.apart + blockIdx.x;
        if (!from.on[row]) continue;
        for (int q = 0; q < from.parts; ++q) {
            const float* __restrict__ src = from.out[q] + row * N;
            for (int e = threadIdx.x; e < N; e += blockDim.x) dst[e] += src[e];
        }
    }
}
// A block for a fifth of a row, a thread for four values: the sum is made in registers, in the order of the pieces and their parts, and written once. A read across the bus takes as long as hundreds of others:
// those of two pieces and both parts are on their way before the first is waited for
__device__ __forceinline__ void add4(float4& v, const float4& a) { v.x += a.x, v.y += a.y, v.z += a.z, v.w += a.w; }
template <int PARTS> __global__ void k_add_row_list(float4* __restrict__ dst, ds41::bulk::CpuRows from, const CpuRow* __restrict__ rows) {
    constexpr size_t W = N / 4;
    static_assert(N % 1024 == 0 && sizeof(CpuRow) == 16);
    const CpuRow r = rows[blockIdx.y];
    const size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x;
    const float4* const a = reinterpret_cast<const float4*>(from.out[0]) + e;
    const float4* const b = PARTS > 1 ? reinterpret_cast<const float4*>(from.out[1]) + e : nullptr;
    float4* const to = dst + (size_t) r.row * W + e;
    float4 v = *to;
    int i = 0;
    for (; i + 1 < r.count; i += 2) {
        const size_t p = r.at[i] * W, q = r.at[i + 1] * W;
        const float4 a0 = a[p], b0 = PARTS > 1 ? b[p] : float4{}, a1 = a[q], b1 = PARTS > 1 ? b[q] : float4{};
        add4(v, a0);
        if (PARTS > 1) add4(v, b0);
        add4(v, a1);
        if (PARTS > 1) add4(v, b1);
    }
    if (i < r.count) {
        const size_t p = r.at[i] * W;
        const float4 a0 = a[p], b0 = PARTS > 1 ? b[p] : float4{};
        add4(v, a0);
        if (PARTS > 1) add4(v, b0);
    }
    *to = v;
}
__global__ void k_fetch(unsigned* __restrict__ dst, const char* __restrict__ host, size_t words, int rows, size_t apart) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < words * rows; e += (size_t) gridDim.x * blockDim.x)
        dst[e] = reinterpret_cast<const unsigned*>(host + e / words * apart)[e % words];
}
__global__ void k_rows_of(ds41_attn::Row* out, int* visible, ds41::bulk::LaneAt at, int pos0, int ratio, int T) {
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < T; t += gridDim.x * blockDim.x) {
        ds41_attn::Row r;
        r.pos = pos0 + t, r.ring = at.ring, r.raw_a = at.raw_a, r.raw_g = at.raw_g, r.compressed = at.pages, r.keys = at.keys;
        out[t] = r;
        if (ratio) visible[t] = (pos0 + t + 1) / ratio;
    }
}
// (records of whole words)
__global__ void k_ring_move(const unsigned* __restrict__ src, int from, unsigned* __restrict__ dst, int to, int pos0, size_t words, int n) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < words * n; e += (size_t) gridDim.x * blockDim.x) {
        const int p = pos0 + (int) (e / words);
        dst[(size_t) (p % to) * words + e % words] = src[(size_t) (p % from) * words + e % words];
    }
}

__global__ void k_records(char* packed, ds41_attn::Compressed* const* pages, ds41_attn::IndexKey* const* keys, int pos0, int ratio, bool unpack) {
    constexpr int A = sizeof(ds41_attn::Compressed) / 4, B = sizeof(ds41_attn::IndexKey) / 4;
    static_assert(sizeof(ds41_attn::Compressed) % 4 == 0 && sizeof(ds41_attn::IndexKey) % 4 == 0, "records of whole words");
    const int pos = pos0 + blockIdx.x, i = threadIdx.x;
    if ((pos + 1) % ratio || i >= A + B) return;
    const int j = pos / ratio;
    unsigned* at = i < A ? reinterpret_cast<unsigned*>(pages[j / ds41_attn::PAGE] + j % ds41_attn::PAGE) + i
                         : reinterpret_cast<unsigned*>(keys[j / ds41_attn::PAGE] + j % ds41_attn::PAGE) + i - A;
    unsigned* p = reinterpret_cast<unsigned*>(packed) + (size_t) blockIdx.x * (A + B) + i;
    if (unpack) *at = *p;
    else *p = *at;
}
__global__ void k_scale(float* x, size_t n, float by) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) x[e] *= by;
}

void done(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ds41 bulk ") + what + ": " + cudaGetErrorString(e));
}
void need(bool ok, const char* what) {
    if (!ok) throw std::logic_error(std::string("ds41 bulk ") + what + ": its arguments");
}
unsigned blocks_for(size_t n, int threads) { return (unsigned) std::min<size_t>(4096, std::max<size_t>(1, (n + threads - 1) / threads)); }

template <int TYPE>
void mma_launch(const MoeW& w, const BigJob* jobs, const int* njobs_dev, int njobs, const __half* x, float* out, cudaStream_t s) {
    constexpr size_t sm = mm_smem<MM_BM>();
    k_moe_mma<TYPE, MM_BM><<<dim3((w.nrows + MM_BM - 1) / MM_BM, njobs), MM_THREADS, sm, s>>>(w, jobs, njobs_dev, x, w.ncols, out);
}
// Four blocks an SM, by the shared memory that a launch asks for. A block goes along 64 rows of a matrix that lie up to 2,560 bytes apart, and k_moe_short needs so few registers that nine would fit: they
// read by turns from twice as many places, and the memory gives less for it (60 jobs' gate and up, 32 bytes a row and step: 851 us with two blocks, 1,007 with four, 1,535 with eight). Whole lines at
// once, STEPS 4, make four blocks the best: 586 (2026-12-24)
constexpr int SHORT_BLOCKS = 4;
template <int TYPE>
void short_launch(const MoeW& w, const BigJob* jobs, int njobs, int tiles, const __half* x, float* out, cudaStream_t s) {
    constexpr size_t room = 96 * 1024 / SHORT_BLOCKS - 1024;
    static_assert(short_smem<2>() <= room && room % 16 == 0);
    const dim3 grid((w.nrows + MM_BM - 1) / MM_BM, njobs);
    if (tiles == 1) k_moe_short<TYPE, 1, 4><<<grid, MM_THREADS, room, s>>>(w, jobs, x, w.ncols, out);
    else k_moe_short<TYPE, 2, 4><<<grid, MM_THREADS, room, s>>>(w, jobs, x, w.ncols, out);
}
}  // namespace

namespace ds41::bulk {

void to_f16(const float* x, int xs, int n, int T, uint16_t* y, unsigned* err, cudaStream_t st) {
    need(x && y && err && n > 0 && xs >= n && T > 0, "to_f16");
    k_to_f16<<<blocks_for((size_t) T * n, 256), 256, 0, st>>>(x, xs, n, (size_t) T * n, reinterpret_cast<__half*>(y), err);
    done("to_f16");
}

void q8_f16(const Q8S& w, int cols, int row0, int rows, uint16_t* out, cudaStream_t st) {
    need(w.q && w.d && cols > 0 && cols % 32 == 0 && row0 >= 0 && rows > 0 && out, "q8_f16");
    const size_t n = (size_t) rows * cols, at = (size_t) row0 * cols;
    k_q8s_f16<<<blocks_for(n, 256), 256, 0, st>>>(w.q + at, w.d + at / 32, n, reinterpret_cast<__half*>(out));
    done("q8_f16");
}

void gemm(cublasHandle_t h, const uint16_t* W, int rows, int cols, const uint16_t* x, int xs, int T, float* out, int os) {
    need(h && W && x && out && rows > 0 && cols > 0 && xs >= cols && os >= rows && T > 0, "gemm");
    const float one = 1.0f, zero = 0.0f;
    const cublasStatus_t s = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, T, cols, &one, W, CUDA_R_16F, cols, x, CUDA_R_16F, xs, &zero, out, CUDA_R_32F, os,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("ds41 bulk gemm: cublas " + std::to_string((int) s));
}

void gemm_f32(cublasHandle_t h, const float* W, int rows, int cols, const float* x, int T, float* out) {
    need(h && W && x && out && rows > 0 && cols > 0 && T > 0, "gemm_f32");
    const float one = 1.0f, zero = 0.0f;
    const cublasStatus_t s = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, T, cols, &one, W, cols, x, cols, &zero, out, rows);
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("ds41 bulk sgemm: cublas " + std::to_string((int) s));
}

void experts(const Experts& w, const BigJob* jobs, const int* njobs_dev, int njobs, const uint16_t* x, float* out, cudaStream_t st) {
    need((w.base || w.ep) && w.rows > 0 && w.rows % 8 == 0 && w.cols > 0 && w.cols % 32 == 0 && jobs && njobs_dev && njobs > 0 && x && out, "experts");
    const size_t row = (size_t) w.cols / 32 * (w.form == ExpertForm::PLANES ? 16 : 17);
    const MoeW m{(const char*) w.base, w.stride, row, w.rows, w.cols, w.ep};
    const __half* xh = reinterpret_cast<const __half*>(x);
    switch (w.form) {
        case ExpertForm::PLANES: mma_launch<T_MX_PLANES>(m, jobs, njobs_dev, njobs, xh, out, st); break;
        case ExpertForm::BLOCKS: mma_launch<T_MXFP4>(m, jobs, njobs_dev, njobs, xh, out, st); break;
        case ExpertForm::PACKED_ROWS:
            need(w.cols == N, "experts (packed rows)");
            mma_launch<T_MX_PACKED_ROWS>(m, jobs, njobs_dev, njobs, xh, out, st);
            break;
        case ExpertForm::PACKED_COLS: mma_launch<T_MX_PACKED_COLS>(m, jobs, njobs_dev, njobs, xh, out, st); break;
    }
    done("experts");
}

void experts_short(const Experts& w, const BigJob* jobs, int njobs, int tiles, const uint16_t* x, float* out, cudaStream_t st) {
    need((w.base || w.ep) && w.rows > 0 && w.rows % 8 == 0 && w.cols > 0 && w.cols % 32 == 0 && jobs && njobs > 0 && (tiles == 1 || tiles == 2) && x && out && w.form != ExpertForm::BLOCKS, "experts_short");
    const MoeW m{(const char*) w.base, w.stride, (size_t) w.cols / 32 * (w.form == ExpertForm::PLANES ? 16 : 17), w.rows, w.cols, w.ep};
    const __half* xh = reinterpret_cast<const __half*>(x);
    if (w.form == ExpertForm::PLANES) short_launch<T_MX_PLANES>(m, jobs, njobs, tiles, xh, out, st);
    else if (w.form == ExpertForm::PACKED_ROWS) need(w.cols == N, "experts_short (packed rows)"), short_launch<T_MX_PACKED_ROWS>(m, jobs, njobs, tiles, xh, out, st);
    else short_launch<T_MX_PACKED_COLS>(m, jobs, njobs, tiles, xh, out, st);
    done("experts_short");
}

void swiglu(const float* gu, int ffs, int P, const float* pw, float lim, uint16_t* h, cudaStream_t st) {
    need(gu && ffs > 0 && P > 0 && h, "swiglu");
    const size_t n = (size_t) P * ffs;
    k_swiglu<<<blocks_for(n, 256), 256, 0, st>>>(gu, ffs, n, pw, lim, reinterpret_cast<__half*>(h));
    done("swiglu");
}

void add_items(float* bo, const float* part, const int* row, const int* at, const int* item, int n, cudaStream_t st) {
    need(bo && part && row && at && item && n > 0, "add_items");
    k_add_items<<<n, 256, 0, st>>>(bo, part, row, at, item);
    done("add_items");
}

void add(float* dst, const float* a, const float* b, size_t n, cudaStream_t st) {
    need(dst && a && b && n, "add");
    k_add<<<blocks_for(n, 256), 256, 0, st>>>(dst, a, b, n);
    done("add");
}

void add_f16(uint16_t* y, const float* a, const uint16_t* b, size_t n, unsigned* err, cudaStream_t st) {
    need(y && a && err && n > 0, "add_f16");
    k_add_f16<<<blocks_for(n, 256), 256, 0, st>>>((__half*) y, a, (const __half*) b, n, err);
    done("add_f16");
}
void add_to(float* dst, const float* a, const uint16_t* b, size_t n, cudaStream_t st) {
    need(dst && a && b && n > 0, "add_to");
    k_add_to<<<blocks_for(n, 256), 256, 0, st>>>(dst, a, (const __half*) b, n);
    done("add_to");
}

void add_rows(float* dst, const float* src, const unsigned char* on, int T, cudaStream_t st) {
    need(dst && src && on && T > 0, "add_rows");
    k_add_rows<<<T, 256, 0, st>>>(dst, src, on);
    done("add_rows");
}
void add_rows(float* dst, const CpuRows& from, int T, cudaStream_t st) {
    need(dst && from.on && T > 0 && from.parts > 0 && from.parts <= CpuRows::PARTS && from.pieces > 0 && (from.pieces == 1 || from.apart >= T), "add_rows");
    for (int q = 0; q < from.parts; ++q) need(from.out[q], "add_rows: a part");
    k_add_rows_once<<<T, 256, 0, st>>>(dst, from);
    done("add_rows");
}
void add_row_list(float* dst, const CpuRows& from, const CpuRow* rows, int n, cudaStream_t st) {
    need(dst && rows && n > 0 && n < 65536 && (from.parts == 1 || from.parts == 2), "add_row_list");
    for (int q = 0; q < from.parts; ++q) need(from.out[q] && reinterpret_cast<uintptr_t>(from.out[q]) % 16 == 0, "add_row_list: a part");
    const dim3 grid(N / 1024, unsigned(n));
    if (from.parts == 1) k_add_row_list<1><<<grid, 256, 0, st>>>(reinterpret_cast<float4*>(dst), from, rows);
    else k_add_row_list<2><<<grid, 256, 0, st>>>(reinterpret_cast<float4*>(dst), from, rows);
    done("add_row_list");
}

void fetch(void* dst, const void* host, size_t bytes, cudaStream_t st, int rows, size_t apart) {
    need(dst && host && bytes && bytes % 4 == 0 && rows > 0 && apart % 4 == 0 && (rows == 1 || apart >= bytes), "fetch");
    k_fetch<<<blocks_for(bytes / 4 * size_t(rows), 512), 512, 0, st>>>((unsigned*) dst, (const char*) host, bytes / 4, rows, apart);
    done("fetch");
}

void rows_of(ds41_attn::Row* out, int* visible, const LaneAt& at, int pos0, int ratio, int T, cudaStream_t st) {
    need(out && T > 0 && pos0 >= 0 && (!ratio || visible), "rows_of");
    k_rows_of<<<blocks_for(T, 128), 128, 0, st>>>(out, visible, at, pos0, ratio, T);
    done("rows_of");
}

void ring_move(const void* src, int from, void* dst, int to, int pos0, int n, int bytes, cudaStream_t st) {
    need(src && dst && from > 0 && to > 0 && pos0 >= 0 && n > 0 && n <= from && n <= to && bytes > 0 && bytes % 4 == 0, "ring_move");
    k_ring_move<<<blocks_for((size_t) n * bytes / 4, 256), 256, 0, st>>>((const unsigned*) src, from, (unsigned*) dst, to, pos0, (size_t) bytes / 4, n);
    done("ring_move");
}

void records(char* packed, ds41_attn::Compressed* const* pages, ds41_attn::IndexKey* const* keys, int pos0, int ratio, int T, bool unpack, cudaStream_t st) {
    need(packed && pages && keys && pos0 >= 0 && ratio > 0 && T > 0, "records");
    k_records<<<T, 128, 0, st>>>(packed, pages, keys, pos0, ratio, unpack);
    done("records");
}

void scale(float* x, size_t n, float by, cudaStream_t st) {
    need(x && n, "scale");
    k_scale<<<blocks_for(n, 256), 256, 0, st>>>(x, n, by);
    done("scale");
}

}  // namespace ds41::bulk
}  // namespace fnx
