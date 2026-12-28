// A warp reads the four T2.5 streams of eight weight rows (src/vtq_units.hpp).
// Included inside the VTQ kernels' anonymous namespace.
constexpr unsigned VTQ_WARP = 0xffffffffu;
constexpr int VTQ_THREADS = 256, VTQ_PASS = 2, VTQ_KU = N / 32;

struct VtqBook {
    unsigned wide0, wide1, narrow;
};
struct VtqBooks {
    VtqBook bank[8];
};
constexpr unsigned vtq_book_word(int bank, int first, bool wide) {
    unsigned w = 0;
    for (int i = 0; i < 4; ++i)
        w |= (unsigned(vtq::code(bank, first + i, wide)) & 255u) << (8 * i);
    return w;
}
constexpr VtqBooks vtq_books() {
    VtqBooks books{};
    for (int bank = 0; bank < 8; ++bank)
        books.bank[bank] = {vtq_book_word(bank, 0, true), vtq_book_word(bank, 4, true), vtq_book_word(bank, 0, false)};
    return books;
}
__device__ constexpr VtqBooks VTQ_BOOKS = vtq_books();

struct VtqStream {
    uint2 base;
    unsigned high;
    uint16_t scale;
};
__device__ __forceinline__ VtqStream vtq_load(const uint8_t* tile, int stream, int row) {
    return {__ldg(reinterpret_cast<const uint2*>(tile + vtq::base_offset(stream, row))),
            __ldg(reinterpret_cast<const uint16_t*>(tile + vtq::high_offset(stream, row))),
            __ldg(reinterpret_cast<const uint16_t*>(tile + 2 * row))};
}
__device__ __forceinline__ uint2 vtq_step(unsigned word, unsigned high, int& state, const VtqBook* books) {
    const VtqBook book = books[2 * state + (word & 1)];
    state = (word >> 1 & 1u) | (word >> 2 & 2u);
    const unsigned wide = (word >> 1 & 3u) | (word << 1 & 0x30u) | (word << 3 & 0x300u) | (word << 5 & 0x3000u);
    const unsigned high_bits = (high << 2 & 4u) | (high << 5 & 0x40u) | (high << 8 & 0x400u) | (high << 11 & 0x4000u);
    const unsigned last = (word >> 14 & 2u) | (__popc(word & 0x2aaau) & 1u);
    const unsigned narrow = (word >> 9 & 3u) | (word >> 7 & 0x30u) | (word >> 5 & 0x300u) | (last << 12);
    return make_uint2(__byte_perm(book.wide0, book.wide1, wide | high_bits), __byte_perm(book.narrow, book.narrow, narrow));
}
template <int STEP>
__device__ __forceinline__ uint2 vtq_step(const VtqStream& src, int& state, const VtqBook* books) {
    const unsigned word = (STEP < 2 ? src.base.x : src.base.y) >> (16 * (STEP % 2));
    return vtq_step(word, src.high >> (4 * STEP), state, books);
}

// One activation unit, independently of its partner's q8 scale. H32's signed
// int16 results split into two signed bytes, v = low + 256 * high.
struct VtqAct {
    uint2 q[8];
    float scale;
};
__device__ __forceinline__ void vtq_transform(VtqAct& out, const int8_t* q, float d, int global_unit) {
    const int lane = threadIdx.x & 31;
    int v = q[lane];
    if (vtq::negative(global_unit * 32 + lane)) v = -v;
#pragma unroll
    for (int bit = 1; bit < 32; bit *= 2) {
        const int other = __shfl_xor_sync(VTQ_WARP, v, bit);
        v = other + ((lane & bit) ? -v : v);
    }
    const unsigned bytes = (unsigned(v) & 255u) | (unsigned((v + 128) >> 8) << 8 & 0xff00u);
    const unsigned b1 = __shfl_xor_sync(VTQ_WARP, bytes, 1);
    const unsigned b2 = __shfl_xor_sync(VTQ_WARP, bytes, 2);
    const unsigned b3 = __shfl_xor_sync(VTQ_WARP, bytes, 3);
    if ((lane & 3) == 0) {
        const unsigned x = __byte_perm(bytes, b1, 0x5410), y = __byte_perm(b2, b3, 0x5410);
        out.q[lane / 4] = make_uint2(__byte_perm(x, y, 0x6420), __byte_perm(x, y, 0x7531));
        if (lane == 0) out.scale = d;
    }
}

struct VtqWeights {
    uint2 q[4];
    float scale;
};
__device__ __forceinline__ VtqWeights vtq_unpack(const VtqStream& src, const VtqBook* books) {
    int state = 0;
    const uint2 a = vtq_step<0>(src, state, books);
    const uint2 b = vtq_step<1>(src, state, books);
    const uint2 c = vtq_step<2>(src, state, books);
    const uint2 d = vtq_step<3>(src, state, books);
    return {{a, b, c, d}, vtq::unit_scale(src.scale)};
}

// Expand four adjacent two-bit selectors to one per nibble. The next
// trellis state is carried in the base word, so each step can take its
// incoming state directly from the preceding word.
__device__ __forceinline__ unsigned vtq_spread_selectors(unsigned v) {
    v = (v | v << 4) & 0x0f0fu;
    return (v | v << 2) & 0x3333u;
}

template <int STEP>
__device__ __forceinline__ uint2 vtq_fast_step(const VtqStream& s, const VtqBook* books) {
    const unsigned base = STEP < 2 ? s.base.x : s.base.y;
    const unsigned word = base >> (16 * (STEP % 2));
    const unsigned prev = STEP == 0 ? 0 : STEP == 2 ? s.base.x >> 16 : base;
    const unsigned bank = (word & 1u) | (prev & 2u) | (prev >> 1 & 4u);
    const VtqBook book = books[bank];
    unsigned hi = s.high >> (4 * STEP) & 15u;
    hi = (hi | hi << 6) & 0x0303u;
    hi = (hi | hi << 3) & 0x1111u;
    const unsigned wide = vtq_spread_selectors(word >> 1 & 255u) | hi << 2;
    const unsigned last = (word >> 14 & 2u) | (__popc(word & 0x2aaau) & 1u);
    const unsigned narrow = vtq_spread_selectors((word >> 9 & 63u) | last << 6);
    return make_uint2(__byte_perm(book.wide0, book.wide1, wide), __byte_perm(book.narrow, book.narrow, narrow));
}

__device__ __forceinline__ VtqWeights vtq_unpack_fast(const VtqStream& s, const VtqBook* books) {
    return {{vtq_fast_step<0>(s, books), vtq_fast_step<1>(s, books),
             vtq_fast_step<2>(s, books), vtq_fast_step<3>(s, books)}, vtq::unit_scale(s.scale)};
}

template <int HALF>
__device__ __forceinline__ float vtq_term(const VtqWeights& w, const VtqAct& a, int stream, bool upper, float acc) {
    const int at = (stream & 1) * 4;
    int lo = 0, hi = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint2 word = w.q[HALF * 2 + k / 2], x = a.q[at + k];
        const int ww = int(k % 2 ? word.y : word.x);
        lo = __dp4a(ww, int(x.x), lo);
        hi = __dp4a(ww, int(x.y), hi);
    }
    int sum = lo + 256 * hi;
    if (upper && stream >= 2) sum = -sum;
    sum += __shfl_xor_sync(VTQ_WARP, sum, 8);
    sum += __shfl_xor_sync(VTQ_WARP, sum, 16);
    return fmaf(float(sum), w.scale * a.scale, acc);
}

struct VtqArgs {
    MxExperts w;
    int fb0, ffs;
    const Job* jobs;
    const int* njobs;
    const int8_t* x;
    const float* xd;
    const float* pw;
    float lim;
    float* gu;
    int8_t* h;
    float* hd;
    float* out;
    int os;
};

__device__ __forceinline__ const uint8_t* vtq_expert(const MxExperts& w, int e) {
    return reinterpret_cast<const uint8_t*>(w.ep ? w.ep[e] : static_cast<const char*>(w.p) + size_t(e) * w.stride);
}

template <bool DOWN>
__device__ __forceinline__ const uint8_t* vtq_tile(const uint8_t* weights, int band, int block) {
    return weights + (DOWN ? vtq::dn_tile(block, band, N) : vtq::gu_tile(band, block, N));
}

template <bool DOWN>
__global__ void __launch_bounds__(VTQ_THREADS, 2) k_vtq_window(VtqArgs a) {
    const int ji = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    if (ji >= *a.njobs) return;
    const Job& job = a.jobs[ji];
    const uint8_t* weights = vtq_expert(a.w, job.w);
    if (!weights) return;

    const int nu = DOWN ? a.ffs / 32 : VTQ_KU;
    const int first = DOWN ? a.fb0 : 0;
    const int b0 = vtq::dn_first(first), blocks = vtq::dn_count(first, first + nu);
    const int band = int(blockIdx.x) * (DOWN ? 8 : 4) + (DOWN ? warp : warp % 4) + (!DOWN && warp >= 4 ? a.ffs / 8 : 0);
    const int stream = lane / 8, row = lane % 8;
    const auto load = [&](int b) { return vtq_load(vtq_tile<DOWN>(weights, band, b), stream, row); };
    __shared__ VtqBook books[8];
    __shared__ float gu[DOWN ? 1 : 64 * VTQ_PASS];
    extern __shared__ VtqAct acts[];
    if (tid < 8) books[tid] = VTQ_BOOKS.bank[tid];
    const VtqStream initial = load(0);
#pragma unroll 1
    for (int j0 = 0; j0 < job.n; j0 += VTQ_PASS) {
        const int count = min(VTQ_PASS, job.n - j0);
        for (int i = warp; i < count * nu; i += VTQ_THREADS / 32) {
            const int j = i / nu, u = i % nu;
            const size_t src = DOWN ? job.out[j0 + j] : job.y[j0 + j];
            const size_t at = src * nu + u;
            vtq_transform(acts[i], (DOWN ? a.h : a.x) + at * 32, (DOWN ? a.hd : a.xd)[at], first + u);
        }
        __syncthreads();
        float acc[VTQ_PASS] = {};
        VtqStream next = initial;
#pragma unroll 1
        for (int b = 0; b < blocks; ++b) {
            const VtqStream now = next;
            if (b + 1 < blocks) next = load(b + 1);
            __syncwarp();
            const VtqWeights w = vtq_unpack(now, books);
            const int u = (b0 + b) * vtq::FF_PER_BLOCK - first;
#pragma unroll
            for (int j = 0; j < VTQ_PASS; ++j) {
                if (j >= count) break;
                const VtqAct* x = acts + j * nu;
                if (!DOWN || (u >= 0 && u < nu)) acc[j] = vtq_term<0>(w, x[u], stream, false, acc[j]);
                if (!DOWN || (u + 1 >= 0 && u + 1 < nu)) acc[j] = vtq_term<0>(w, x[u + 1], stream, true, acc[j]);
                if (!DOWN || (u + 2 >= 0 && u + 2 < nu)) acc[j] = vtq_term<1>(w, x[u + 2], stream, false, acc[j]);
                if (!DOWN || (u + 3 >= 0 && u + 3 < nu)) acc[j] = vtq_term<1>(w, x[u + 3], stream, true, acc[j]);
            }
        }
        if (stream == 0) {
#pragma unroll
            for (int j = 0; j < VTQ_PASS; ++j) {
                if (j >= count) break;
                if constexpr (DOWN) a.out[size_t(job.out[j0 + j]) * a.os + band * 8 + row] = acc[j];
                else gu[j * 64 + warp * 8 + row] = acc[j];
            }
        }
        __syncthreads();
        if constexpr (!DOWN) {
            if (warp < count) {
                const size_t pick = job.out[j0 + warp];
                const int col = int(blockIdx.x) * 32 + lane;
                const float g = gu[warp * 64 + lane], u = gu[warp * 64 + lane + 32];
                const float gv = fminf(g, a.lim), uv = fminf(fmaxf(u, -a.lim), a.lim);
                const float e = expf(gv >= 0 ? -gv : gv);
                const float v = gv * ((gv >= 0 ? 1.f : e) / (1.f + e)) * uv * a.pw[pick];
                float maxv = fabsf(v);
#pragma unroll
                for (int o = 16; o; o /= 2) maxv = fmaxf(maxv, __shfl_xor_sync(VTQ_WARP, maxv, o));
                const float d = maxv / 127.f;
                a.h[pick * a.ffs + col] = maxv == 0.f ? 0 : int8_t(roundf(v / d));
                if (lane == 0) a.hd[pick * (a.ffs / 32) + blockIdx.x] = __half2float(__float2half(d));
                if (a.gu) {
                    a.gu[pick * 2 * a.ffs + col] = g;
                    a.gu[pick * 2 * a.ffs + a.ffs + col] = u;
                }
            }
            __syncthreads();
        }
    }
}

// Bulk uses the engine's fp16 activations and a once-rounded fp16 weight
// tile. Keep the whole 128-column tile so a cut never restarts a trellis.
template <int HALF>
__device__ __forceinline__ void vtq_put_half(const VtqWeights& w, __half* dst, int stream, int col0, int cols) {
    int v[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const uint2 p = w.q[HALF * 2 + k / 8];
        v[k] = int(int8_t((k % 8 < 4 ? p.x : p.y) >> (8 * (k % 4))));
    }
#pragma unroll
    for (int s = 1; s < 16; s *= 2)
#pragma unroll
        for (int k = 0; k < 16; ++k)
            if ((k & s) == 0) {
                const int a = v[k], b = v[k + s];
                v[k] = a + b;
                v[k + s] = a - b;
            }
#pragma unroll
    for (int s = 1; s < 4; s *= 2)
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int other = __shfl_xor_sync(VTQ_WARP, v[k], s * 8);
            v[k] = other + ((stream & s) ? -v[k] : v[k]);
        }
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int i = stream * 16 + k;
        const unsigned col = unsigned(col0 + HALF * 64 + i);
        dst[HALF * 64 + i] = col < unsigned(cols)
            ? __float2half_rn(float(vtq::negative(i) ? -v[k] : v[k]) * w.scale)
            : __float2half_rn(0.f);
    }
}
