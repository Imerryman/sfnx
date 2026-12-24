// DeepSeek's routed experts in the file's i-quants on a card: the products of gate and up, and of down (experts_iq, src/ds41_iq.hpp).
// Included by ds41_iq_kernels.cu inside its anonymous namespace, after ds41_iq_tables.hpp and iq_units.hpp; an emulator that runs them on a
// CPU includes them so as well (FNX_EMU). The units they read are src/iq_units.hpp's, and so are their numbers: a row-unit makes the whole
// number iq::sum, its term is float(sum) x (D x e).
//
// A block copies its kind's tables into shared memory (they come with its job: one trip), as words that need one lookup for eight values:
//   IQ2_*    E[index]: nibble j = 2 x (0, 1 or 2 for 8, 25, 43); its signs: nibble j = 1 where value j is negative. Their OR picks each value
//            out of 8, -8, 25, -25, 43, -43 by one byte permute a word: signed bytes, no bias. The signs by arithmetic, two multiplications a
//            byte; in the down product IQ2_XXS's from S[sign index] in 16 bits, one multiplication from the nibbles (64 words more)
//   IQ3_XXS  G[index]: four values as bytes, 4 at least, so that a complement and an addition that cannot carry into the next make one negative.
//            (With the signs in the index one lookup would do, but 16 KB a block leave an SM no room for the blocks its registers allow)
//   IQ3_S    K[index]: nibbles 8 + k of the values 2 k + 1, for a group's first and second four; F: 15 in the nibbles of the negative ones.
//            (K | K') ^ F has c with the value 2 c - 15, so a group's sum is 2 x the sum of c q - 15 x the sum of q: its even and its odd
//            nibbles are bytes by a mask, and q lies in that order (iq_order)
//
// How a row's terms are added is the same for every job, window and block size, so its bits depend on nothing else:
//   gate, up   the 160 units in four parts of 40; in a part eight lanes take the units 8 k + lane one after another (fma), then a tree over
//              those lanes; (part 0 + part 1) + (part 2 + part 3)
//   down       a slice's units in four parts, part i from i nb / 4 to (i + 1) nb / 4; one after another (fma) in each; the parts the same

constexpr unsigned IQ_FULL = 0xffffffffu;
constexpr int IQ_THREADS = 256, IQ_PARTS = 4;       // a block's warps: IQ_PARTS parts of two groups of rows
constexpr int IQ_KU = N / 32, IQ_KB = N / 256;      // a row's units and its blocks of 256 values
static_assert(IQ_KB % IQ_PARTS == 0, "gate's and up's parts are whole blocks of 256 values");
constexpr int IQ_GU_ROWS = 16, IQ_DN_ROWS = 128;    // the rows a block takes at a time: two bands of eight, two warps of 64

// ---- the tables, from ggml's (ds41_iq_tables.hpp)
constexpr uint32_t iq_even(uint32_t i) {   // ksigns_iq2xs[i]: a sign index and an eighth sign that makes the negative ones even in number
    uint32_t n = 0;
    for (int j = 0; j < 7; ++j) n ^= i >> j & 1;
    return i | n << 7;
}
constexpr uint32_t iq_half(uint32_t i) {   // sign byte i in 16 bits: x 0x8001, & 0x11111111, its bit j in nibble j
    uint32_t r = 0;
    for (int j = 0; j < 8; ++j) r |= (i >> j & 1) << (j < 4 ? 4 * j : 4 * j - 15);
    return r;
}
template <int WORDS> struct alignas(16) IqTable {
    uint32_t w[WORDS];
};
constexpr IqTable<320> iq_table_2xxs() {
    IqTable<320> t{};
    for (int i = 0; i < 256; ++i) t.w[i] = IQ_E_XXS[i];
    for (int i = 0; i < 128; ++i) t.w[256 + i / 2] |= iq_half(iq_even(i)) << 16 * (i % 2);
    return t;
}
constexpr IqTable<512> iq_table_2xs() {
    IqTable<512> t{};
    for (int i = 0; i < 512; ++i) t.w[i] = IQ_E_XS[i];
    return t;
}
constexpr IqTable<1024> iq_table_2s() {
    IqTable<1024> t{};
    for (int i = 0; i < 1024; ++i) t.w[i] = IQ_E_S[i];
    return t;
}
constexpr IqTable<256> iq_table_3xxs() {
    IqTable<256> t{};
    for (int i = 0; i < 256; ++i) t.w[i] = IQ_G3_XXS[i];
    return t;
}
constexpr IqTable<1024> iq_table_3s() {
    IqTable<1024> t{};
    for (int i = 0; i < 512; ++i) t.w[i] = IQ_K3_S[i], t.w[512 + i] = uint32_t(IQ_K3_S[i]) << 16;
    return t;
}
__device__ constexpr IqTable<320> IQ_T_2XXS = iq_table_2xxs();
__device__ constexpr IqTable<512> IQ_T_2XS = iq_table_2xs();
__device__ constexpr IqTable<1024> IQ_T_2S = iq_table_2s();
__device__ constexpr IqTable<256> IQ_T_3XXS = iq_table_3xxs();
__device__ constexpr IqTable<1024> IQ_T_3S = iq_table_3s();

template <iq::Kind K> struct IqTab;
#define FNX_IQ_TAB(kind, words, table)                                                                            \
    template <> struct IqTab<iq::Kind::kind> {                                                                     \
        static constexpr int WORDS = words;                                                                        \
        __device__ __forceinline__ static const uint4* at() { return reinterpret_cast<const uint4*>(table.w); }  \
    };
FNX_IQ_TAB(IQ2_XXS, 320, IQ_T_2XXS)
FNX_IQ_TAB(IQ2_XS, 512, IQ_T_2XS)
FNX_IQ_TAB(IQ2_S, 1024, IQ_T_2S)
FNX_IQ_TAB(IQ3_XXS, 256, IQ_T_3XXS)
FNX_IQ_TAB(IQ3_S, 1024, IQ_T_3S)
#undef FNX_IQ_TAB

// ---- a row-unit
// prmt.b32 as it stands: a nibble of sel picks a byte of hi:lo by its low three bits; with its top bit set, that byte's sign over all of it
__device__ __forceinline__ unsigned iq_pick(unsigned lo, unsigned hi, unsigned sel) {
#ifdef FNX_EMU
    return emu_prmt(lo, hi, sel);
#else
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(sel));
    return r;
#endif
}
// 16 bytes of weights. They are read once, so the L2 may give up their line first (PTX .cs) and keep the next kernels' code
__device__ __forceinline__ uint4 iq_load16(const void* p) {
#ifdef FNX_EMU
    return *static_cast<const uint4*>(p);
#else
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#endif
}
// what a lane has of a step: two rows' units (a pair p of the eight), their part of R (iq_units.hpp) and their d
struct IqPiece {
    uint4 a;
    unsigned r[2];   // a row's u32; IQ2_XS, IQ2_S: both rows' in r[0]
    unsigned q;      // IQ3_S: both rows' bits 8 of the grid indices and scales
    unsigned d;
};
// where that lies: its A, its part of R, its D
struct IqAt {
    const char *a, *r, *d;
};
constexpr int iq_part_bytes(iq::Kind k) { return k == iq::Kind::IQ2_XS ? 2 : k == iq::Kind::IQ2_S ? 4 : 8; }   // of R, a lane's
template <iq::Kind K>
__device__ __forceinline__ IqPiece iq_take(const IqAt& w, int p) {
    IqPiece s;
    s.a = iq_load16(w.a);
    s.r[0] = s.r[1] = s.q = 0;
    if constexpr (K == iq::Kind::IQ2_XS) s.r[0] = *reinterpret_cast<const uint16_t*>(w.r);
    if constexpr (K == iq::Kind::IQ2_S) s.r[0] = *reinterpret_cast<const uint32_t*>(w.r);
    if constexpr (K == iq::Kind::IQ3_XXS || K == iq::Kind::IQ3_S) {
        const uint2 v = *reinterpret_cast<const uint2*>(w.r);
        s.r[0] = v.x, s.r[1] = v.y;
    }
    if constexpr (K == iq::Kind::IQ3_S) s.q = *reinterpret_cast<const uint32_t*>(w.r + (32 - 4 * p));
    s.d = *reinterpret_cast<const uint32_t*>(w.d);
    return s;
}
// a table's index of more than eight bits: byte k of w, above it byte k of y (its bits 8 and up, below 128), above that nothing: prmt gives
// the sign of y's byte, 0, twice
__device__ __forceinline__ unsigned iq_index(unsigned w, unsigned y, int k) { return iq_pick(w, y, unsigned(k | (4 + k) << 4 | (12 + k) << 8 | (12 + k) << 12)); }
// a sign byte's bits in the nibbles, by arithmetic (its copies 9 apart, one of each bit kept, and those 3 and 6 apart)
__device__ __forceinline__ unsigned iq_nibbles(unsigned s) { return ((s * 0x00040201u) & 0x03007007u) * 0x49u & 0x11111111u; }
// a sign index's nibbles from the compact table (h: its 16 bits)
__device__ __forceinline__ unsigned iq_unhalf(unsigned h) { return h * 0x8001u & 0x11111111u; }
// four sign indices, a byte each, with the eighth sign that makes their negative ones even in number
__device__ __forceinline__ unsigned iq_eighths(unsigned n) {
    unsigned odd = n ^ n >> 4;
    odd ^= odd >> 2, odd ^= odd >> 1;
    return n | (odd & 0x01010101u) << 7;
}
// the same of four that lie seven bits after seven
__device__ __forceinline__ unsigned iq_sign_bytes(unsigned e) { return iq_eighths((e & 0x7fu) | (e << 1 & 0x7f00u) | (e << 2 & 0x7f0000u) | (e << 3 & 0x7f000000u)); }
// its row r as eight words of signed bytes (IQ3_S: c of a group's even and odd values) and the weights 2 s + 1 of the values 0..15 and 16..31
struct IqUnit {
    int v[8], w0, w1;
    float D;
};
// S: IQ2_XXS's signs from the table behind its grid (the down product: 3 to 6% faster there from four rows on), or by arithmetic (gate and up: 5 to 10% faster)
template <iq::Kind K, bool S = false>
__device__ __forceinline__ IqUnit iq_unit(const IqPiece& s, int r, const unsigned* t) {
    using iq::Kind;
    IqUnit u;
    const unsigned lo = r ? s.a.z : s.a.x, hi = r ? s.a.w : s.a.y;
    u.D = iq::unit_scale(K, uint16_t(s.d >> 16 * r));
    if constexpr (iq::grid8(K)) {
        const unsigned e = K == Kind::IQ2_XXS ? 0 : s.r[0] >> (K == Kind::IQ2_XS ? 8 : 16) * r & (K == Kind::IQ2_XS ? 0xffu : 0xffffu);   // this row's R
        unsigned y = 0;   // IQ2_S: the grid indices' bits 8 and 9, an index a byte
        if constexpr (K == Kind::IQ2_S) y = (e & 0xff | (e & 0xff) << 12) & 0x000f000fu, y = (y | y << 6) & 0x03030303u;
        unsigned n = 0;   // the four sign bytes; IQ2_XS's in the order of the groups 0, 2, 1, 3
        if constexpr (K == Kind::IQ2_XXS && !S) n = iq_sign_bytes(hi);
        if constexpr (K == Kind::IQ2_XS) n = iq_eighths((lo >> 9 & 0x007f007fu) | (hi >> 1 & 0x7f007f00u));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            unsigned x;
            if constexpr (K == Kind::IQ2_XXS) {
                x = t[lo >> 8 * g & 255] | (S ? iq_unhalf(reinterpret_cast<const uint16_t*>(t + 256)[hi >> 7 * g & 127]) : iq_nibbles(__byte_perm(n, 0u, 0x4440u + g)));
            } else if constexpr (K == Kind::IQ2_XS) {
                x = t[(g < 2 ? lo : hi) >> 16 * (g & 1) & 511] | iq_nibbles(__byte_perm(n, 0u, 0x4440u + (g & 1) * 2 + g / 2));
            } else {
                x = t[iq_index(lo, y, g)] | iq_nibbles(__byte_perm(hi, 0u, 0x4440u + g));
            }
            u.v[2 * g] = iq_pick(0xe719f808u, 0x0000d52bu, x);
            u.v[2 * g + 1] = iq_pick(0xe719f808u, 0x0000d52bu, x >> 16);
        }
        if constexpr (K == Kind::IQ2_XXS) u.w0 = u.w1 = 2 * (hi >> 28) + 1;
        else if constexpr (K == Kind::IQ2_XS) u.w0 = 2 * (e & 15) + 1, u.w1 = 2 * (e >> 4 & 15) + 1;
        else u.w0 = 2 * (e >> 8 & 15) + 1, u.w1 = 2 * (e >> 12 & 15) + 1;
    } else if constexpr (K == Kind::IQ3_XXS) {
        const unsigned e = s.r[r], n = iq_sign_bytes(e);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const unsigned minus = (n >> 4 * k & 15) * 0x00204081u & 0x01010101u;   // a sign a byte
            u.v[k] = int((t[(k < 4 ? lo : hi) >> 8 * (k & 3) & 255] ^ minus * 255u) + minus);
        }
        u.w0 = u.w1 = 2 * (e >> 28) + 1;
    } else {
        const unsigned signs = s.r[r], e = s.q >> 16 * r;
        // the grid indices' bits 8, an index a byte: 0..3 and 4..7
        const unsigned y0 = (e & 15) * 0x00204081u & 0x01010101u, y1 = (e >> 4 & 15) * 0x00204081u & 0x01010101u;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const unsigned w = g < 2 ? lo : hi, y = g < 2 ? y0 : y1;
            const int k = 2 * (g & 1);
            const unsigned c = (t[iq_index(w, y, k)] | t[512 + iq_index(w, y, k + 1)]) ^ iq_nibbles(__byte_perm(signs, 0u, 0x4440u + g)) * 15u;
            u.v[2 * g] = c & 0x0f0f0f0f, u.v[2 * g + 1] = c >> 4 & 0x0f0f0f0f;
        }
        u.w0 = u.w1 = 2 * (e >> 8 & 15) + 1;
    }
    return u;
}
// 32 activations of a token, in the order that iq_unit's words have their values; c: a multiple of their sum that belongs to every product with them,
// IQ3_S's -15 x it, MXFP4's -12 x it
constexpr bool iq_with_sum(iq::Kind k) { return k == iq::Kind::IQ3_S || k == iq::Kind::MXFP4; }
struct IqX {
    int4 a, b;
    float e;
    int c;
};
template <iq::Kind K>
__device__ __forceinline__ void iq_order(IqX& x) {
    x.c = 0;
    if constexpr (iq_with_sum(K)) {
        constexpr int ONE = 0x01010101;
        int s = __dp4a(x.a.x, ONE, __dp4a(x.a.y, ONE, __dp4a(x.a.z, ONE, __dp4a(x.a.w, ONE, 0))));
        s = __dp4a(x.b.x, ONE, __dp4a(x.b.y, ONE, __dp4a(x.b.z, ONE, __dp4a(x.b.w, ONE, s))));
        x.c = (K == iq::Kind::IQ3_S ? -15 : -12) * s;
    }
    if constexpr (K == iq::Kind::IQ3_S) {
        const int4 a = x.a, b = x.b;
        x.a = {int(__byte_perm(a.x, a.y, 0x6420)), int(__byte_perm(a.x, a.y, 0x7531)), int(__byte_perm(a.z, a.w, 0x6420)), int(__byte_perm(a.z, a.w, 0x7531))};
        x.b = {int(__byte_perm(b.x, b.y, 0x6420)), int(__byte_perm(b.x, b.y, 0x7531)), int(__byte_perm(b.z, b.w, 0x6420)), int(__byte_perm(b.z, b.w, 0x7531))};
    }
}
template <iq::Kind K>
__device__ __forceinline__ int iq_sum(const IqUnit& u, const IqX& x) {
    int s = __dp4a(u.v[3], x.a.w, __dp4a(u.v[2], x.a.z, __dp4a(u.v[1], x.a.y, __dp4a(u.v[0], x.a.x, 0))));
    if constexpr (K == iq::Kind::IQ2_XS || K == iq::Kind::IQ2_S) {
        const int s1 = __dp4a(u.v[7], x.b.w, __dp4a(u.v[6], x.b.z, __dp4a(u.v[5], x.b.y, __dp4a(u.v[4], x.b.x, 0))));
        return u.w0 * s + u.w1 * s1;
    } else {
        s = __dp4a(u.v[7], x.b.w, __dp4a(u.v[6], x.b.z, __dp4a(u.v[5], x.b.y, __dp4a(u.v[4], x.b.x, s))));
        if constexpr (K == iq::Kind::IQ3_S) s = 2 * s + x.c;
        return u.w0 * s;
    }
}
template <iq::Kind K>
__device__ __forceinline__ float iq_term(const IqUnit& u, const IqX& x, float acc) {
    const float De = u.D * x.e;
    return fmaf(float(iq_sum<K>(u, x)), De, acc);
}
// v[V] (a power of two, 8 at most) summed over the eight lanes c: value i's sum ends with lane i << (3 - log2 V). The same tree for every V
template <int V, int O = 4>
__device__ __forceinline__ void iq_tree(float* v, int c) {
    if constexpr (O > 0) {
        if constexpr (V > 1) {
            const bool up = c & O;
#pragma unroll
            for (int i = 0; i < V / 2; ++i) {
                const float keep = up ? v[i + V / 2] : v[i], send = up ? v[i] : v[i + V / 2];
                v[i] = keep + __shfl_xor_sync(IQ_FULL, send, O);
            }
            iq_tree<V / 2, O / 2>(v, c);
        } else {
            v[0] += __shfl_xor_sync(IQ_FULL, v[0], O);
            iq_tree<1, O / 2>(v, c);
        }
    }
}
constexpr int iq_log2(int v) { return v <= 1 ? 0 : 1 + iq_log2(v / 2); }

struct IqArgs {
    const char* base;        // expert e's slot, or its down units and their D-blocks: at ep[e] (null: a cold one's), or at base + e x stride
    size_t stride;
    const char* const* ep;
    int fb0, ffs;            // the card's first FF block, its values
    const Job* jobs;
    const int* njobs;
    const int8_t* x;         // gate|up: x's split rows, [T][N] int8 (16-byte aligned) and [T][N / 32]
    const float* xd;
    const float* pw;         // [pick]: its weight, for h
    float lim;
    float* gu;               // [pick][2 ffs]: g and u, for one who wants to see them (null: they stay in the block)
    int8_t* h;               // out of gate|up, into down: [pick][ffs] int8 (16-byte aligned rows) and [pick][ffs / 32]
    float* hd;
    float* out;              // [pick] rows at stride os
    int os;
    unsigned per;            // unit i of a job's rows of h lies in its row i x per >> 20 (iq_per): a division would be 25 instructions, and code that is not
                             // in the caches costs more than what it computes
};
// a / b = a x iq_per(b) >> 20 for a < 2^20 / b: a job's rows have 16 x 72 units at most
constexpr unsigned iq_per(int units) { return (1u << 20) / unsigned(units) + 1; }
constexpr bool iq_per_divides() {
    for (int units = 1; units <= 72; ++units)
        for (int i = 0; i < 16 * units; ++i)
            if (int(unsigned(i) * iq_per(units) >> 20) != i / units) return false;
    return true;
}
static_assert(iq_per_divides(), "every unit of a job's rows, on every slice");

// a block's start: its tables, the number of jobs and its own job in one trip. False: no job
template <iq::Kind K>
__device__ __forceinline__ bool iq_start(const IqArgs& a, Job& jb, unsigned* sm) {
    constexpr int QUADS = IqTab<K>::WORDS / 4;
    static_assert(QUADS <= IQ_THREADS, "a thread copies sixteen bytes of the table");
    const int tid = threadIdx.x;
    uint4 t{};
    if (tid < QUADS) t = IqTab<K>::at()[tid];
    const unsigned jobs = *a.njobs;
    constexpr int WORDS = sizeof(Job) / 4;   // a thread a word: one load and one store in the code
    static_assert(WORDS * 4 == sizeof(Job) && WORDS <= IQ_THREADS);
    int word = 0;
    if (tid < WORDS) word = reinterpret_cast<const int*>(a.jobs + blockIdx.y)[tid];
    if (blockIdx.y >= jobs) return false;
    if (tid < WORDS) reinterpret_cast<int*>(&jb)[tid] = word;
    if (tid < QUADS) reinterpret_cast<uint4*>(sm)[tid] = t;
    __syncthreads();
    return true;
}
// where the job's expert lies (null: a cold one)
__device__ __forceinline__ const char* iq_expert(const IqArgs& a, const Job& jb) { return a.ep ? a.ep[jb.w] : a.base + size_t(jb.w) * a.stride; }
// a job's rows of x or h in shared memory, unit by unit in iq_order's order
struct IqHeld {
    int4* q;     // [row of the pass (h: of the job)][unit][2]
    float* e;
    int* c;      // (iq_with_sum)
    template <iq::Kind K> __device__ __forceinline__ void put(int i, const IqX& x) const {
        q[2 * i] = x.a, q[2 * i + 1] = x.b, e[i] = x.e;
        if constexpr (iq_with_sum(K)) c[i] = x.c;
    }
    template <iq::Kind K> __device__ __forceinline__ IqX at(int i) const { return {q[2 * i], q[2 * i + 1], e[i], iq_with_sum(K) ? c[i] : 0}; }
};
// A job's n rows in passes of four, what is left by its own number (three as four). CAP: the most that can come; each kind of pass stands in the code once
template <int TT> struct IqRows { static constexpr int value = TT; };
template <int CAP, class F>
__device__ __forceinline__ void iq_passes(int n, const F& pass) {
    if constexpr (CAP == 1) pass(IqRows<1>{}, 0);
    else if constexpr (CAP == 2) {
        if (n == 1) pass(IqRows<1>{}, 0);
        else pass(IqRows<2>{}, 0);
    } else
#pragma unroll 1
        for (int first = 0; first < n; first += 4) {
            if (n - first == 1) pass(IqRows<1>{}, first);
            else if (n - first == 2) pass(IqRows<2>{}, first);
            else pass(IqRows<4>{}, first);
        }
}
// Blocks an SM, as the registers leave room for them: four (62 a thread) in windows of one or two rows; three (80) in longer ones, whose passes of four rows
// do not fit into 62. With four blocks an SM those windows' experts took 9 to 13% longer
constexpr int iq_blocks(int cap) { return cap <= 2 ? 4 : 3; }

// ---- gate, up and h: a block an FF block of a job, its 32 rows of gate, its 32 of up, and h of the two, so that h needs no launch of its own (5 to 8 us a layer). A warp a
// part of a band of eight rows, lane c + 8 p its units 8 k + c of the rows 2 p and 2 p + 1: 512 bytes of A side by side a step. A pass's rows of x lie in shared memory; the
// weights of the next step, or of the next sixteen rows' first, are on their way while a step is summed
template <iq::Kind K>
__device__ __forceinline__ IqX iq_x(const IqArgs& a, int at) {   // at: a row's unit, in units
    const int4* q = reinterpret_cast<const int4*>(a.x) + 2 * size_t(at);
    IqX x{q[0], q[1], a.xd[at], 0};
    iq_order<K>(x);
    return x;
}
// where a lane's piece of step k lies; row: the first of its warp's eight. The next step's: eight units on
template <iq::Kind K>
__device__ __forceinline__ IqAt iq_gu_at(const char* m, int row, int k) {
    const int c = threadIdx.x & 7, p = threadIdx.x >> 3 & 3;
    static_assert(iq::gu_unit(K, N) == 4 * iq::band_bytes(K, N), "the bands lie one behind another");
    const char* band = m + size_t(row / 8) * iq::band_bytes(K, N);
    const char* rest = band + size_t(IQ_KU) * iq::A_BYTES;
    return {band + size_t(8 * k + c) * iq::A_BYTES + 16 * p, rest + size_t(8 * k + c) * iq::rest_bytes(K) + iq_part_bytes(K) * p,
            rest + size_t(IQ_KU) * iq::rest_bytes(K) + 4 * p + k * iq::D_BYTES};
}
template <iq::Kind K>
__device__ __forceinline__ void iq_gu_step(IqAt& w) { w.a += 8 * iq::A_BYTES, w.r += 8 * iq::rest_bytes(K), w.d += iq::D_BYTES; }
// the matrix's row that a block's row `at` is: 32 of gate, then 32 of up
constexpr int IQ_FF_ROWS = 64;
__device__ __forceinline__ int iq_gu_row(const IqArgs& a, int at) { return int(blockIdx.x) * 32 + (at & 31) + (at >= 32 ? a.ffs : 0); }
__device__ __forceinline__ float iq_sigm(float x) {   // ds41_kernels.cu's
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}
// h's 32 values and their scale for each row of the pass, a warp a row, as k_mxs_h makes them. gu: [the block's row][row of the pass]
template <int CAP>
__device__ __forceinline__ void iq_h_out(const IqArgs& a, const Job& jb, int first, int n, const float* gu) {
    const int j = threadIdx.x >> 5, i = threadIdx.x & 31;
    if (j >= n) return;
    const size_t p = jb.out[first + j];
    const float g = gu[i * CAP + j], u = gu[(32 + i) * CAP + j], gv = fminf(g, a.lim), uv = fminf(fmaxf(u, -a.lim), a.lim), v = gv * iq_sigm(gv) * uv * a.pw[p];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(IQ_FULL, amax, o));
    const float d = amax / 127.0f;
    a.h[p * a.ffs + 32 * blockIdx.x + i] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    if (i == 0) a.hd[p * (a.ffs / 32) + blockIdx.x] = __half2float(__float2half(d));
    if (a.gu) a.gu[p * 2 * a.ffs + iq_gu_row(a, i)] = g, a.gu[p * 2 * a.ffs + iq_gu_row(a, 32 + i)] = u;
}
template <iq::Kind K, int CAP>
__device__ __forceinline__ void iq_guh_pass(const IqArgs& a, const Job& jb, const char* m, int first, const unsigned* t, float* part, const IqHeld& held, float* gu) {
    const int tid = threadIdx.x, c = tid & 7, p = tid >> 3 & 3, sec = (tid >> 5) % IQ_PARTS, two = (tid >> 5) / IQ_PARTS, n = min(CAP, jb.n - first);
    const int k0 = sec * (IQ_KB / IQ_PARTS), k1 = k0 + IQ_KB / IQ_PARTS;
    if (first) __syncthreads();   // (the pass before has read its x and what its h is made of)
    IqAt w = iq_gu_at<K>(m, iq_gu_row(a, 0) + two * 8, k0);
    IqPiece next = iq_take<K>(w, p);
#pragma unroll 1
    for (int i = tid; i < n * IQ_KU; i += IQ_THREADS) {
        const IqX x = iq_x<K>(a, jb.y[first + i / IQ_KU] * IQ_KU + i % IQ_KU);
        held.template put<K>(i, x);
    }
    __syncthreads();
#pragma unroll 1
    for (int at = 0; at < IQ_FF_ROWS; at += IQ_GU_ROWS) {
        if (at) __syncthreads();   // (the sums below have read the parts)
        float acc[2 * CAP];   // [row of the pair][row of x]
#pragma unroll
        for (int i = 0; i < 2 * CAP; ++i) acc[i] = 0.0f;
#pragma unroll 1
        for (int k = k0; k < k1; ++k) {
            const IqPiece s = next;
            const bool same = k + 1 < k1, more = same || at + IQ_GU_ROWS < IQ_FF_ROWS;
            if (same) iq_gu_step<K>(w);
            else if (more) w = iq_gu_at<K>(m, iq_gu_row(a, at + IQ_GU_ROWS) + two * 8, k0);
            if (more) next = iq_take<K>(w, p);
            __syncwarp();   // the loads before the sums
            const IqUnit u[2] = {iq_unit<K>(s, 0, t), iq_unit<K>(s, 1, t)};
#pragma unroll
            for (int j = 0; j < CAP; ++j) {
                if (j && j >= n) break;   // (a pass has a row at least: its sum stands beside the unpacking, without a jump)
                const IqX x = held.template at<K>(j * IQ_KU + 8 * k + c);
#pragma unroll
                for (int r = 0; r < 2; ++r) acc[r * CAP + j] = iq_term<K>(u[r], x, acc[r * CAP + j]);
            }
        }
        // each warp's part of a sum by a tree over its lanes, then a row's four parts
        constexpr int SH = 3 - iq_log2(2 * CAP);
        iq_tree<2 * CAP>(acc, c);
        if (!(c & ((1 << SH) - 1))) {
            const int i = c >> SH;   // the pair's row i / CAP, row of x i % CAP
            part[((sec * IQ_GU_ROWS + two * 8 + 2 * p + i / CAP) * CAP + i % CAP)] = acc[0];
        }
        __syncthreads();
        if (tid < IQ_GU_ROWS * CAP) {
            const auto of = [&](int s) { return part[s * IQ_GU_ROWS * CAP + tid]; };
            gu[at * CAP + tid] = (of(0) + of(1)) + (of(2) + of(3));   // (a row that the pass has not: nobody reads it)
        }
    }
    __syncthreads();
    iq_h_out<CAP>(a, jb, first, n, gu);
}
template <iq::Kind K, int CAP, int B = iq_blocks(CAP)>
__global__ void __launch_bounds__(IQ_THREADS, B) k_iq_guh(IqArgs a) {
    static_assert(K != iq::Kind::IQ3_S && K != iq::Kind::MXFP4, "the file's kinds of gate and up beside an i-quant");
    __shared__ Job jb;
    extern __shared__ uint4 iq_sm4[];   // (16-byte aligned: its tables are stored sixteen bytes at a time)
    unsigned* iq_sm = reinterpret_cast<unsigned*>(iq_sm4);
    if (!iq_start<K>(a, jb, iq_sm)) return;
    const char* m = iq_expert(a, jb);
    if (!m) return;
    float* part = reinterpret_cast<float*>(iq_sm + IqTab<K>::WORDS);
    int4* xq = reinterpret_cast<int4*>(part + IQ_PARTS * IQ_GU_ROWS * CAP);
    float* xe = reinterpret_cast<float*>(xq + 2 * CAP * IQ_KU);
    const IqHeld held{xq, xe, nullptr};
#pragma unroll 1
    for (int first = 0; first < jb.n; first += CAP) iq_guh_pass<K, CAP>(a, jb, m, first, iq_sm, part, held, xe + CAP * IQ_KU);
}
template <iq::Kind K> constexpr size_t iq_guh_smem(int cap) { return size_t(IqTab<K>::WORDS + (IQ_PARTS * IQ_GU_ROWS + IQ_KU * 9 + IQ_FF_ROWS) * cap) * 4; }

// ---- down: a warp a part of the slice's units for 64 rows, lane l the rows 2 l and 2 l + 1: 512 bytes of A side by side a step, one unit of h for
// all lanes. A job's rows of h are in shared memory. The weights of the next step on their way while a step is summed
// lane l's piece of unit u: rows `row` + 2 l and + 2 l + 1 (row: the first of the warp's 64)
template <iq::Kind K>
__device__ __forceinline__ IqPiece iq_dn_piece(const IqArgs& a, const char* m, int row, int u) {
    const int lane = threadIdx.x & 31, e8 = row / 8 + (lane >> 2), p = lane & 3, nb = a.ffs / 32;
    const char* unit = m + size_t(u) * iq::dn_unit(K, N);
    return iq_take<K>({unit + size_t(e8) * iq::A_BYTES + 16 * p, unit + size_t(N / 8) * iq::A_BYTES + size_t(e8) * iq::rest_bytes(K) + iq_part_bytes(K) * p,
                       m + size_t(nb) * iq::dn_unit(K, N) + size_t((a.fb0 + u) / 8 - a.fb0 / 8) * iq::d_block(K, N) + size_t(row + 2 * lane) * 2}, p);
}
// soon: the first piece of the first pass, asked for before h was there
template <iq::Kind K, int TT>
__device__ __forceinline__ void iq_dn_rows(const IqArgs& a, const Job& jb, const char* m, int rows, int first, const unsigned* t, const IqHeld& h, float* part, const IqPiece& soon) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, sec = warp % IQ_PARTS, two = warp / IQ_PARTS, nb = a.ffs / 32, n = jb.n;
    const int u0 = sec * nb / IQ_PARTS, u1 = (sec + 1) * nb / IQ_PARTS;
#pragma unroll 1
    for (int at = 0; at < rows; at += IQ_DN_ROWS) {
        if (at || first) __syncthreads();
        const int row = blockIdx.x * rows + at + two * 64;
        const auto piece = [&](int u) { return iq_dn_piece<K>(a, m, row, u); };
        float acc[2 * TT];
#pragma unroll
        for (int i = 0; i < 2 * TT; ++i) acc[i] = 0.0f;
        IqPiece next = soon;
        if ((at || first) && u0 < u1) next = piece(u0);
#pragma unroll 1
        for (int u = u0; u < u1; ++u) {
            const IqPiece s = next;
            if (u + 1 < u1) next = piece(u + 1);
            __syncwarp();
            const IqUnit w[2] = {iq_unit<K, true>(s, 0, t), iq_unit<K, true>(s, 1, t)};
#pragma unroll
            for (int j = 0; j < TT; ++j)
                if (TT == 1 || first + j < n) {
                    const IqX x = h.template at<K>((first + j) * nb + u);
#pragma unroll
                    for (int r = 0; r < 2; ++r) acc[r * TT + j] = iq_term<K>(w[r], x, acc[r * TT + j]);
                }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int j = 0; j < TT; ++j) part[((sec * IQ_DN_ROWS + two * 64 + 2 * lane + r) * TT + j)] = acc[r * TT + j];
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < IQ_DN_ROWS * TT; i += IQ_THREADS) {
            const int r = i / TT, j = i % TT;
            if (first + j < n) {
                const auto of = [&](int s) { return part[(s * IQ_DN_ROWS + r) * TT + j]; };
                a.out[size_t(jb.out[first + j]) * a.os + blockIdx.x * rows + at + r] = (of(0) + of(1)) + (of(2) + of(3));
            }
        }
    }
}
template <iq::Kind K, int CAP, int B = iq_blocks(CAP)>
__global__ void __launch_bounds__(IQ_THREADS, B) k_iq_dn(IqArgs a, int rows) {
    __shared__ Job jb;
    extern __shared__ uint4 iq_sm4[];   // (16-byte aligned: its tables are stored sixteen bytes at a time)
    unsigned* iq_sm = reinterpret_cast<unsigned*>(iq_sm4);
    if (!iq_start<K>(a, jb, iq_sm)) return;
    const char* m = iq_expert(a, jb);
    const int tid = threadIdx.x, nb = a.ffs / 32, items = CAP == 1 ? nb : jb.n * nb, sec = tid / 32 % IQ_PARTS;
    float* part = reinterpret_cast<float*>(iq_sm + IqTab<K>::WORDS);
    int4* hq = reinterpret_cast<int4*>(part + IQ_PARTS * IQ_DN_ROWS * CAP);
    float* he = reinterpret_cast<float*>(hq + 2 * items);
    const IqHeld h{hq, he, reinterpret_cast<int*>(he + items)};
    // The job's rows of h come with the expert's address, and its first weights are asked for before they are stored: a trip less
    const auto ask = [&](int i) {
        const int j = CAP == 1 ? 0 : int(unsigned(i) * a.per >> 20), u = i - j * nb;
        const size_t pick = jb.out[j];
        const int4* q = reinterpret_cast<const int4*>(a.h + pick * a.ffs) + 2 * u;
        return IqX{q[0], q[1], a.hd[pick * nb + u], 0};
    };
    IqX x{};
    if (tid < items) x = ask(tid);
    if (!m) return;
    IqPiece soon{};
    if (sec * nb / IQ_PARTS < (sec + 1) * nb / IQ_PARTS) soon = iq_dn_piece<K>(a, m, blockIdx.x * rows + tid / 32 / IQ_PARTS * 64, sec * nb / IQ_PARTS);
#pragma unroll 1
    for (int i = tid; i < items; i += IQ_THREADS) {
        if constexpr (CAP > 2)
            if (i != tid) x = ask(i);
        iq_order<K>(x);
        h.template put<K>(i, x);
        if constexpr (CAP <= 2) break;   // two rows of h are one trip (2 x 72 units at most)
    }
    __syncthreads();
    iq_passes<CAP>(jb.n, [&](auto tt, int first) { iq_dn_rows<K, decltype(tt)::value>(a, jb, m, rows, first, iq_sm, h, part, soon); });
}
template <iq::Kind K>
constexpr size_t iq_dn_smem(int cap, int n, int nb) {   // n: the most rows of a job
    return (size_t(IqTab<K>::WORDS) + size_t(IQ_PARTS * IQ_DN_ROWS) * cap + size_t(n) * nb * 10) * 4;
}

// ---- down in MXFP4, for a layer of two kinds: experts_split_down's sums bit for bit, that is its lanes and its tree, dealt out, read and passed over the job's
// rows as the others are. The slice's units of a row lie side by side, codes and scales in two planes. G lanes (32, 16 or 8, the slice's least power of two
// from its units on, 32 at most) take the units g, g + G .. of four rows, and add up over the lanes. ROWS: what a block takes at a time
// A block's start: grid.y counts the window's picks. The jobs' rows fill the picks one after another, so a job of n rows has the blocks of n picks, and each of them takes a
// share of its rows as small: all blocks take the same time, a job of many rows does not outlast the launch, and no block is without a job but for cold
// experts' picks, which come last. units: how many pieces a job's matrix is cut into at most; [from, to) are this block's; m: its expert (null: a cold one).
// Trips: the jobs' sizes, then this job and its expert's address. CAP 1: every job has one row, so that the pick is the job, and nothing is counted
struct IqShare {
    int job, w, n, before;   // the job, its expert, its rows, the rows of the jobs before it
};
template <int CAP>
__device__ __forceinline__ bool iq_share(const IqArgs& a, Job& jb, int units, const char*& m, int& from, int& to) {
    __shared__ IqShare found;
    __shared__ int full[IQ_THREADS / 32];   // the rows of a warp's 64 jobs
    constexpr int WORDS = sizeof(Job) / 4;
    static_assert(WORDS * 4 == sizeof(Job) && WORDS <= IQ_THREADS, "a thread copies a word of the job");
    static_assert(TMAX * TOPK <= 2 * IQ_THREADS, "a thread counts two jobs");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, picks = gridDim.y, pick = blockIdx.y, jobs = *a.njobs;
    if constexpr (CAP == 1) {
        int word = 0;
        if (tid < WORDS) word = reinterpret_cast<const int*>(a.jobs + pick)[tid];
        if (pick >= jobs) return false;
        if (tid < WORDS) reinterpret_cast<int*>(&jb)[tid] = word;
        __syncthreads();
        from = int(blockIdx.x * units / gridDim.x), to = int((blockIdx.x + 1) * units / gridDim.x);
        m = a.ep ? a.ep[jb.w] : a.base + size_t(jb.w) * a.stride;
        return from < to;
    }
    int w[2] = {0, 0}, n[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int j = 2 * tid + i;
        if (j < picks) w[i] = a.jobs[j].w, n[i] = a.jobs[j].n;
        if (j >= jobs) n[i] = 0;   // (what an earlier window left there)
    }
    int sum = n[0] + n[1];   // with the lanes' before it
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_sync(IQ_FULL, sum, lane - o & 31);
        if (lane >= o) sum += v;
    }
    if (tid == 0) found.job = -1;
    if (lane == 31) full[warp] = sum;
    __syncthreads();
    if (2 * tid < picks) {
        int before = sum - n[0] - n[1];
#pragma unroll 1
        for (int i = 0; i < warp; ++i) before += full[i];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (n[i] > 0 && before <= pick && pick < before + n[i]) found = {2 * tid + i, w[i], n[i], before};
            before += n[i];
        }
    }
    __syncthreads();
    if (found.job < 0) return false;
    const unsigned cuts = found.n * gridDim.x, cut = (pick - found.before) * gridDim.x + blockIdx.x;
    from = int(cut * units / cuts), to = int((cut + 1) * units / cuts);
    if (from == to) return false;   // (more cuts than units)
    m = a.ep ? a.ep[found.w] : a.base + size_t(found.w) * a.stride;
    if (tid < WORDS) reinterpret_cast<int*>(&jb)[tid] = reinterpret_cast<const int*>(a.jobs + found.job)[tid];
    __syncthreads();
    return true;
}
// a job's rows of h into shared memory
template <int CAP>
__device__ __forceinline__ void iq_hold_h(const IqArgs& a, const Job& jb, int items, int nb, const IqHeld& h) {
#pragma unroll 1
    for (int i = threadIdx.x; i < items; i += IQ_THREADS) {
        const int j = CAP == 1 ? 0 : int(unsigned(i) * a.per >> 20), u = i - j * nb;
        const size_t pick = jb.out[j];
        const int4* q = reinterpret_cast<const int4*>(a.h + pick * a.ffs) + 2 * u;
        IqX x{q[0], q[1], a.hd[pick * nb + u], 0};
        iq_order<iq::Kind::MXFP4>(x);
        h.put<iq::Kind::MXFP4>(i, x);
    }
}
constexpr int iq_mx_lanes(int nb) { return nb <= 8 ? 8 : nb <= 16 ? 16 : 32; }
constexpr int iq_mx_rows(int lanes) { return IQ_THREADS / lanes * 4; }
constexpr int IQ_MX_ROWS = 256, IQ_MX_BLOCKS = 2;   // the rows that a one-row job's block takes, and blocks an SM (four rows' weights on their way beside the four at hand): on a
                                                   // card the best of 128, 256 and 512, and of 2 and 3, from two rows of a window on, and 3% off it at one
struct IqFour {
    uint4 c[4];
    unsigned e[4];
};
// a code's low three bits pick a value of E2M1 x 2, 0 1 2 3 4 6 8 12, and its top bit makes it negative: 12 + the value, a byte each, by two permutes of which the
// one that does not belong to the sign gives 0
__device__ __forceinline__ int iq_mx_word(unsigned codes) { return int(iq_pick(0x0f0e0d0cu, 0x18141210u, codes) | iq_pick(0x090a0b0cu, 0x00040608u, codes ^ 0x88888888u)); }
template <int CAP, int G, int V, int AT = 0, class Put>   // the V sums from acc[AT] on over G lanes, each put by one lane
__device__ __forceinline__ void iq_mx_sums(float* acc, int g, const Put& put) {
    if constexpr (V > G) {
        iq_mx_sums<CAP, G, V / 2, AT>(acc, g, put);
        iq_mx_sums<CAP, G, V / 2, AT + V / 2>(acc, g, put);
    } else {
        iq_tree<V, G / 2>(acc + AT, g);
        if (!(g & (G / V - 1))) put(AT + g / (G / V), acc[AT]);
    }
}
template <int CAP, int G>
__global__ void __launch_bounds__(IQ_THREADS, IQ_MX_BLOCKS) k_iq_dn_mx(IqArgs a) {
    constexpr iq::Kind K = iq::Kind::MXFP4;
    constexpr int ROWS = iq_mx_rows(G);
    __shared__ Job jb;
    extern __shared__ uint4 iq_sm4[];
    const char* m = nullptr;
    int from = 0, to = 0;
    if (!iq_share<CAP>(a, jb, N / ROWS, m, from, to) || !m) return;
    const int tid = threadIdx.x, g = tid & (G - 1), nb = a.ffs / 32, items = CAP == 1 ? nb : jb.n * nb, begin = from * ROWS + tid / G * 4, end = to * ROWS;
    int4* hq = reinterpret_cast<int4*>(iq_sm4);
    float* he = reinterpret_cast<float*>(hq + 2 * items);
    const IqHeld h{hq, he, reinterpret_cast<int*>(he + items)};
    const auto ask = [&](int row, int u) {   // (a lane past the last unit asks for the last once more: all lanes take the same steps)
        IqFour s;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const size_t at = size_t(row + r) * nb + min(u, nb - 1);
            s.c[r] = iq_load16(m + at * 16), s.e[r] = reinterpret_cast<const uint8_t*>(m)[size_t(N) * nb * 16 + at];
        }
        return s;
    };
    IqFour next = ask(begin, g);   // on its way while h is copied
    iq_hold_h<CAP>(a, jb, items, nb, h);
    __syncthreads();
#pragma unroll 1
    for (int first = 0; first < jb.n; first += CAP) {
        const int n = min(CAP, jb.n - first);
        if (first) next = ask(begin, g);
#pragma unroll 1
        for (int row = begin; row < end; row += ROWS) {
            float acc[4 * CAP];   // [row of the four][row of h]
#pragma unroll
            for (int i = 0; i < 4 * CAP; ++i) acc[i] = 0.0f;
#pragma unroll 1
            for (int u = g; u - g < nb; u += G) {
                const IqFour s = next;
                const bool same = u - g + G < nb;
                if (same || row + ROWS < end) next = ask(same ? row : row + ROWS, same ? u + G : g);
                __syncwarp();
                if (u >= nb) continue;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const unsigned c[4] = {s.c[r].x, s.c[r].y, s.c[r].z, s.c[r].w};
                    int v[8];
#pragma unroll
                    for (int i = 0; i < 4; ++i) v[2 * i] = iq_mx_word(c[i]), v[2 * i + 1] = iq_mx_word(c[i] >> 16);
                    const float d = __uint_as_float(s.e[r] << 23) * 0.5f;
#pragma unroll
                    for (int j = 0; j < CAP; ++j) {
                        if (j && j >= n) break;
                        const IqX x = h.template at<K>((first + j) * nb + u);
                        int sum = __dp4a(v[3], x.a.w, __dp4a(v[2], x.a.z, __dp4a(v[1], x.a.y, __dp4a(v[0], x.a.x, x.c))));
                        sum = __dp4a(v[7], x.b.w, __dp4a(v[6], x.b.z, __dp4a(v[5], x.b.y, __dp4a(v[4], x.b.x, sum))));
                        acc[r * CAP + j] = fmaf(d * x.e, float(sum), acc[r * CAP + j]);
                    }
                }
            }
            iq_mx_sums<CAP, G, 4 * CAP>(acc, g, [&](int i, float v) {
                const int r = i / CAP, j = i % CAP;
                if (j < n) a.out[size_t(jb.out[first + j]) * a.os + row + r] = v;
            });
        }
    }
}
constexpr size_t iq_mx_smem(int n, int nb) { return size_t(n) * nb * 40; }   // n: the most rows of a job
