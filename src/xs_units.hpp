// The weight decoders of Unsloth's UD-IQ4_XS types that are not ggml's own code: one 32-value unit of a block (a
// 32-value sub-block of a 256-value block, or a 32-value block), each value made in f32 exactly as llama.cpp's CUDA
// dequantize_* makes it (the prompt path rounds it once to f16 for its tensor-core product, as llama.cpp's cuBLAS
// path does). Host and device: the prompt path's MoE tiles (moe_mma.cuh), its Q6_K dense matrices (prefill.cu) and
// decode's T_Q2_0S dot (moe.cuh) run these, and tools/xs_check.cpp runs the same code on the CPU against ggml's
// dequantize_row_*. A unit is loaded (16-bit loads: every block here is 2-byte aligned) into a small struct, then
// decoded, so the tiles can fetch one step ahead.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#define FNX_HD __host__ __device__ __forceinline__
#define FNX_UNROLL _Pragma("unroll")
#else
#define FNX_HD inline
#define FNX_UNROLL
#endif

namespace fnx {

// ggml-common.h's tables: the device's __device__ arrays or the host's (the includer passes whichever it holds)
struct IqTabs {
    const uint32_t* iq3xxs_grid;   // [256]
    const uint64_t* iq2s_grid;     // [1024]
    const uint8_t* ksigns_iq2xs;   // [128]
    const int8_t* kvalues_iq4nl;   // [16]
};

FNX_HD float xs_h2f(uint16_t h) {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            int ee = 0;
            uint32_t mm = m;
            while (!(mm & 1024)) { mm <<= 1; --ee; }
            u = s | ((uint32_t) (ee + 127 - 14) << 23) | ((mm & 1023) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}
FNX_HD uint16_t xs_ld16(const uint8_t* p) {
#if defined(__CUDA_ARCH__)
    return *reinterpret_cast<const uint16_t*>(p);
#else
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
#endif
}

// IQ3_XXS, 98 bytes: d, qs[64] (sub-block c: grid indices 8c..8c+7), 32 u16 (c: words 2c, 2c + 1 = aux32: 4 7-bit
// sign indices, scale in bits 28..31). dequantize_iq3_xxs: db = d (0.5 + aux32 >> 28) 0.5; value db grid +-
struct XIq3xxs { uint16_t d, q[4], g[2]; };
FNX_HD void xs_load(XIq3xxs& u, const uint8_t* blk, int c) {
    u.d = xs_ld16(blk);
    for (int l = 0; l < 4; ++l) u.q[l] = xs_ld16(blk + 2 + 8 * c + 2 * l);
    u.g[0] = xs_ld16(blk + 66 + 4 * c);
    u.g[1] = xs_ld16(blk + 68 + 4 * c);
}
FNX_HD void xs_decode(const XIq3xxs& u, const IqTabs& t, float* x) {
    const uint32_t aux32 = (uint32_t) u.g[0] | ((uint32_t) u.g[1] << 16);
    const float db = xs_h2f(u.d) * (0.5f + (aux32 >> 28)) * 0.5f;
FNX_UNROLL
    for (int il = 0; il < 4; ++il) {
        const uint32_t signs = t.ksigns_iq2xs[(aux32 >> 7 * il) & 127];
        const uint32_t g1 = t.iq3xxs_grid[u.q[il] & 0xFF], g2 = t.iq3xxs_grid[u.q[il] >> 8];
FNX_UNROLL
        for (int j = 0; j < 4; ++j) {
            x[8 * il + j] = db * (float) ((g1 >> (8 * j)) & 0xFF) * (signs & (1u << j) ? -1.f : 1.f);
            x[8 * il + j + 4] = db * (float) ((g2 >> (8 * j)) & 0xFF) * (signs & (1u << (j + 4)) ? -1.f : 1.f);
        }
    }
}

// IQ2_S, 82 bytes: d, qs[32] (c: 4 grid indices' low 8 bits at 4c), signs[32] (4c..4c+3), qh[8] (c: 2 high bits of
// each of the 4), scales[8] (c: groups 0..1 low nibble, 2..3 high). dequantize_iq2_s: dl = d (0.5 + s) 0.25; dl grid +-
struct XIq2s { uint16_t d, q[2], sg[2]; uint8_t qh, sc; };
FNX_HD void xs_load(XIq2s& u, const uint8_t* blk, int c) {
    u.d = xs_ld16(blk);
    u.q[0] = xs_ld16(blk + 2 + 4 * c);
    u.q[1] = xs_ld16(blk + 4 + 4 * c);
    u.sg[0] = xs_ld16(blk + 34 + 4 * c);
    u.sg[1] = xs_ld16(blk + 36 + 4 * c);
    u.qh = blk[66 + c];
    u.sc = blk[74 + c];
}
FNX_HD void xs_decode(const XIq2s& u, const IqTabs& t, float* x) {
    const float d = xs_h2f(u.d);
FNX_UNROLL
    for (int il = 0; il < 4; ++il) {
        const int qs = (u.q[il / 2] >> (8 * (il % 2))) & 0xFF, signs = (u.sg[il / 2] >> (8 * (il % 2))) & 0xFF;
        const uint64_t gr = t.iq2s_grid[qs | (((int) u.qh << (8 - 2 * il)) & 0x300)];
        const float dl = d * (0.5f + ((u.sc >> 4 * (il / 2)) & 0xf)) * 0.25f;
FNX_UNROLL
        for (int j = 0; j < 8; ++j) x[8 * il + j] = dl * (float) ((gr >> (8 * j)) & 0xFF) * (signs & (1 << j) ? -1.f : 1.f);
    }
}

// IQ4_XS, 136 bytes: d, scales_h (c: bits 2c, 2c + 1), scales_l[4] (c: nibble c % 2 of byte c / 2), qs[128] (c: bytes
// 16c.., value j low nibble, j + 16 high). dequantize_iq4_xs: dl = d (ls - 32); dl kvalues[nibble]
struct XIq4xs { uint16_t d, sh, q[8]; uint8_t sl, c; };
FNX_HD void xs_load(XIq4xs& u, const uint8_t* blk, int c) {
    u.d = xs_ld16(blk);
    u.sh = xs_ld16(blk + 2);
    u.sl = blk[4 + c / 2];
    u.c = (uint8_t) c;
    for (int l = 0; l < 8; ++l) u.q[l] = xs_ld16(blk + 8 + 16 * c + 2 * l);
}
FNX_HD void xs_decode(const XIq4xs& u, const IqTabs& t, float* x) {
    const int ls = ((u.sl >> 4 * (u.c % 2)) & 0xf) | (((u.sh >> 2 * u.c) & 3) << 4);
    const float dl = xs_h2f(u.d) * (ls - 32);
FNX_UNROLL
    for (int j = 0; j < 16; ++j) {
        const int v = (u.q[j / 2] >> (8 * (j % 2))) & 0xFF;
        x[j] = dl * t.kvalues_iq4nl[v & 0xf];
        x[j + 16] = dl * t.kvalues_iq4nl[v >> 4];
    }
}

// IQ4_NL, 18 bytes of 32 values: d, qs[16] (value j low nibble, j + 16 high). dequantize_iq4_nl: d kvalues[nibble]
struct XIq4nl { uint16_t v[9]; };
FNX_HD void xs_load(XIq4nl& u, const uint8_t* blk, int) {
    for (int l = 0; l < 9; ++l) u.v[l] = xs_ld16(blk + 2 * l);
}
FNX_HD void xs_decode(const XIq4nl& u, const IqTabs& t, float* x) {
    const float d = xs_h2f(u.v[0]);
FNX_UNROLL
    for (int j = 0; j < 16; ++j) {
        const int q = (u.v[1 + j / 2] >> (8 * (j % 2))) & 0xFF;
        x[j] = d * t.kvalues_iq4nl[q & 0xf];
        x[j + 16] = d * t.kvalues_iq4nl[q >> 4];
    }
}

// Q5_0, 22 bytes of 32 values: d, qh (u32: bit j value j's bit 4), qs[16] (value j low nibble, j + 16 high).
// dequantize_q5_0: (q - 16) d
struct XQ50 { uint16_t v[11]; };
FNX_HD void xs_load(XQ50& u, const uint8_t* blk, int) {
    for (int l = 0; l < 11; ++l) u.v[l] = xs_ld16(blk + 2 * l);
}
FNX_HD void xs_decode(const XQ50& u, const IqTabs&, float* x) {
    const float d = xs_h2f(u.v[0]);
    const uint32_t qh = (uint32_t) u.v[1] | ((uint32_t) u.v[2] << 16);
FNX_UNROLL
    for (int j = 0; j < 16; ++j) {
        const int q = (u.v[3 + j / 2] >> (8 * (j % 2))) & 0xFF;
        const int x0 = (q & 0xf) | (((qh >> j) << 4) & 0x10), x1 = (q >> 4) | ((qh >> (j + 12)) & 0x10);
        x[j] = ((float) x0 - 16.0f) * d;
        x[j + 16] = ((float) x1 - 16.0f) * d;
    }
}

// T_Q2_0S (moe_w.cuh), 10 bytes of 32 values: the Q2_0 block's d, its half's 8 code bytes (value j: bits 2 (j % 4) of
// byte j / 4). dequantize_q2_0: (c - 1) d
struct XQ2s { uint16_t v[5]; };
FNX_HD void xs_load(XQ2s& u, const uint8_t* blk, int) {
    for (int l = 0; l < 5; ++l) u.v[l] = xs_ld16(blk + 2 * l);
}
FNX_HD void xs_decode(const XQ2s& u, const IqTabs&, float* x) {
    const float d = xs_h2f(u.v[0]);
FNX_UNROLL
    for (int j = 0; j < 32; ++j) x[j] = (float) ((int) ((u.v[1 + j / 8] >> (2 * (j % 8))) & 3) - 1) * d;
}

// a T_Q2_0S block's integer dot with a q8_1 block's 8 quant ints, as ggml's vec_dot_q2_0_q8_1 makes it for its half of
// a Q2_0 block: each 16-bit word's 8 codes to c - 1 by a byte table (even and odd codes, then unshuffled), dp4a. The
// float result is d2 * d8 * sumi there (moe.cuh q2s_dot)
FNX_HD uint32_t xs_byte_perm(uint32_t a, uint32_t b, uint32_t s) {
#if defined(__CUDA_ARCH__)
    return __byte_perm(a, b, s);
#else
    const uint64_t v = ((uint64_t) b << 32) | a;
    uint32_t r = 0;
    for (int k = 0; k < 4; ++k) r |= (uint32_t) ((v >> (8 * ((s >> (4 * k)) & 7))) & 0xFF) << (8 * k);
    return r;
#endif
}
FNX_HD int xs_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__)
    return __dp4a(a, b, c);
#else
    for (int k = 0; k < 4; ++k) c += (int) (int8_t) (a >> (8 * k)) * (int) (int8_t) (b >> (8 * k));
    return c;
#endif
}
FNX_HD int xs_q2s_sumi(const uint16_t* codes4, const int* u8) {
    int sumi = 0;
FNX_UNROLL
    for (int j = 0; j < 4; ++j) {
        const int q = codes4[j];
        const int qe = (int) xs_byte_perm(0x020100FF, 0x020100FF, (uint32_t) (q >> 0));
        const int qo = (int) xs_byte_perm(0x020100FF, 0x020100FF, (uint32_t) (q >> 2));
        const int qx = (int) xs_byte_perm((uint32_t) qe, (uint32_t) qo, 0x5140);
        const int qy = (int) xs_byte_perm((uint32_t) qe, (uint32_t) qo, 0x7362);
        sumi = xs_dp4a(u8[2 * j + 0], qx, sumi);
        sumi = xs_dp4a(u8[2 * j + 1], qy, sumi);
    }
    return sumi;
}

// value j (0..255) of a Q6_K block (210 bytes: ql[128], qh[64], scales[16], d), as dequantize_q6_K: d sc (q - 32)
FNX_HD float xs_q6k_value(const uint8_t* b, int j) {
    const int ip = j / 128, g = (j % 128) / 32, il = j % 32;
    const int ql = b[64 * ip + 32 * (g & 1) + il], qh = b[128 + 32 * ip + il];
    const int q = (int) (int8_t) (((g >= 2 ? ql >> 4 : ql) & 0xF) | (((qh >> (2 * g)) & 3) << 4)) - 32;
    const int8_t sc = (int8_t) b[192 + 8 * ip + il / 16 + 2 * g];
    const float d = xs_h2f((uint16_t) (b[208] | (b[209] << 8)));
    return d * sc * q;
}

}  // namespace fnx
