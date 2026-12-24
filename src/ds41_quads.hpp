// Four fp32 values a word, rounded: for the sums between the cards (FNX_DS41_SUM_QUADS, ds41_ring.cuh) and the CPU pool's answers (FNX_DS41_ANSWER_QUADS, cpu_pool.cpp). Plain C++, the same bits on both sides.
//
// Each value is a whole number of 14 bits with its sign, counted in steps of 2^-13 of the power of two above the largest of the four. So the error is half a step at most (a whole one where rounding up would
// leave the range), 2^-13 of that largest value or less. The power is 2^-32 to 2^31, in six bits; the top bit of either half is always set, so no word has a half of zeros.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef __CUDACC__
#define QUAD_FN __host__ __device__ __forceinline__
#else
#define QUAD_FN inline
#endif

namespace fnx::ds41 {
QUAD_FN float quad_power(int e) {   // 2^e, -126 <= e <= 127
    const unsigned bits = unsigned(e + 127) << 23;
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}
QUAD_FN int quad_above(float most) {   // e: most < 2^e, -32 at least
#ifdef __CUDA_ARCH__
    const unsigned bits = __float_as_uint(most);
#else
    unsigned bits;
    std::memcpy(&bits, &most, 4);
#endif
    const int e = int(bits >> 23) - 126;
    return e < -32 ? -32 : e;
}
constexpr float QUAD_LIMIT = 2147483648.f;
QUAD_FN bool quad_holds(float a, float b, float c, float d) { return fabsf(a) < QUAD_LIMIT && fabsf(b) < QUAD_LIMIT && fabsf(c) < QUAD_LIMIT && fabsf(d) < QUAD_LIMIT; }   // (no for what is not finite)
QUAD_FN unsigned long long quad_word(float a, float b, float c, float d) {   // of values that it holds
    const int e = quad_above(fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d))));
    const float up = quad_power(13 - e);
    const auto whole = [&](float f) { const int q = int(rintf(f * up)); return unsigned(q > 8191 ? 8191 : q < -8191 ? -8191 : q) & 0x3fffu; };   // (so a word that is read and written again stays as it is)
    const unsigned p = unsigned(e + 32), lo = whole(a) | whole(b) << 14 | (p & 7u) << 28 | 1u << 31, hi = whole(c) | whole(d) << 14 | (p >> 3) << 28 | 1u << 31;
    return static_cast<unsigned long long>(hi) << 32 | lo;
}
QUAD_FN float quad_step(unsigned long long bits) { return quad_power(int((unsigned(bits) >> 28 & 7u) + (unsigned(bits >> 32) >> 28 & 7u) * 8u) - 45); }
QUAD_FN float quad_value(unsigned long long bits, int k, float step) { return float(int(unsigned(bits >> (k & 2) * 16) << (k & 1 ? 4 : 18)) >> 18) * step; }   // the k-th of the four
}  // namespace fnx::ds41
