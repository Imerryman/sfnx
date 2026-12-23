// Two fp32 values a word between a stage's cards, without a tag: a stage's sums (FNX_DS41_RING=3) and the Engram rows its cards make together
// (FNX_DS41_ENGRAM_SHARE=1).
//
// A word goes with its bits inverted, so that cleared memory holds none: only two NaNs of all ones would look like that, and nothing
// that is not finite is sent. Its one reader clears it, which has to be before its next writer comes: every user of these words says
// why it is.
#pragma once
#include <cuda_runtime.h>

namespace fnx::ds41 {
// err: 1, a word never came; 2, a value that is not finite
__device__ __forceinline__ void put_pair(unsigned long long* p, float a, float b, unsigned* err) {
    if (!isfinite(a) || !isfinite(b)) atomicOr(err, 2u), a = b = 0.f;
    *static_cast<volatile unsigned long long*>(p) = ~(static_cast<unsigned long long>(__float_as_uint(b)) << 32 | __float_as_uint(a));
}
__device__ __forceinline__ float2 take_pair(unsigned long long* p, unsigned* err) {
    // 10 s of the card's clock; once a word was given up on, nothing after it can be right, and nobody waits long again
    constexpr long long WAIT = 14000000000LL, WAIT_LOST = 14000000LL;
    volatile unsigned long long* word = p;
    unsigned long long bits = *word;
    if (!bits) {
        const long long start = clock64();
        while (!(bits = *word)) {
            const long long waited = clock64() - start;
            if (waited > WAIT || (waited > WAIT_LOST && (*static_cast<const volatile unsigned*>(err) & 1u))) {
                atomicOr(err, 1u);
                return make_float2(0.f, 0.f);
            }
        }
    }
    *word = 0ull;
    bits = ~bits;
    return make_float2(__uint_as_float(unsigned(bits)), __uint_as_float(unsigned(bits >> 32)));
}
}  // namespace fnx::ds41
