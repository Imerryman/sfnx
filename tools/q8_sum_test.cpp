// The sum of an 8-bit activation block (src/q8_sum.hpp) on the CPU: every sum that fits an fp16 keeps the bits it had, one that
// does not is the largest finite value of its sign, and a NaN stays a NaN.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

#include "../src/q8_sum.hpp"

namespace {
uint16_t bits(__half h) {
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}
int fail(const char* what, float v) {
    std::printf("q8_sum_test: FAILED: %s at %.9g\n", what, (double) v);
    return 1;
}
}  // namespace

int main() {
    long same = 0;
    for (float sign : {1.f, -1.f}) {
        for (uint32_t u = 0; u < 0x47800000u; u += 97) {   // from 0 to 65,536, every 97th float
            float v;
            std::memcpy(&v, &u, 4);
            v *= sign;
            const __half was = __float2half(v), is = fnx::q8_sum(v);
            if (std::isinf(__half2float(was)) ? __half2float(is) != sign * 65504.f : bits(is) != bits(was)) return fail("another value than before", v);
            same += !std::isinf(__half2float(was));
        }
        for (float v : {65504.f, 65519.99f, 65520.f, 1e6f, 1e30f, std::numeric_limits<float>::infinity()})
            if (__half2float(fnx::q8_sum(sign * v)) != sign * 65504.f) return fail("not the largest finite value", sign * v);
    }
    if (!std::isnan(__half2float(fnx::q8_sum(std::nanf(""))))) return fail("a NaN is lost", 0.f);
    std::printf("q8_sum_test: %ld sums with their bits, larger ones held, a NaN kept: ok\n", same);
    return 0;
}
