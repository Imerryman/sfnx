// What the attention on the tensor cores (ds41_attn_mma.cuh: a window's with FNX_DS41_ATTN_MMA, a prompt's read in bulk) needs of a file: it reads K = V and the queries as fp16, and what does not fit
// there is infinite, with NaN for a zero beside it. The bounds hold for every finite input, so a file is let in or refused once, as its Engine is made.
//   K = V: E4M3 codes times a power of two for every 32 values, which ends with 448 x 2^7. A row has an rms of 1 before its norm's weights: no value is more than sqrt(512) of the largest of them,
//     turned by pairs or not. (The compressed rows end at 2,688 whatever comes.)
//   a query: a row of its matrix, by its length, times an input that has an rms of 1 before its norm's weights; two of them are turned into one, sqrt(2) at most. A fifth more covers the rounding:
//     15% if the input is a window's q8_1 row, 0.1% if both are fp16 as in the bulk read. There the input and the weights have to fit, too.
// DeepSeek-V4.1-Flash-1214, UD-Q4_K_XL and UD-Q2_K_XL alike: K = V 129 of 57,344
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace fnx::ds41 {
constexpr float WINDOW_FP16 = 448.f * 128.f, QUERY_FP16 = 65504.f;
inline float largest(const float* w, int n) {   // of the absolute values; infinite where one is not finite
    float most = 0;
    for (int i = 0; i < n; ++i) most = std::isfinite(w[i]) ? std::max(most, std::fabs(w[i])) : INFINITY;
    return most;
}
inline float normed_most(const float* norm, int n) { return largest(norm, n) * std::sqrt(float(n)); }   // a value, and the length, of a row of rms 1 times these weights
// the largest number of W x: the queries, x, or a weight (none is larger than its row is long). row: longest_row() of W
inline float query_most(float row, const float* norm, int n) {
    const float x = normed_most(norm, n);
    return std::max({row * x * std::sqrt(2.f) * 1.2f, x, row});
}
inline void need_fp16(const std::string& tensor, float most, float limit) {
    if (!(most <= limit))
        throw std::runtime_error("ds41: with " + tensor + " the attention on the tensor cores could meet values of " + std::to_string(most) + ", and it takes " + std::to_string(int(limit)) +
                                 ": this file needs FNX_DS41_ATTN_MMA=0 and FNX_DS41_BULK_ATTN=0");
}
}  // namespace fnx::ds41
