// What goes through fp16 has to fit there (65,504), or it is infinite, and NaN beside a zero. Two paths read fp16: the attention on the tensor cores (ds41_attn_mma.cuh; a window's with FNX_DS41_ATTN_MMA,
// a prompt's read in bulk unless FNX_DS41_BULK_ATTN=0), and the bulk read's projections. What a file's weights allow at most is measured once, as an Engine is made, for every finite input; a path is
// refused as it is switched on, then or later (Engine::bulk_settings).
//   K = V: E4M3 codes times a power of two for every 32 values, which ends with 448 x 2^7. A row has an rms of 1 before its norm's weights: no value is more than sqrt(512) of the largest of them, turned
//     by pairs or not. (The compressed rows end at 2,688 whatever comes.) 129 in DeepSeek-V4.1-Flash-1214, UD-Q4_K_XL and UD-Q2_K_XL alike
//   a query: a row of its matrix, by its length, times an input with an rms of 1 before its norm's weights; two of them are turned into one, sqrt(2) at most. A fifth more covers the rounding of a window's
//     q8_1 input: for each of 1,280 values half a 127th of the largest, 14% of the longest input, and 0.0002 in all where a scale is too small for fp16's full precision. That input has to fit itself
//   a weight: the bulk read takes the layers' Q8_0 matrices as fp16. (Their inputs, and what it adds up in fp16, it looks at as it goes: past_f16, ds41_bulk_kernels.cu)
// Not in here: the routed experts' scales, powers of two in MXFP4. An engine stops at any sum that is not finite, whoever made it (put, ds41_ring.cuh)
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace fnx::ds41 {
constexpr float FP16_MOST = 65504.f, WINDOW_FP16 = 448.f * 128.f;
inline float largest(const float* w, int n) {   // of the absolute values; infinite where one is not finite
    float most = 0;
    for (int i = 0; i < n; ++i) most = std::isfinite(w[i]) ? std::max(most, std::fabs(w[i])) : INFINITY;
    return most;
}
inline float normed_most(const float* norm, int n) { return largest(norm, n) * std::sqrt(float(n)); }                              // a value, and the length, of a row of rms 1 times these weights
inline float query_most(float row, const float* norm, int n) { return row * normed_most(norm, n) * std::sqrt(2.f) * 1.2f; }      // row: the length of the matrix's longest
// Of a layer's own query matrix, "blk.7.attn_q_b.weight", what its norms' names begin with, "blk.7"; nothing for any other tensor (the indexer has a matrix of that name too, "blk.14.indexer.attn_q_b.weight",
// and makes its queries from the layer's normed ones: no norm of its own)
inline std::string query_layer(const std::string& name) {
    const auto at = name.find('.', 4);
    return name.compare(0, 4, "blk.") || at == std::string::npos || name.compare(at, std::string::npos, ".attn_q_b.weight") ? std::string() : name.substr(0, at);
}
struct Fp16Most {   // and the tensor that allows it
    float most = 0;
    std::string tensor;
    void add(float v, const std::string& name) {
        if (std::isnan(v)) v = INFINITY;
        if (v > most) most = v, tensor = name;
    }
};
struct Fp16Range {
    Fp16Most keys, queries, weights;
    void add(const Fp16Range& o) { keys.add(o.keys.most, o.keys.tensor), queries.add(o.queries.most, o.queries.tensor), weights.add(o.weights.most, o.weights.tensor); }
};
// window: the attention of a window on the tensor cores; bulk: a prompt read in bulk; bulk_attention: with its attention there, too
inline void need_fp16(const Fp16Range& r, bool window, bool bulk, bool bulk_attention) {
    const auto need = [](const Fp16Most& m, float limit, const char* what, const char* off) {
        if (!(m.most <= limit))
            throw std::runtime_error(std::string("ds41: ") + what + " could be as much as " + std::to_string(m.most) + " with " + m.tensor + ", and fp16 takes " + std::to_string(int(limit)) + " there: this file needs " + off);
    };
    if (window) need(r.keys, WINDOW_FP16, "K = V", "FNX_DS41_ATTN_MMA=0"), need(r.queries, FP16_MOST, "a query or its input", "FNX_DS41_ATTN_MMA=0");
    if (bulk) need(r.weights, FP16_MOST, "a weight", "FNX_DS41_BULK_ROWS=0");
    if (bulk && bulk_attention) need(r.keys, WINDOW_FP16, "K = V", "FNX_DS41_BULK_ATTN=0"), need(r.queries, FP16_MOST, "a query or its input", "FNX_DS41_BULK_ATTN=0");
}
}  // namespace fnx::ds41
