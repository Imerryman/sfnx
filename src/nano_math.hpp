// The two formulas Mistral 5 Flash computes differently from Nano (src/nano_model.hpp), for the kernels (nano_kernels.cu) and for the CPU
// test against llama.cpp's operators (tools/flash_math_test.cpp). A Nano build compiles them to what stood in the kernels before.
#pragma once

#include "nano_model.hpp"

#ifdef __CUDACC__
#define NANO_FN __host__ __device__ __forceinline__
#else
#define NANO_FN inline
#endif

namespace fnx::nano {

// what the router ranks an expert by: its score, the logit's sigmoid, plus the bias; Flash adds the bias to the logit itself. The experts
// taken are weighted by their scores in both, without the bias
NANO_FN float select_score(float logit, float score, float bias) {
    if constexpr (LOGIT_BIAS) return logit + bias;
    return score + bias;
}

// the exponent of the GDP state's decay over a token, softplus(alpha) * a with a negative a; Flash's stays within [DECAY_MIN, 0]
NANO_FN float decay_exponent(float softplus, float a) {
    const float g = softplus * a;
    if constexpr (DECAY_MIN < 0) return g < DECAY_MIN ? DECAY_MIN : g > 0.0f ? 0.0f : g;
    return g;
}

}  // namespace fnx::nano
