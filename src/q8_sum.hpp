// The sum of an 8-bit activation block's 32 values, kept beside its scale as ggml keeps it: an fp16, whose largest finite value is 65,504 and which is
// infinite from 65,520 on. ggml's dots with weights that have a minimum (Q4_K, Q5_K) multiply it: infinity, then a sum between cards out of range, which
// ends the engine. Held to the largest finite value instead. Nothing bounds the values of an expert's inner product, silu(gate) * up. A block right behind
// a norm needs none of this: the largest weight in any norm of Flash-Next's UD-Q4_K_XL is 13.375 (output_hc_norm.weight, read from the file), and 32 of
// the 2,560 values such a norm leaves add up to 13.375 * sqrt(32) * sqrt(2560) = 3,829 at most. Qwen3.8-27B's and 35B-A3B's experts and gates go through
// it as well. A smaller sum keeps its bits, and a NaN stays one, to be found.
#pragma once

#include <cuda_fp16.h>

namespace fnx {

__host__ __device__ __forceinline__ __half q8_sum(float sum) {
    constexpr float MOST = 65504.0f;
    return __float2half(sum > MOST ? MOST : sum < -MOST ? -MOST : sum);
}

}  // namespace fnx
