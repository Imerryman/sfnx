// The sum of an 8-bit activation block's 32 values, kept beside its scale as ggml keeps it: an fp16. Past 65,504 that is
// infinite, and ggml's dots with weights that have a minimum (Q4_K, Q5_K) multiply it: infinity, then a sum between cards out of
// range, which ends the engine. Held to the largest finite value instead. Nothing bounds the values of an expert's inner product,
// silu(gate) * up; a block right behind a norm cannot get there (for Flash-Next's UD-Q4_K_XL, whose largest norm weight is
// 13.4, its sum stays under 3,900) and needs none of this. A smaller sum keeps its bits, and a NaN stays one, to be found.
#pragma once

#include <cuda_fp16.h>

namespace fnx {

__host__ __device__ __forceinline__ __half q8_sum(float sum) {
    constexpr float MOST = 65504.0f;
    return __float2half(sum > MOST ? MOST : sum < -MOST ? -MOST : sum);
}

}  // namespace fnx
