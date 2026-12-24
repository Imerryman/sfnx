// Two columns of a row of the experts' output as k_combine would have written them: the shared expert's, then the parts of the row's picks that lie on this card, in pick order. For the sums between the cards
// that read them as they go (k_share_sum, and ring_detail::pairs with FNX_DS41_SUM_PARTS): the same bits, and a launch less behind the experts
#pragma once
#include "ds41_kernels.hpp"
#include <cuda_runtime.h>

namespace fnx::ds41 {
__device__ __forceinline__ float2 combined(const Combine& f, int t, int w) {
    float2 acc = *reinterpret_cast<const float2*>(f.sh + (size_t) t * f.shs + 2 * w);
    const unsigned has = f.gmask[t];
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
        if (has >> k & 1u) {
            const float2 p = *reinterpret_cast<const float2*>(f.part + ((size_t) t * TOPK + k) * f.ps + 2 * w);
            acc.x += p.x, acc.y += p.y;
        }
    return acc;
}
}  // namespace fnx::ds41
