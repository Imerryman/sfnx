#include "q_share.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace fnx {
namespace {

// block (own head, row t): the head's q into every other card's rows; the last block then says so and waits for the others.
// The protocol is the selection lists' (qsa.cuh qx_wait): the writes, a system fence, the block's barrier, the flag
__global__ void __launch_bounds__(HD) k_q_swap(QShare s, const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int i = threadIdx.x, c = s.card, h = qhead_lo(NCARD, c) + blockIdx.x, t = blockIdx.y;
    const size_t at = ((size_t) t * NQH + h) * 2 * HD + i;
    const float v = s.qg[c][at];
#pragma unroll
    for (int g = 1; g < NCARD; ++g) s.qg[(c + g) % NCARD][at] = v;
    __threadfence_system();
    __shared__ bool last;
    __syncthreads();
    unsigned* count = s.flags[c] + NCARD;
    if (i == 0) last = atomicAdd(count, 1u) == gridDim.x * gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    if (i == 0) *count = 0u;
    if (i >= NCARD || i == c) return;
    *(volatile unsigned*) (s.flags[i] + c) = tag;
    const long long t0 = clock64();
    while (*(const volatile unsigned*) (s.flags[c] + i) != tag)
        if (clock64() - t0 > 4000000000LL) {
            atomicOr(s.err, 1u);
            break;
        }
    __threadfence_system();
}

}  // namespace

void q_swap(const QShare& s, int T, const unsigned* tag, int call, void* st) {
    if (NCARD < 2 || T < 1 || T > MAXT || call < 0 || call >= RING_CALLS) throw std::runtime_error("q_swap: " + std::to_string(T) + " rows, call " + std::to_string(call));
    k_q_swap<<<dim3(qhead_hi(NCARD, s.card) - qhead_lo(NCARD, s.card), T), HD, 0, (cudaStream_t) st>>>(s, tag, call);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("q_swap: ") + cudaGetErrorString(e));
}

}  // namespace fnx
