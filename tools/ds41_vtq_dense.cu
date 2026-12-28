// The staged bulk arm feeds dense fp16 tiles to the same HMMA.884 product
// used by the stock packed expert forms.
#include "../src/kernels.hpp"
#include <cuda_fp16.h>
#include <mma.h>
#include <algorithm>

#include "ggml.h"
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include "../src/pf_common.cuh"
#include "../src/xs_units.hpp"

namespace fnx {
namespace {
__device__ __forceinline__ float silu_(float x) { return x / (1.f + __expf(-x)); }
#include "../src/moe_w.cuh"
}
#include "../src/moe_mma.cuh"
namespace {
constexpr int T_VTQ_F16 = 1300;
template <> struct MmTile<T_VTQ_F16> {
    uint4 q[4];
    bool item;
    __device__ __forceinline__ void fetch(const char* we, size_t stride, int rows, int row0, int k0, int kc) {
        const int row = row0 + threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        item = u * 32 < kc;
        if (!item) return;
        const auto* src = reinterpret_cast<const uint4*>(we + size_t(row) * stride) + (k0 + u * 32) / 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = row < rows ? src[i] : make_uint4(0, 0, 0, 0);
    }

    __device__ __forceinline__ void put(int, int, __half* sw) const {
        if (!item) return;
        auto* dst = reinterpret_cast<uint4*>(sw + (threadIdx.x / MM_TPR) * MM_LD + (threadIdx.x % MM_TPR) * 32);
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = q[i];
    }
};
}

void vtq_dense_tiles(const __half* decoded, int rows, int cols, const BigJob* jobs, const int* count, int cap,
                     const __half* x, float* out, cudaStream_t st) {
    const size_t stride = size_t(cols) * sizeof(__half);
    const MoeW w{reinterpret_cast<const char*>(decoded), rows * stride, stride, rows, cols, nullptr};
    k_moe_mma<T_VTQ_F16, MM_BM><<<dim3((rows + MM_BM - 1) / MM_BM, cap), MM_THREADS, mm_smem<MM_BM>(), st>>>(w, jobs, count, x, cols, out);
}
}  // namespace fnx
