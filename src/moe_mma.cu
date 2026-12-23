// The prompt path's routed experts on the tensor cores (moe_mma.cuh), in an object of their own so a change to them
// recompiles in seconds.
#include "kernels.hpp"
#include "modules.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "ggml.h"
// the i-quants' grids and tables (moe_mma.cuh's IQ tiles), as __device__ arrays
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include "xs_units.hpp"

namespace fnx {

namespace {

void ck_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + __expf(-x)); }

#include "moe_w.cuh"
#include "moe_mma.cuh"

// short_jobs: the jobs of 16 rows at most in a launch of their own, for the types that have one (Unsloth's Q4_K_XL's)
template <int TYPE>
void mma_launch(const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const __half* x, float* out, cudaStream_t s, bool short_jobs = false) {
    constexpr size_t sm = mm_smem<MM_BM>();
    static_assert(sm <= 48 * 1024, "moe_mma: shared memory past the default limit");
    const dim3 grid((w.nrows + MM_BM - 1) / MM_BM, njobs_cap);
#if !FNX_NANO && !FNX_DS41
    if constexpr (TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K || TYPE == GGML_TYPE_Q5_1 || TYPE == GGML_TYPE_Q8_0)
        if (short_jobs) {
            constexpr size_t short_sm = mm_smem<MM_BM, JobSize::UpTo16>();
            k_moe_mma<TYPE, MM_BM, JobSize::UpTo16><<<grid, MM_THREADS, short_sm, s>>>(w, jobs, njobs, x, w.ncols, out);
            k_moe_mma<TYPE, MM_BM, JobSize::Over16><<<grid, MM_THREADS, sm, s>>>(w, jobs, njobs, x, w.ncols, out);
            return;
        }
#endif
    k_moe_mma<TYPE, MM_BM><<<grid, MM_THREADS, sm, s>>>(w, jobs, njobs, x, w.ncols, out);
}

void moe_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const __half* x, float* out, void* st, bool short_jobs) {
    const MoeW w{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep};
    if (w.ncols % 32) throw std::runtime_error("moe_mma: columns not in units of 32");
    cudaStream_t s = (cudaStream_t) st;
    switch (A.type) {
        case T_Q4_K: mma_launch<GGML_TYPE_Q4_K>(w, jobs, njobs, njobs_cap, x, out, s, short_jobs); break;
        case T_Q5_K: mma_launch<GGML_TYPE_Q5_K>(w, jobs, njobs, njobs_cap, x, out, s, short_jobs); break;
        case T_Q5_1: mma_launch<GGML_TYPE_Q5_1>(w, jobs, njobs, njobs_cap, x, out, s, short_jobs); break;
        case T_Q8_0: mma_launch<GGML_TYPE_Q8_0>(w, jobs, njobs, njobs_cap, x, out, s, short_jobs); break;
        case T_Q6_K: mma_launch<GGML_TYPE_Q6_K>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q5_KS: mma_launch<T_Q5_KS>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q6_KS: mma_launch<T_Q6_KS>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ3_XXS: mma_launch<GGML_TYPE_IQ3_XXS>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ2_S: mma_launch<GGML_TYPE_IQ2_S>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ4_XS: mma_launch<GGML_TYPE_IQ4_XS>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_IQ4_NL: mma_launch<GGML_TYPE_IQ4_NL>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q5_0: mma_launch<GGML_TYPE_Q5_0>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_Q2_0S: mma_launch<T_Q2_0S>(w, jobs, njobs, njobs_cap, x, out, s); break;
        case T_MXFP4: mma_launch<T_MXFP4>(w, jobs, njobs, njobs_cap, x, out, s); break;
        default: throw std::runtime_error("moe_mma: expert type " + std::to_string(A.type) + " not handled");
    }
    ck_launch("moe_mma");
}
// a chunk's C rows as jobs of the one matrix, PF_JOB rows each, the last with what is left
__global__ void k_dense_jobs(BigJob* __restrict__ jobs, int* __restrict__ njobs, int C) {
    const int j = blockIdx.x, i = threadIdx.x;
    jobs[j].y[i] = jobs[j].out[i] = j * PF_JOB + i;   // those past the last job's n are never read
    if (i) return;
    jobs[j].w = 0;
    jobs[j].n = min(PF_JOB, C - j * PF_JOB);
    if (j == 0) *njobs = (C + PF_JOB - 1) / PF_JOB;
}
}  // namespace
void dense_jobs(BigJob* jobs, int* njobs, int C, void* st) {
    k_dense_jobs<<<(C + PF_JOB - 1) / PF_JOB, PF_JOB, 0, (cudaStream_t) st>>>(jobs, njobs, C);
    ck_launch("dense_jobs");
}
void dense_mma(const Q8S& w, int rows, int cols, const BigJob* jobs, const int* njobs, int C, const uint16_t* xh, float* out, void* st) {
    if (!w.q || !w.d || cols % 32 || C < 1) throw std::runtime_error("dense_mma: a split Q8_0 matrix, its columns in units of 32, and a row or more");
    const MoeW m{(const char*) w.q, 0, (size_t) cols, rows, cols, nullptr, w.d};
    mma_launch<MM_Q8S>(m, jobs, njobs, (C + PF_JOB - 1) / PF_JOB, reinterpret_cast<const __half*>(xh), out, (cudaStream_t) st);
    ck_launch("dense_mma");
}
void moe_gate_up_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const uint16_t* xh, float* gu, void* st, bool short_jobs) {
    moe_mma(A, sa, jobs, njobs, njobs_cap, reinterpret_cast<const __half*>(xh), gu, st, short_jobs);
}
void swiglu_h16(const float* gu, int ffs, int P, uint16_t* h16, void* st) {
    k_swiglu_h16<<<(unsigned) std::min<size_t>(4096, ((size_t) P * ffs + 255) / 256), 256, 0, (cudaStream_t) st>>>(gu, ffs, P, reinterpret_cast<__half*>(h16));
    ck_launch("swiglu_h16");
}
void moe_down_mma(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const uint16_t* h16, float* part, void* st, bool short_jobs) {
    moe_mma(A, sa, jobs, njobs, njobs_cap, reinterpret_cast<const __half*>(h16), part, st, short_jobs);
}

}  // namespace fnx

FNX_CODE_MODULE
