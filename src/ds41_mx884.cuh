// Volta qualification kernel. Include after ds41_kernels.cu in the stand-alone
// probe so mx_blk, y_blk, job layout, activation and reduction stay shared.
// No Model or command-line option selects this implementation.
#pragma once
#include "ds41_mx884_layout.hpp"

namespace fnx::ds41::mx884 {

__device__ __forceinline__ unsigned halves(unsigned packed) {
    const auto lo = static_cast<signed char>(packed);
    const auto hi = static_cast<signed char>(packed >> 8);
    const unsigned a = __half_as_ushort(__float2half_rn(float(lo)));
    const unsigned b = __half_as_ushort(__float2half_rn(float(hi)));
    return a | (b << 16);
}

__device__ __forceinline__ void unscaled(float (&d)[8], int a, int b) {
    const unsigned lo_a = halves(a), hi_a = halves(unsigned(a)>>16);
    const unsigned lo_b = halves(b), hi_b = halves(unsigned(b)>>16);
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
                   "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(lo_a), "r"(hi_a), "r"(lo_b), "r"(hi_b));
}

// One CTA handles 8 consecutive output coordinates for one group of 8
// activations. Within each warp four disjoint lane groups process four K
// blocks. The CTA therefore reproduces the 32 lane accumulators in k_ffn_gu.
// Checks refer only to the first and last output tile of each active job.
template<bool Check>
__global__ void __launch_bounds__(256) gate_up(FfnArgs a, unsigned* checks) {
    static_assert(N == 5120 && GU_KB == 160 && JOB_ROWS == 16);
    __shared__ Job jb;
    __shared__ float parts[64*33];
    if (!load_job(a,jb)) return;
    const int t0 = 8*blockIdx.z;
    if (t0 >= jb.n) return;
    const int tid = threadIdx.x, lane = tid & 31, own = operand(lane);
    const int r0 = 8*blockIdx.x, k = k_lane(tid);
    float acc[8] = {};
    unsigned attempts = 0, bad_dot = 0, bad_scale = 0;
#pragma unroll 1
    for (int b=k; b<GU_KB; b+=32) {
        const WBlk w = w_blk<W_MX>(a,jb.w,r0+own,N,b);
        YBlk y{};
        if (t0+own < jb.n) y = y_blk(a.x + (size_t)jb.y[t0+own]*GU_KB + b);
        // 32 products of signed integer codes fit exactly in FP32. Reset the
        // fragment at every exponent boundary, then apply both original scales.
        float d[8] = {};
#pragma unroll
        for (int q=0; q<8; ++q) unscaled(d,w.v[q],y.v[q]);
#pragma unroll
        for (int i=0; i<8; ++i) {
            const int ri = owner(lane,row(lane,i)), ci = owner(lane,col(lane,i));
            const float wd = __shfl_sync(FULL,w.d,ri);
            const float yd = __shfl_sync(FULL,y.d,ci);
            const float term = wd * yd * d[i];
            if constexpr (Check) {
                if (blockIdx.x == 0 || blockIdx.x+1 == gridDim.x) {
                    int sum = 0;
#pragma unroll
                    for (int q=0; q<8; ++q) {
                        const int a4 = __shfl_sync(FULL,w.v[q],ri);
                        const int b4 = __shfl_sync(FULL,y.v[q],ci);
                        sum = ggml_cuda_dp4a(a4,b4,sum);
                    }
                    ++attempts;
                    bad_dot += d[i] != float(sum);
                    bad_scale += __float_as_uint(term) != __float_as_uint(wd * yd * float(sum));
                }
            }
            acc[i] += term;
        }
    }
    if constexpr (Check) {
        if (attempts) atomicAdd(checks,attempts);
        if (bad_dot) atomicAdd(checks+1,bad_dot);
        if (bad_scale) atomicAdd(checks+2,bad_scale);
    }
#pragma unroll
    for (int i=0; i<8; ++i) parts[partial(row(lane,i),col(lane,i),k)] = acc[i];
    __syncthreads();
    const int r = tid >> 5;
#pragma unroll
    for (int c=0; c<8; ++c) {
        const float value = wsum(parts[partial(r,c,lane)]);
        if (!lane && t0+c < jb.n) a.gu[(size_t)jb.out[t0+c]*2*a.ffs+r0+r] = value;
    }
}

} // namespace fnx::ds41::mx884
