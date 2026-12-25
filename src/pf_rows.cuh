// A long prompt chunk's rows dealt out between a stage's cards (FNX_PF_HC_ROWS=2 and 3): the two halves of the ring's round, and what goes round in the second. prefill.cu's
// (which says when), and tools/pf_rows_test.cu's, which runs it all on the cards without a model. Ring: prefill.cu's Engine::PfRing
#pragma once

#include "kernels.hpp"
#include "pf_common.cuh"
#include "pf_ring_plan.hpp"
#include "pf_rows_layout.hpp"
#include "sum_direct.hpp"   // row_lo, RowPicks

namespace fnx {

// x's own rows and the last partial sum of them: finished, and not rounded once more
static __global__ void k_pfr_into(const __half2* __restrict__ in, float2* __restrict__ x, int n2) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        const float2 a = __half22float2(in[e]), b = x[e];
        x[e] = make_float2(a.x + b.x, a.y + b.y);
    }
}
// the gathered rows to where the matrices take them (x: as fp32 too, null: not)
static __global__ void k_rows_out(const __half2* __restrict__ ag, __half2* __restrict__ xh, float2* __restrict__ x, int n2) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        const __half2 v = ag[e];
        xh[e] = v;
        if (x) x[e] = __half22float2(v);
    }
}
// the rows as 8-bit blocks of 32 values and a scale each (FNX_PF_ROWS_Q8): a row its N values, then its scales
constexpr size_t ROW_Q8 = N + N / 32 * sizeof(__half);
static __global__ void k_rows_q8(const float* __restrict__ x, int blocks, int8_t* __restrict__ out) {   // a warp a block
    const int lane = threadIdx.x & 31;
    for (int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; b < blocks; b += gridDim.x * (blockDim.x / 32)) {
        const int t = b / (N / 32), k = b % (N / 32);
        const float v = x[(size_t) b * 32 + lane];
        float most = fabsf(v);
        for (int o = 16; o; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
        const float d = most / 127.0f;
        int8_t* const row = out + (size_t) t * ROW_Q8;
        row[k * 32 + lane] = most == 0.0f ? 0 : (int8_t) roundf(v / d);
        if (lane == 0) reinterpret_cast<__half*>(row + N)[k] = __float2half(d);
    }
}
static __global__ void k_rows_q8_out(const int8_t* __restrict__ in, int n, __half* __restrict__ xh, float* __restrict__ x) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) {
        const int t = e / N, i = e % N;
        const int8_t* const row = in + (size_t) t * ROW_Q8;
        const float v = __half2float(reinterpret_cast<const __half*>(row + N)[i / 32]) * (float) row[i];
        xh[e] = __float2half(v);
        if (x) x[e] = v;
    }
}
// rows' picks into words that travel beside the rows, and back
static __global__ void k_picks_in(const int* __restrict__ topi, const float* __restrict__ topw, const float* __restrict__ logits, int rows, unsigned* __restrict__ out) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < rows * PICK_W; e += gridDim.x * blockDim.x) {
        const int t = e / PICK_W, k = e % PICK_W;
        out[e] = k < TOPK ? (unsigned) topi[t * TOPK + k] : __float_as_uint(k < 2 * TOPK ? topw[t * TOPK + k - TOPK] : logits[(size_t) t * (NEXP + 1) + NEXP]);
    }
}
static __global__ void k_picks_out(const unsigned* __restrict__ in, int rows, int* __restrict__ topi, float* __restrict__ topw, float* __restrict__ logits) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < rows * PICK_W; e += gridDim.x * blockDim.x) {
        const int t = e / PICK_W, k = e % PICK_W;
        if (k < TOPK) topi[t * TOPK + k] = (int) in[e];
        else if (k < 2 * TOPK) topw[t * TOPK + k - TOPK] = __uint_as_float(in[e]);
        else logits[(size_t) t * (NEXP + 1) + NEXP] = __uint_as_float(in[e]);
    }
}
template <class Ring>
inline void pf_ring_publish(const Ring& r, unsigned seq, int step, cudaStream_t s) {
    cud(cuStreamWriteValue32((CUstream) s, (CUdeviceptr) (r.nflags + (seq & 1u) * PF_RING_STEPS + step), seq, 0), "ring flag");
}

// Append missing posts after any submitted prefix on the same stream. Older rounds
// on that stream keep their copy/flag order. No work takes this failed round's rows.
template <class Ring>
inline void pf_ring_release(const Ring& r, bool gather, unsigned seq, cudaStream_t s) {
    for (const PfRingOp& o : r.deal[gather])
        if (o.k == PfRingOp::SIGNAL) pf_ring_publish(r, seq, o.step, s);
}

// one half of a long chunk's round (pf_ring_plan.hpp pf_deal_plan) on r, its number seq. Reducing: x, C rows of N, those of the part that this card finishes (pf_ring_part)
// becoming the sum of every card's. Gathering: what this card made of those rows, which lies in ag's place for them (and in picks'), to every card, and theirs here (pf_rows_out)
template <class Ring>
inline void pf_ring_half(const Ring& r, int dev, bool gather, float* x, int C, unsigned seq, bool picks, bool q8, unsigned* err, cudaStream_t s) {
    const int set = (int) (seq & 1u);
    const size_t wide = q8 ? ROW_Q8 : N * sizeof(__half);
    auto r0 = [&](int k) { return (size_t) row_lo(C, k); };
    auto rows = [&](int k) { return row_lo(C, k + 1) - row_lo(C, k); };
    auto pairs = [&](int k) { return rows(k) * (N / 2); };
    auto copy = [&](void* dst, const void* src, size_t bytes) { ckc(cudaMemcpyPeerAsync(dst, r.next_dev, src, dev, bytes, s), "ring copy"); };
    for (const PfRingOp& o : r.deal[gather]) switch (o.k) {
        case PfRingOp::PACK: k_pfr_pack<<<grid_for((size_t) pairs(o.part)), 256, 0, s>>>((const float2*) (x + r0(o.part) * N), pairs(o.part), N / 2, N / 2, (__half2*) r.send, err); break;
        case PfRingOp::ADD:
            if (o.fin) k_pfr_into<<<grid_for((size_t) pairs(o.part)), 256, 0, s>>>((const __half2*) r.in[o.hop][set], (float2*) (x + r0(o.part) * N), pairs(o.part));
            else k_pfr_add<<<grid_for((size_t) pairs(o.part)), 256, 0, s>>>((const __half2*) r.in[o.hop][set], (const float2*) (x + r0(o.part) * N), pairs(o.part), N / 2, N / 2,
                                                                           (__half2*) r.send, err);
            break;
        case PfRingOp::SEND: copy(r.nin[o.hop][set], r.send, (size_t) rows(o.part) * N * sizeof(__half)); break;
        case PfRingOp::PASS:
            copy((char*) r.nag[set] + r0(o.part) * wide, (char*) r.ag[set] + r0(o.part) * wide, (size_t) rows(o.part) * wide);
            if (picks) copy(r.npicks[set] + r0(o.part) * PICK_W, r.picks[set] + r0(o.part) * PICK_W, (size_t) rows(o.part) * PICK_W * sizeof(unsigned));
            break;
        case PfRingOp::SIGNAL: pf_ring_publish(r, seq, o.step, s); break;
        case PfRingOp::WAIT:
            cud(cuStreamWaitValue32((CUstream) s, (CUdeviceptr) (r.flags + set * PF_RING_STEPS + o.step), seq, CU_STREAM_WAIT_VALUE_GEQ), "ring wait");
            break;
        case PfRingOp::OUT: break;   // (whoever takes them: pf_rows_out)
        default: throw std::runtime_error("prefill: a ring step of unknown kind " + std::to_string((int) o.k));
    }
    ckc(cudaGetLastError(), gather ? "rows gathered" : "rows reduced");
}
// where a card's hyper-connection read has its rows, r0 on, for round seq: there at once as fp16; as 8-bit blocks (null: the read keeps them) once pf_rows_in has made them from x, fp32
template <class Ring> inline __half* pf_rows_at(const Ring& r, unsigned seq, size_t r0, bool q8) { return q8 ? nullptr : r.ag[seq & 1u] + r0 * N; }
template <class Ring> inline void pf_rows_in(const Ring& r, unsigned seq, const float* x, size_t r0, int nr, bool q8, cudaStream_t s) {
    if (!q8) return;
    const int blocks = nr * (N / 32);
    k_rows_q8<<<grid_for((size_t) blocks * 32), 256, 0, s>>>(x, blocks, (int8_t*) r.ag[seq & 1u] + r0 * ROW_Q8);
    ckc(cudaGetLastError(), "rows in 8 bits");
}
// the gathered rows of round seq into xh, and into x as fp32 (null: not)
template <class Ring> inline void pf_rows_out(const Ring& r, unsigned seq, int C, bool q8, __half* xh, float* x, cudaStream_t s) {
    if (q8) k_rows_q8_out<<<grid_for((size_t) C * N), 256, 0, s>>>((const int8_t*) r.ag[seq & 1u], C * N, xh, x);
    else k_rows_out<<<grid_for((size_t) C * N / 2), 256, 0, s>>>((const __half2*) r.ag[seq & 1u], (__half2*) xh, (float2*) x, C * (N / 2));
    ckc(cudaGetLastError(), "gathered rows");
}
// what a card's router picked for its rows (q: from the first of them on) into its place beside them, r0 on; and every row's back out
template <class Ring> inline void pf_picks_in(const Ring& r, unsigned seq, const RowPicks& q, size_t r0, int nr, cudaStream_t s) {
    k_picks_in<<<grid_for((size_t) nr * PICK_W), 256, 0, s>>>(q.topi, q.topw, q.logits, nr, r.picks[seq & 1u] + r0 * PICK_W);
    ckc(cudaGetLastError(), "picks in");
}
template <class Ring> inline void pf_picks_out(const Ring& r, unsigned seq, int C, const RowPicks& q, cudaStream_t s) {
    k_picks_out<<<grid_for((size_t) C * PICK_W), 256, 0, s>>>(r.picks[seq & 1u], C, q.topi, q.topw, q.logits);
    ckc(cudaGetLastError(), "picks out");
}

}  // namespace fnx
