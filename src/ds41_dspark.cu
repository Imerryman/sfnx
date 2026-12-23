// ds41_dspark.hpp's draft forward: its own kernels (the embedding gather, the row descriptors, the confidence dot, the
// Markov chain), the order of the trunk's kernels it runs, and the loader that puts DSpark on a card.
#include "ds41_dspark.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>

#include "gguf.hpp"

namespace fnx::ds41 {

namespace {

constexpr unsigned FULL = 0xffffffffu;
using Row = ds41_attn::Row;

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ds41 dspark ") + what + ": " + cudaGetErrorString(e));
}
void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("ds41 dspark ") + what + ": " + cudaGetErrorString(e));
}
void need(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("ds41 dspark " + what);
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}
__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((unsigned) b << 16); }
// a logit and its vocabulary index as one ordered key: a larger value is a larger key, and of equal values the lower
// index (the reference's argmax takes the first); 0 is below every real key
__device__ __forceinline__ unsigned long long pick_key(float v, int idx) {
    unsigned u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) u << 32) | (unsigned long long) (0xffffffffu - (unsigned) idx);
}
__device__ __forceinline__ int key_index(unsigned long long k) { return (int) (0xffffffffu - (unsigned) (k & 0xffffffffu)); }

// a pass's rows: each lane's block [anchor, noise x 4], the Q8_0 embedding row of each (the trunk's token_embd), each
// block's row descriptors (qrow: the row's own position p + 1 + i, for its rope, its K/V and its output; arow: the lane's
// main position p, the window the rows attend to with the block ahead of it), and each lane's first Markov token
__global__ void k_ds_rows(const DsLane* lanes, const DsReq* reqs, Row* qrow, Row* arow, float* emb, const uint8_t* embd, bool by_lane, int* tok) {
    const int t = blockIdx.x, l = t / DS_BLOCK, i = t % DS_BLOCK;
    const DsReq rq = reqs[l];
    const int token = i == 0 ? min(max(rq.anchor, 0), VOCAB - 1) : DS_NOISE;
    if (threadIdx.x < DS_BLOCKS) {
        const int b = threadIdx.x;
        Row r{};
        r.ring = lanes[rq.lane].ring[b];
        r.pos = rq.pos + 1 + i;
        qrow[b * DS_ROWS + t] = r;
        r.pos = rq.pos;
        arow[b * DS_ROWS + t] = r;
    }
    if (i == 0 && threadIdx.x == 0) tok[l] = token;
    const uint8_t* row = embd + (size_t) (by_lane ? (i == 0 ? l + 1 : 0) : token) * (N / 32) * 34;   // Q8_0: f16 d, then 32 int8, a block of 32
    for (int e = threadIdx.x; e < N; e += blockDim.x) {
        const uint8_t* blk = row + (size_t) (e / 32) * 34;
        const uint16_t dh = (uint16_t) (blk[0] | (blk[1] << 8));
        emb[(size_t) t * N + e] = __half2float(__ushort_as_half(dh)) * (float) (int8_t) blk[2 + e % 32];
    }
}

__global__ void k_ds_seed_rows(const DsLane* lanes, const DsSeedRow* rows, int T, Row* srow) {
    const int t = threadIdx.x;
    if (t >= T) return;
    const DsSeedRow sr = rows[t];
    for (int b = 0; b < DS_BLOCKS; ++b) {
        Row r{};
        r.ring = lanes[sr.lane].ring[b];
        r.pos = sr.pos;
        srow[b * DS_SEED_ROWS + t] = r;
    }
}

// after the head's collapse folded the last write in: h = sum_k pre[k] X[k] (hc_collapse's order), kept, and its part
// of the confidence logit, conf[0:N] . h
__global__ void __launch_bounds__(256) k_ds_conf_h(const float* R, const float* mix, const float* conf, float* h, float* conf_h) {
    __shared__ float red[8];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float* Rt = R + (size_t) t * D;
    const float* pre = mix + (size_t) t * HC_MIX + MIX_PRE;
    const float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
    float acc = 0.0f;
    for (int e = tid; e < N; e += 256) {
        float z = 0.0f;
        z += p0 * Rt[e];
        z += p1 * Rt[N + e];
        z += p2 * Rt[2 * N + e];
        z += p3 * Rt[3 * N + e];
        h[(size_t) t * N + e] = z;
        acc += conf[e] * z;
    }
    acc = wsum(acc);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += red[w];
        conf_h[t] = s;
    }
}

// the Markov chain's step i: every lane's embedding e = W_m1[tok] (BF16), then over the card's vocabulary slice
// z[v] = logits[5 l + i][v] + W_m2[v0 + v] . e (a warp a row: a lane 8 of its 256 values), written back over the logits
// (the reference's add_), and each block's best key a lane. Grid: DS_MK_BLOCKS blocks of 8 warps
__global__ void __launch_bounds__(256) k_ds_markov(const uint16_t* w1, const uint16_t* w2, float* logits, int v0, int nv, const int* tok, int L,
                                                   int i, unsigned long long* best) {
    __shared__ float e[DS_LANES][DS_MARKOV];
    __shared__ unsigned long long wb[8][DS_LANES];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int j = tid; j < L * DS_MARKOV; j += 256) e[j / DS_MARKOV][j % DS_MARKOV] = bf16f(w1[(size_t) tok[j / DS_MARKOV] * DS_MARKOV + j % DS_MARKOV]);
    __syncthreads();
    unsigned long long mine[DS_LANES];
#pragma unroll
    for (int l = 0; l < DS_LANES; ++l) mine[l] = 0ull;
    for (int v = blockIdx.x * 8 + warp; v < nv; v += gridDim.x * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(w2 + (size_t) (v0 + v) * DS_MARKOV + lane * 8);
        const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
        float w[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[2 * j] = __uint_as_float(u[j] << 16);
            w[2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u);
        }
#pragma unroll
        for (int l = 0; l < DS_LANES; ++l) {
            if (l >= L) break;
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) p += w[j] * e[l][lane * 8 + j];
            p = wsum(p);
            if (lane == 0) {
                float* z = logits + (size_t) (l * DS_BLOCK + i) * nv + v;
                const float zv = *z + p;
                *z = zv;
                mine[l] = max(mine[l], pick_key(zv, v0 + v));
            }
        }
    }
    if (lane == 0)
        for (int l = 0; l < L; ++l) wb[warp][l] = mine[l];
    __syncthreads();
    if (tid < L) {
        unsigned long long b = 0ull;
        for (int w = 0; w < 8; ++w) b = max(b, wb[w][tid]);
        best[(size_t) tid * DS_MK_BLOCKS + blockIdx.x] = b;
    }
}

// a lane's best key of step i over every card of a split head (DsMeet): two words a key, each beside its tag, as the ring's (ds41_ring.cuh)
__device__ unsigned long long meet(const DsMeet& m, const unsigned* pass, int i, int l, unsigned long long b) {
    const unsigned tag = *pass * 8u + (unsigned) i + 1u;
    const size_t at = (size_t) (i * DS_LANES + l) * RING_PEERS * 2;
    const unsigned long long t = (unsigned long long) tag << 32;
    for (int k = 1; k < m.count; ++k) {
        volatile unsigned long long* p = m.box[(m.card + k) % m.count] + at + m.card * 2;
        p[0] = t | (b >> 32);
        p[1] = t | (b & 0xffffffffull);
    }
    unsigned long long start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    for (int k = 1; k < m.count; ++k) {
        const volatile unsigned long long* p = m.box[m.card] + at + ((m.card + k) % m.count) * 2;
        for (;;) {
            const unsigned long long hi = p[0], lo = p[1];
            if ((unsigned) (hi >> 32) == tag && (unsigned) (lo >> 32) == tag) {
                b = max(b, hi << 32 | (lo & 0xffffffffull));
                break;
            }
            unsigned long long now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - start > 10000000000ull) {
                atomicOr(m.err, 1u);
                return b;
            }
        }
    }
    return b;
}

// a warp a lane: the step's token over the blocks' bests (and the other cards'), the confidence logit of the row (its h part, then
// conf[N:] . W_m1[o_i] with o_i the token before this step), and the lane's token for the next step
__global__ void k_ds_pick(const unsigned long long* best, const uint16_t* w1, const float* conf, const float* conf_h, int i, int* tok,
                          int* drafts, float* confo, DsMeet m, const unsigned* pass) {
    const int l = blockIdx.x, lane = threadIdx.x;
    unsigned long long b = 0ull;
    for (int k = lane; k < DS_MK_BLOCKS; k += 32) b = max(b, best[(size_t) l * DS_MK_BLOCKS + k]);
#pragma unroll
    for (int o = 16; o; o >>= 1) b = max(b, __shfl_xor_sync(FULL, b, o));
    const int cur = tok[l];
    float c = 0.0f;
    for (int r = lane; r < DS_MARKOV; r += 32) c += conf[N + r] * bf16f(w1[(size_t) cur * DS_MARKOV + r]);
    c = wsum(c);
    if (lane == 0) {
        if (m.count > 1) b = meet(m, pass, i, l, b);
        const int v = key_index(b);
        drafts[l * DS_BLOCK + i] = v;
        confo[l * DS_BLOCK + i] = conf_h[l * DS_BLOCK + i] + c;
        tok[l] = v;
    }
}

size_t up256(size_t b) { return (b + 255) & ~(size_t) 255; }

// the scratch's pieces in order (sizes in bytes); carve() and dspark_scratch_bytes() walk the same list
template <class F> void scratch_walk(int nv, F f) {
    const size_t R4 = sizeof(float);
    f(&DsScratch::hc, hc_scratch_floats(TMAX) * R4);
    f(&DsScratch::hc_solo, hc_scratch_floats(TMAX) * R4);
    f(&DsScratch::err, sizeof(unsigned));
    f(&DsScratch::R, (size_t) DS_ROWS * D * R4);
    f(&DsScratch::mix, (size_t) DS_ROWS * HC_MIX * R4);
    f(&DsScratch::emb, (size_t) DS_ROWS * N * R4);
    f(&DsScratch::x, (size_t) DS_ROWS * N * R4);
    f(&DsScratch::y, (size_t) DS_ROWS * N * R4);
    f(&DsScratch::xq, (size_t) DS_ROWS * Q8_ROW);
    f(&DsScratch::xq8, (size_t) DS_ROWS * N);
    f(&DsScratch::xqd, (size_t) DS_ROWS * (N / 32) * R4);
    f(&DsScratch::qr, (size_t) DS_ROWS * QLR * R4);
    f(&DsScratch::qrq, (size_t) DS_ROWS * q8_1_bytes(QLR));
    f(&DsScratch::q, (size_t) DS_ROWS * NQH * HD * R4);
    f(&DsScratch::o, (size_t) DS_ROWS * NQH * HD * R4);
    f(&DsScratch::oq, (size_t) DS_ROWS * q8_1_bytes(NQH * HD));
    f(&DsScratch::kv, (size_t) DS_ROWS * HD * R4);
    f(&DsScratch::part, ds41_attn::part_floats(DS_ROWS, NGRP) * R4);
    f(&DsScratch::z, (size_t) DS_ROWS * NGRP * OLR * R4);
    f(&DsScratch::zq, (size_t) DS_ROWS * q8_1_bytes(NGRP * OLR));
    f(&DsScratch::qrow, (size_t) DS_BLOCKS * DS_ROWS * sizeof(Row));
    f(&DsScratch::arow, (size_t) DS_BLOCKS * DS_ROWS * sizeof(Row));
    f(&DsScratch::srow, (size_t) DS_BLOCKS * DS_SEED_ROWS * sizeof(Row));
    f(&DsScratch::rlogits, (size_t) DS_ROWS * DS_NEXP * R4);
    f(&DsScratch::topw, (size_t) DS_ROWS * DS_TOPK * R4);
    f(&DsScratch::topi, (size_t) DS_BLOCKS * DS_ROWS * DS_TOPK * sizeof(int));
    f(&DsScratch::njobs, sizeof(int));
    f(&DsScratch::ncpu, sizeof(int));
    f(&DsScratch::jobs, (size_t) DS_ROWS * DS_TOPK * sizeof(Job));
    f(&DsScratch::gmask, (size_t) DS_ROWS * sizeof(unsigned));
    f(&DsScratch::counter, sizeof(unsigned));
    f(&DsScratch::egu, (size_t) DS_ROWS * DS_TOPK * 2 * FF * R4);
    f(&DsScratch::epart, (size_t) DS_ROWS * DS_TOPK * N * R4);
    f(&DsScratch::sgu, (size_t) DS_ROWS * 2 * FF * R4);
    f(&DsScratch::sh, (size_t) DS_ROWS * N * R4);
    f(&DsScratch::ehq, (size_t) DS_ROWS * DS_TOPK * q8_1_bytes(FF));
    f(&DsScratch::shq, (size_t) DS_ROWS * q8_1_bytes(FF));
    f(&DsScratch::h, (size_t) DS_ROWS * N * R4);
    f(&DsScratch::conf_h, (size_t) DS_ROWS * R4);
    f(&DsScratch::logits, (size_t) DS_ROWS * nv * R4);
    f(&DsScratch::best, (size_t) DS_LANES * DS_MK_BLOCKS * sizeof(unsigned long long));
    f(&DsScratch::tok, (size_t) DS_LANES * sizeof(int));
    f(&DsScratch::tq, (size_t) DS_SEED_ROWS * q8_1_bytes(DS_TAP_W));
    f(&DsScratch::mq, (size_t) DS_SEED_ROWS * Q8_ROW);
    f(&DsScratch::m, (size_t) DS_SEED_ROWS * N * R4);
    f(&DsScratch::skv, (size_t) DS_SEED_ROWS * HD * R4);
}

void need_lanes(int L, const char* who) {
    need(L >= 1 && L <= DS_LANES, std::string(who) + ": " + std::to_string(L) + " lanes (1.." + std::to_string(DS_LANES) + ")");
}
void need_weights(const DsparkW& w, const char* who) {
    const bool whole = w.ffs == FF && w.groups == NGRP && w.v0 == 0 && w.v1 == VOCAB;
    need(whole ? w.ring.count < 2 && w.meet.count < 2 : w.ring.count > 1 && w.meet.count == w.ring.count && w.pass && w.meet.err,
         std::string(who) + ": all of DSpark on the card, or a part and the way to the other cards");
    need(w.embd && w.markov_w1 && w.markov_w2 && w.conf && w.out_norm && w.enc_norm && w.head.q && w.fc.q, std::string(who) + ": its weights");
}

}  // namespace

size_t dspark_scratch_bytes(int nv) {
    size_t total = 0;
    scratch_walk(nv, [&](auto, size_t b) { total += up256(b); });
    return total;
}

DsScratch dspark_scratch(void* base, int nv) {
    DsScratch s;
    char* p = static_cast<char*>(base);
    need(p && (size_t) p % 256 == 0, "dspark_scratch: a 256-byte aligned base");
    scratch_walk(nv, [&](auto member, size_t b) {
        using M = std::remove_reference_t<decltype(s.*member)>;
        s.*member = reinterpret_cast<M>(p);
        p += up256(b);
    });
    return s;
}

void dspark_prepare(const DsScratch& s) {
    need(s.hc && s.hc_solo && s.err && s.counter, "dspark_prepare: a carved scratch");
    cu(cudaMemset(s.err, 0, sizeof(unsigned)), "zeroing the error word");
    cu(cudaMemset(s.counter, 0, sizeof(unsigned)), "zeroing the router's counter");
    cu(cudaMemset(s.tok, 0, DS_LANES * sizeof(int)), "zeroing the tokens");
    hc_prepare(s.hc);
    hc_prepare(s.hc_solo);
    cu(cudaStreamSynchronize(0), "zeros of the draft's scratch");
    ds41_attn::init();
}

void dspark_seed(const DsparkW& w, const DsLane* lanes, const DsSeedRow* rows, int T, const float* taps, const DsScratch& s, cudaStream_t st) {
    need(T >= 1 && T <= DS_SEED_ROWS, "dspark_seed: " + std::to_string(T) + " rows (1.." + std::to_string(DS_SEED_ROWS) + ")");
    need(lanes && rows && taps, "dspark_seed: its arguments");
    need_weights(w, "dspark_seed");
    k_ds_seed_rows<<<1, DS_SEED_ROWS, 0, st>>>(lanes, rows, T, s.srow);
    ck("seed rows");
    quantize_rows(taps, DS_TAP_W, DS_TAP_W, s.tq, nullptr, nullptr, T, st);
    dense(w.fc, DS_TAP_W, N, 1, s.tq, DS_TAP_W / 32, s.m, N, T, st);
    ds41_attn::rms(s.m, w.enc_norm, N, T, w.eps, st);
    quantize_rows(s.m, N, N, s.mq, nullptr, nullptr, T, st);
    for (int b = 0; b < DS_BLOCKS; ++b) {
        dense(w.blk[b].kv, N, HD, 1, s.mq, N / 32, s.skv, HD, T, st);
        ds41_attn::rms(s.skv, w.blk[b].kv_norm, HD, T, w.eps, st);
        ds41_attn::window_store(s.skv, s.srow + b * DS_SEED_ROWS, DS_RING, T, false, st);
    }
}

void dspark_rows(const DsparkW& w, const DsLane* lanes, const DsReq* reqs, int L, const DsScratch& s, cudaStream_t st) {
    need_lanes(L, "dspark_rows");
    need(lanes && reqs, "dspark_rows: lanes and requests");
    need_weights(w, "dspark_rows");
    const int T = L * DS_BLOCK;
    k_ds_rows<<<T, 256, 0, st>>>(lanes, reqs, s.qrow, s.arow, s.emb, static_cast<const uint8_t*>(w.embd), w.embd_by_lane, s.tok);
    ck("rows");
    hc_init(s.emb, s.R, s.mix, T, st);
}

void dspark_attention(const DsparkW& w, int b, int L, const DsScratch& s, cudaStream_t st) {
    need_lanes(L, "dspark_attention");
    need(b >= 0 && b < DS_BLOCKS, "dspark_attention: block " + std::to_string(b));
    const int T = L * DS_BLOCK, G = w.groups, cols = G * (NQH * HD / NGRP);
    const DsBlockW& B = w.blk[b];
    const Row* qr = s.qrow + b * DS_ROWS;
    const Row* ar = s.arow + b * DS_ROWS;
    // the attention boundary: the block before's FFN output folded in (block 0: hc_init's rows, the identity pre)
    HcWrite wa;
    if (b > 0) wa.y = s.y;
    HcRead ra;
    ra.norm = B.attn_norm;
    ra.xq = s.xq;
    hc_boundary(s.R, s.mix, wa, B.hc_attn, ra, nullptr, s.hc, s.err, T, w.eps, w.hc_eps, st);
    // DSparkAttention (model.py:1060-1077): q LoRA and rope at the rows' own positions; the block rows' K/V into the
    // lanes' rings at p + 1 .. p + 5; every row over the window up to p and all 5 block rows, its sink; the output's
    // inverse rope and FP8 grid; the grouped wo_a, then wo_b
    dense(B.q_a, N, QLR, 1, s.xq, N / 32, s.qr, QLR, T, st);
    ds41_attn::rms(s.qr, B.q_a_norm, QLR, T, w.eps, st);
    quantize_rows(s.qr, QLR, QLR, s.qrq, nullptr, nullptr, T, st);
    dense(B.q_b, QLR, cols, 1, s.qrq, QLR / 32, s.q, cols, T, st);
    ds41_attn::rope(s.q, qr, HD, G * GRP_H, T, false, false, st);
    dense(B.kv, N, HD, 1, s.xq, N / 32, s.kv, HD, T, st);
    ds41_attn::rms(s.kv, B.kv_norm, HD, T, w.eps, st);
    ds41_attn::window_store(s.kv, qr, DS_RING, T, false, st);
    ds41_attn::attention_window(s.q, B.sinks + w.g0 * GRP_H, ar, DS_RING, DS_BLOCK, s.part, s.o, G, T, st);
    ds41_attn::output_input(s.o, qr, G, T, false, st);
    quantize_rows(s.o, cols, cols, s.oq, nullptr, nullptr, T, st);
    dense(B.o_a, NQH * HD / NGRP, OLR, G, s.oq, cols / 32, s.z, G * OLR, T, st);
    quantize_rows(s.z, G * OLR, G * OLR, s.zq, nullptr, nullptr, T, st);
    dense(B.o_b, G * OLR, N, 1, s.zq, G * OLR / 32, s.y, N, T, st);
    if (w.ring.count > 1) stage_sum(w.ring, s.y, T, w.pass, 2 * b, st);
}

void dspark_ffn(const DsparkW& w, int b, int L, const DsScratch& s, cudaStream_t st) {
    need_lanes(L, "dspark_ffn");
    need(b >= 0 && b < DS_BLOCKS, "dspark_ffn: block " + std::to_string(b));
    const int T = L * DS_BLOCK;
    const DsBlockW& B = w.blk[b];
    // the FFN boundary and MoE.forward (model.py:891-906): 128 experts top 3, the shared expert, their sum
    HcWrite wf;
    wf.y = s.y;
    HcRead rf;
    rf.norm = B.ffn_norm;
    rf.x = s.x;
    rf.xq = s.xq;
    if (w.mx_split) rf.tq = s.xq8, rf.td = s.xqd;
    hc_boundary(s.R, s.mix, wf, B.hc_ffn, rf, nullptr, s.hc, s.err, T, w.eps, w.hc_eps, st);
    RouteOut ro;
    ro.logits = s.rlogits;
    ro.topi = s.topi + (size_t) b * DS_ROWS * DS_TOPK;
    ro.topw = s.topw;
    ro.jobs = s.jobs;
    ro.njobs = s.njobs;
    ro.gmask = s.gmask;
    ro.ncpu = s.ncpu;
    ro.counter = s.counter;
    route(B.router, s.x, ro, nullptr, T, st, DS_NEXP, DS_TOPK);
    const int cap = route_jobs_cap(T, DS_TOPK);
    if (w.mx_split) {
        experts_split(B.gu, B.dn, w.ffs, s.jobs, s.njobs, cap, cap, s.xq8, s.xqd, s.topw, B.lim_exp, s.egu, s.ehq, s.epart, N, T, st);
    } else {
        experts_gu(B.gu, w.ffs, s.jobs, s.njobs, cap, s.xq, s.topw, B.lim_exp, s.egu, s.ehq, T, st);
        experts_down(B.dn, w.ffs, s.jobs, s.njobs, cap, s.ehq, s.epart, N, T, st);
    }
    shared_expert(B.sh_gu, B.sh_dn, w.ffs, s.xq, B.lim_sh, s.sgu, s.shq, s.sh, N, T, st);
    moe_combine(s.epart, N, s.gmask, s.sh, N, s.y, N, T, st, DS_TOPK);
    if (w.ring.count > 1) stage_sum(w.ring, s.y, T, w.pass, 2 * b + 1, st);
    // (all of DSpark's experts are on the cards; cold ones would be RouteW::slot_of and a Publish, as the trunk's)
}

void dspark_block(const DsparkW& w, int b, int L, const DsScratch& s, cudaStream_t st) {
    dspark_attention(w, b, L, s, st);
    dspark_ffn(w, b, L, s, st);
}

void dspark_head(const DsparkW& w, int L, int* drafts, float* conf, const DsScratch& s, cudaStream_t st) {
    need_lanes(L, "dspark_head");
    need(drafts && conf, "dspark_head: drafts and confidences");
    const int T = L * DS_BLOCK, nv = w.v1 - w.v0;
    // forward_head (model.py:1140-1159): the last FFN's write, h = hc_pre(X, its pre), the head on rmsnorm(h, mtp.2.norm)
    HcWrite wr;
    wr.y = s.y;
    HcRead rd;
    rd.norm = w.out_norm;
    rd.xq = s.xq;
    head_collapse(s.R, s.mix, wr, rd, s.hc, s.err, T, w.eps, st);
    k_ds_conf_h<<<T, 256, 0, st>>>(s.R, s.mix, w.conf, s.h, s.conf_h);
    ck("confidence");
    dense(w.head, N, nv, 1, s.xq, N / 32, s.logits, nv, T, st);
    dspark_chain(w, L, drafts, conf, s, st);
}

void dspark_chain(const DsparkW& w, int L, int* drafts, float* conf, const DsScratch& s, cudaStream_t st) {
    need_lanes(L, "dspark_chain");
    need(drafts && conf && w.markov_w1 && w.markov_w2 && w.conf, "dspark_chain: its arguments");
    const int nv = w.v1 - w.v0;
    for (int i = 0; i < DS_BLOCK; ++i) {
        k_ds_markov<<<DS_MK_BLOCKS, 256, 0, st>>>(w.markov_w1, w.markov_w2, s.logits, w.v0, nv, s.tok, L, i, s.best);
        ck("markov");
        k_ds_pick<<<L, 32, 0, st>>>(s.best, w.markov_w1, w.conf, s.conf_h, i, s.tok, drafts, conf, w.meet, w.pass);
        ck("pick");
    }
}

void dspark_draft(const DsparkW& w, const DsLane* lanes, const DsReq* reqs, int L, int* drafts, float* conf, const DsScratch& s,
                  cudaStream_t st) {
    dspark_rows(w, lanes, reqs, L, s, st);
    for (int b = 0; b < DS_BLOCKS; ++b) dspark_block(w, b, L, s, st);
    dspark_head(w, L, drafts, conf, s, st);
}

// ---------------------------------------------------------------- the loader
void quantize_q8_0(const float* x, int64_t n, uint8_t* out) {
    for (int64_t j = 0; j < n; j += 32, out += 34) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[j + i]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const __half dh = __float2half(d);
        std::memcpy(out, &dh, 2);
        for (int i = 0; i < 32; ++i) out[2 + i] = (uint8_t) (int8_t) std::lround(x[j + i] * id);
    }
}

namespace {

float to_f32(uint32_t type, const uint8_t* p, int64_t i) {
    if (type == T_F32) {
        float f;
        std::memcpy(&f, p + 4 * i, 4);
        return f;
    }
    uint16_t u;
    std::memcpy(&u, p + 2 * i, 2);
    if (type == T_BF16) {
        const uint32_t b = (uint32_t) u << 16;
        float f;
        std::memcpy(&f, &b, 4);
        return f;
    }
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

// the Q8_0 rows [r0, r1) of a dense matrix: the file's own when Q8_0, else its values requantized
void q8_rows(const Tensor& t, int64_t r0, int64_t r1, uint8_t* out) {
    const int64_t K = t.ne[0];
    const size_t qrow = (size_t) K / 32 * 34;
    if (t.type == T_Q8_0) {
        std::memcpy(out, t.data + (size_t) r0 * qrow, (size_t) (r1 - r0) * qrow);
        return;
    }
    need(t.type == T_BF16 || t.type == T_F16 || t.type == T_F32, t.name + ": a dense type DSpark's loader reads (BF16, F16, F32, Q8_0)");
    const size_t ebytes = t.type == T_F32 ? 4 : 2;
    std::vector<float> row((size_t) K);
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t* src = t.data + (size_t) r * (size_t) K * ebytes;
        for (int64_t i = 0; i < K; ++i) row[(size_t) i] = to_f32(t.type, src, i);
        quantize_q8_0(row.data(), K, out + (size_t) (r - r0) * qrow);
    }
}

}  // namespace

void* DsparkDev::dev(size_t b) {
    void* p = nullptr;
    b = std::max<size_t>(b, 256);
    cu(cudaMalloc(&p, b), "allocating DSpark's weights");
    std::shared_ptr<void> allocation(p, [device = device_](void* q) {
        if (cudaSetDevice(device) == cudaSuccess) cudaFree(q);
    });
    allocs_.push_back(std::move(allocation));
    bytes += b;
    return p;
}

DsparkDev::~DsparkDev() = default;

DsparkDev::DsparkDev(const Gguf& ds, const Gguf& main, bool keep_q8, bool mx_split, const DsPart* part, const Q8S* head) {
    const DsPart P = part ? *part : DsPart{};
    const int ffs = (P.f1 - P.f0) * 32, G = P.g1 - P.g0, GC = NQH * HD / NGRP;
    need(P.whole() || !keep_q8, "a card's part: no rows kept on the host");
    cu(cudaGetDevice(&device_), "selecting DSpark weight owner");
    auto shape_is = [&](const Tensor& t, int64_t a, int64_t b, int64_t c) {
        need(t.ne[0] == a && t.ne[1] == b && t.ne[2] == c && t.ne[3] == 1, t.name + ": not the shape DSpark's loader is written for");
    };
    auto f32 = [&](const std::string& name, int64_t a, int64_t b = 1) -> const float* {
        const Tensor& t = ds.t(name);
        need(t.type == T_F32, name + ": F32");
        shape_is(t, a, b, 1);
        void* p = dev((size_t) (a * b) * 4);
        cu(cudaMemcpy(p, t.data, (size_t) (a * b) * 4, cudaMemcpyHostToDevice), "uploading an F32 tensor");
        return static_cast<const float*>(p);
    };
    // rows [r0, r0 + rows) of a dense matrix, of each the columns [k0, k0 + K)
    struct Cut {
        int64_t all_rows, all_K, r0, rows, k0, K;
    };
    // a dense matrix, or a cut of it, as Q8_0 in the split layout, uploaded a slab of rows at a time from several host threads, into s
    // from its row r_at (s allocated by the caller)
    auto q8s_into = [&](const Gguf& g, const std::string& name, const Cut& c, bool keep, Q8S s, int64_t r_at) {
        const Tensor& t = g.t(name);
        const int64_t rows = c.rows, K = c.K;
        shape_is(t, c.all_K, c.all_rows, 1);
        need(c.all_K % 32 == 0 && c.k0 % 32 == 0 && K % 32 == 0, name + ": rows of whole blocks");
        s.q += r_at * K;
        s.d += r_at * (K / 32);
        const size_t qrow = (size_t) c.all_K / 32 * 34;
        std::vector<uint8_t>* kept = nullptr;
        if (keep) {
            kept = &q8_host[name];
            kept->resize((size_t) rows * qrow);
        }
        const int64_t slab = std::max<int64_t>(1, std::min<int64_t>(rows, (int64_t) (64u << 20) / (int64_t) qrow));
        std::vector<uint8_t> q8((size_t) slab * qrow);
        std::vector<int8_t> qs((size_t) (slab * K));
        std::vector<uint16_t> dsc((size_t) (slab * K / 32));
        const int nt = std::max(1, std::min(16, (int) std::thread::hardware_concurrency()));
        for (int64_t r0 = 0; r0 < rows; r0 += slab) {
            const int64_t n = std::min(slab, rows - r0);
            std::vector<std::thread> th;
            for (int k = 0; k < nt; ++k)
                th.emplace_back([&, k] {
                    const int64_t a = r0 + n * k / nt, b = r0 + n * (k + 1) / nt;
                    if (a < b) q8_rows(t, c.r0 + a, c.r0 + b, q8.data() + (size_t) (a - r0) * qrow);
                });
            for (auto& x : th) x.join();
            for (int64_t r = 0; r < n; ++r)
                for (int64_t bk = 0; bk < K / 32; ++bk) {
                    const uint8_t* blk = q8.data() + (size_t) r * qrow + (size_t) (c.k0 / 32 + bk) * 34;
                    std::memcpy(&dsc[(size_t) (r * (K / 32) + bk)], blk, 2);
                    std::memcpy(&qs[(size_t) (r * K + bk * 32)], blk + 2, 32);
                }
            cu(cudaMemcpy(s.q + r0 * K, qs.data(), (size_t) (n * K), cudaMemcpyHostToDevice), "uploading Q8_0 codes");
            cu(cudaMemcpy(s.d + r0 * (K / 32), dsc.data(), (size_t) (n * K / 32) * 2, cudaMemcpyHostToDevice), "uploading Q8_0 scales");
            if (kept) std::memcpy(kept->data() + (size_t) r0 * qrow, q8.data(), (size_t) n * qrow);
        }
    };
    auto alloc_q8s = [&](int64_t rows, int64_t K) {
        Q8S s;
        s.q = static_cast<int8_t*>(dev((size_t) (rows * K)));
        s.d = static_cast<uint16_t*>(dev((size_t) (rows * K / 32) * 2));
        return s;
    };
    auto q8s_cut = [&](const Gguf& g, const std::string& name, const Cut& c, bool keep) {
        const Q8S s = alloc_q8s(c.rows, c.K);
        q8s_into(g, name, c, keep, s, 0);
        return s;
    };
    auto q8s = [&](const Gguf& g, const std::string& name, int64_t rows, int64_t K, bool keep) {
        return q8s_cut(g, name, {rows, K, 0, rows, 0, K}, keep);
    };
    // two dense matrices of the same input stacked into one split matrix (the shared expert's gate|up)
    auto stack2 = [&](const std::string& a, const std::string& b, const Cut& c) {
        const Q8S s = alloc_q8s(2 * c.rows, c.K);
        q8s_into(ds, a, c, keep_q8, s, 0);
        q8s_into(ds, b, c, keep_q8, s, c.rows);
        return s;
    };
    auto raw = [&](const Tensor& t) -> void* {
        void* p = dev(t.nbytes);
        cu(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice), "uploading a tensor");
        return p;
    };
    need(ds.has_key("general.architecture") && ds.s("general.architecture") == "dflash", "the DSpark GGUF: architecture dflash");
    const auto& fa = ds.float_array_keys();
    auto clamps = [&](const char* k) {
        auto it = fa.find(k);
        need(it != fa.end() && (int) it->second.size() == DS_BLOCKS, std::string(k) + ": one clamp a block");
        return it->second;
    };
    const std::vector<double> ce = clamps("dflash.swiglu_clamp_exp"), cs = clamps("dflash.swiglu_clamp_shexp");
    const size_t slab = (size_t) ffs * (N / 32) * 17;   // an expert's gate (or up) rows here, MXFP4; its down columns here are as many bytes
    const size_t file_slab = (size_t) FF * (N / 32) * 17, gate_at = (size_t) P.f0 * 32 * (N / 32) * 17;
    for (int b = 0; b < DS_BLOCKS; ++b) {
        DsBlockW& B = w.blk[b];
        const std::string p = "blk." + std::to_string(b) + ".";
        B.attn_norm = f32(p + "attn_norm.weight", N);
        B.q_a_norm = f32(p + "attn_q_a_norm.weight", QLR);
        B.kv_norm = f32(p + "attn_kv_a_norm.weight", HD);
        B.sinks = f32(p + "attn_sinks.weight", NQH);
        B.ffn_norm = f32(p + "ffn_norm.weight", N);
        B.hc_attn = {f32(p + "hc_attn_fn.weight", D, HC_MIX), f32(p + "hc_attn_scale.weight", 3), f32(p + "hc_attn_base.weight", HC_MIX)};
        B.hc_ffn = {f32(p + "hc_ffn_fn.weight", D, HC_MIX), f32(p + "hc_ffn_scale.weight", 3), f32(p + "hc_ffn_base.weight", HC_MIX)};
        B.q_a = q8s(ds, p + "attn_q_a.weight", QLR, N, keep_q8);
        B.q_b = q8s_cut(ds, p + "attn_q_b.weight", {NQH * HD, QLR, P.g0 * GC, G * GC, 0, QLR}, keep_q8);
        B.kv = q8s(ds, p + "attn_kv.weight", HD, N, keep_q8);
        B.o_a = q8s_cut(ds, p + "attn_output_a.weight", {NGRP * OLR, GC, P.g0 * OLR, G * OLR, 0, GC}, keep_q8);
        B.o_b = q8s_cut(ds, p + "attn_output_b.weight", {N, NGRP * OLR, 0, N, P.g0 * OLR, G * OLR}, keep_q8);
        B.router.W = f32(p + "ffn_gate_inp.weight", N, DS_NEXP);
        B.router.bias = f32(p + "exp_probs_b.bias", DS_NEXP);
        B.router.scale = 1.5f;
        B.router.slot_of = nullptr;
        const Tensor& g = ds.t(p + "ffn_gate_exps.weight");
        const Tensor& u = ds.t(p + "ffn_up_exps.weight");
        const Tensor& dn = ds.t(p + "ffn_down_exps.weight");
        need(g.type == T_MXFP4 && u.type == T_MXFP4 && dn.type == T_MXFP4, p + "experts: MXFP4");
        shape_is(g, N, FF, DS_NEXP);
        shape_is(u, N, FF, DS_NEXP);
        shape_is(dn, FF, N, DS_NEXP);
        char* gu = static_cast<char*>(dev(2 * slab * DS_NEXP));
        for (int e = 0; e < DS_NEXP; ++e) {
            cu(cudaMemcpy(gu + (size_t) e * 2 * slab, g.data + (size_t) e * file_slab + gate_at, slab, cudaMemcpyHostToDevice), "uploading an expert's gate");
            cu(cudaMemcpy(gu + (size_t) e * 2 * slab + slab, u.data + (size_t) e * file_slab + gate_at, slab, cudaMemcpyHostToDevice), "uploading an expert's up");
        }
        B.gu = {gu, 2 * slab, nullptr};
        if (P.whole()) {
            B.dn = {raw(dn), slab, nullptr};
        } else {
            char* d = static_cast<char*>(dev(slab * DS_NEXP));
            const size_t row = (size_t) (ffs / 32) * 17, file_row = (size_t) (FF / 32) * 17;
            std::vector<uint8_t> cols(slab);
            for (int e = 0; e < DS_NEXP; ++e) {
                for (int r = 0; r < N; ++r) std::memcpy(cols.data() + (size_t) r * row, dn.data + (size_t) e * file_slab + (size_t) r * file_row + (size_t) P.f0 * 17, row);
                cu(cudaMemcpy(d + (size_t) e * slab, cols.data(), slab, cudaMemcpyHostToDevice), "uploading an expert's down columns");
            }
            B.dn = {d, slab, nullptr};
        }
        if (mx_split) {
            void* tmp = nullptr;
            cu(cudaMalloc(&tmp, 2 * slab), "room to turn an expert to two planes");
            std::unique_ptr<void, void (*)(void*)> room(tmp, [](void* q) { cudaFree(q); });
            auto turn = [&](char* p, size_t bytes) {
                mx_split_planes(p, tmp, bytes / 17, 0);
                cu(cudaMemcpyAsync(p, tmp, bytes, cudaMemcpyDeviceToDevice, 0), "an expert's planes");
            };
            for (int e = 0; e < DS_NEXP; ++e) {
                turn(gu + (size_t) e * 2 * slab, 2 * slab);
                turn(static_cast<char*>(const_cast<void*>(B.dn.p)) + (size_t) e * slab, slab);
            }
            cu(cudaDeviceSynchronize(), "the experts' planes");
        }
        B.sh_gu = stack2(p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight", {FF, N, P.f0 * 32, ffs, 0, N});
        B.sh_dn = q8s_cut(ds, p + "ffn_down_shexp.weight", {N, FF, 0, N, P.f0 * 32, ffs}, keep_q8);
        B.lim_exp = (float) ce[(size_t) b];
        B.lim_sh = (float) cs[(size_t) b];
    }
    w.fc = q8s(ds, "fc.weight", N, DS_TAP_W, keep_q8);
    w.enc_norm = f32("enc.output_norm.weight", N);
    w.out_norm = f32("output_norm.weight", N);
    w.conf = f32("conf_proj.weight", N + DS_MARKOV);
    for (const char* k : {"markov_w1.weight", "markov_w2.weight"}) {
        const Tensor& t = ds.t(k);
        need(t.type == T_BF16, std::string(k) + ": BF16");
        shape_is(t, DS_MARKOV, VOCAB, 1);
    }
    w.markov_w1 = static_cast<const uint16_t*>(raw(ds.t("markov_w1.weight")));
    if (P.whole()) {
        w.markov_w2 = static_cast<const uint16_t*>(raw(ds.t("markov_w2.weight")));
    } else {   // the rows of the head's here; the kernel counts them from the vocabulary's first
        const size_t row = DS_MARKOV * sizeof(uint16_t), bytes_ = (size_t) (P.v1 - P.v0) * row;
        auto* p = static_cast<char*>(dev(bytes_));
        cu(cudaMemcpy(p, ds.t("markov_w2.weight").data + (size_t) P.v0 * row, bytes_, cudaMemcpyHostToDevice), "uploading the Markov head's rows");
        w.markov_w2 = reinterpret_cast<const uint16_t*>(p - (size_t) P.v0 * row);
    }
    const Tensor& out = main.t("output.weight");
    const Tensor& emb = main.t("token_embd.weight");
    need(out.type == T_Q8_0 && emb.type == T_Q8_0, "the trunk's head and embedding: Q8_0");
    shape_is(emb, N, VOCAB, 1);
    w.head = head ? *head : q8s_cut(main, "output.weight", {VOCAB, N, P.v0, P.v1 - P.v0, 0, N}, false);
    w.v0 = P.v0;
    w.v1 = P.v1;
    if (P.whole()) w.embd = raw(emb);   // (a part gets the pass's rows with its requests)
    w.g0 = P.g0;
    w.groups = G;
    w.ffs = ffs;
    w.mx_split = mx_split;
    cu(cudaStreamSynchronize(0), "the draft's weights");   // (copied from pageable memory: staged is not arrived)
}

}  // namespace fnx::ds41
