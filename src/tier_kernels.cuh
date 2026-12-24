// The cards' side of the CPU pool's mailbox (src/cpu_mailbox.hpp): publish a window's cold experts, or answer the call
// itself; before the layer's sum, wait for the answer and add the CPU's part. The decisions are src/tier_dev.hpp's
// functions (the CPU tests run the same ones); this file holds the kernels and their memory traffic. Model-agnostic:
// shapes come from the layout, picks from the router's [T][k] arrays, so ds41's engine reuses it.
//
// Ordering (the mailbox's rules): the request's head, entries and q8_1 rows are stored, then every thread fences at
// system scope (__threadfence_system) before the block's barrier and thread 0's release store of req.seq. The wait's
// thread 0 acquires resp.seq at system scope; the barrier carries that to the other threads, which read the parts with
// __ldcv (system memory lines a previous window's read left in the caches are stale).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "cpu_mailbox.hpp"
#include "tier_dev.hpp"

namespace fnx::tier {

// one call's fixed arguments: the same for the engine's life, so a captured graph replays them; the window's number
// comes from ctl[1] in device memory at run time
struct CallDev {
    void* box = nullptr;                  // the mailbox, as the card addresses it (host memory, mapped)
    cpu::MbLayout L;
    const int* ctl = nullptr;             // the window's [position, tag]
    const char* const* tab = nullptr;     // the layer's expert table on this card: a VRAM address, or null (cold)
    int call = 0, layer = 0, k = 0;       // the call's number in the window, the model's layer, picks a row
    unsigned* cnt = nullptr;              // [nexp]: the layer's picks (heat; the host reads and clears them), or null
    int* nent = nullptr;                  // the call's entries this window (0: answered itself; the wait reads it)
    unsigned long long* stats = nullptr;  // [S_N] (card 0), or null
    unsigned long long* lstats = nullptr; // [L_N] the layer's, or null
    int parts = 0;                        // the answer's parts to add up; 0: all that the layout has (1: the pool has added them up, SvcOpts::sum)
};

constexpr int PUB_THREADS = 256;   // a thread a pick: T * k <= 16 * 10 for Nano, 16 * 6 for ds41
constexpr int WAIT_BLOCKS = 4, WAIT_THREADS = 256;

__device__ __forceinline__ unsigned long long tier_clock() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) { asm volatile("st.release.sys.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// one block, after the router (topi, topw: T rows of c.k picks) and the experts' input (xq: T q8_1 rows of L.k_in,
// packed). Every pick counts towards its expert's heat. With a cold pick: the request (head, entries, rows), a system
// fence, req.seq; without: resp.seq = seq and nothing else
__global__ void __launch_bounds__(PUB_THREADS) k_tier_publish(CallDev c, const int* topi, const float* topw, int T, const uint8_t* xq) {
    // ds41 WP11b: reject before touching shared arrays or mailbox storage.
    if(T<1||T>cpu::MB_ROWS||c.k<1||c.k>32||T*c.k>PUB_THREADS||!c.L.ok()||T*c.k>c.L.max_ent){
        if(threadIdx.x==0){
            *c.nent=-1;
            if(c.stats)atomicExch(&c.stats[S_LAST_ERR],(unsigned long long)cpu::MB_ERR_ROWS);
        }
        return;
    }
    __shared__ int ex[PUB_THREADS], first[PUB_THREADS];
    __shared__ __align__(16) cpu::MbEnt ent[PUB_THREADS];
    __shared__ int s_ne, s_cold;
    const int n = T * c.k, i = threadIdx.x;
    if (i < n) {
        ex[i] = topi[i];
        ent[i] = cpu::MbEnt{};
    }
    __syncthreads();
    if (i < n) {
        first[i] = first_cold(ex, i, [&](int e) { return c.tab[e] == nullptr; });
        if (c.cnt) atomicAdd(&c.cnt[ex[i]], 1u);
    }
    __syncthreads();
    int en, rk, rows;
    if (i < n && entry_of(first, n, i, &en, &rk, &rows)) {
        if (rk == 0) {
            ent[en].expert = ex[i];
            ent[en].n = rows;
        }
        ent[en].row[rk] = (uint8_t) (i / c.k);
        ent[en].w[rk] = topw[i];
    }
    if (i == 0) {
        s_ne = entry_count(first, n);
        s_cold = cold_count(first, n);
    }
    __syncthreads();
    const int ne = s_ne;
    if(ne>c.L.max_ent){
        if(i==0){*c.nent=-1;if(c.stats)atomicExch(&c.stats[S_LAST_ERR],(unsigned long long)cpu::MB_ERR_ENTRY);}
        return;
    }
    const uint32_t seq = call_seq((uint32_t) c.ctl[1], c.call);
    const int slot = c.L.slot_of(seq);
    if (i == 0) {
        *c.nent = ne;
        if (c.stats) {
            atomicAdd(&c.stats[S_CALLS], 1ull);
            atomicAdd(&c.stats[S_PICKS], (unsigned long long) n);
            atomicAdd(&c.stats[S_COLD], (unsigned long long) s_cold);
            atomicAdd(&c.stats[S_ENTRIES], (unsigned long long) ne);
            if (ne) atomicAdd(&c.stats[S_PUBLISHED], 1ull);
        }
        if (c.lstats) {
            atomicAdd(&c.lstats[L_CALLS], 1ull);
            atomicAdd(&c.lstats[L_COLD], (unsigned long long) s_cold);
            atomicAdd(&c.lstats[L_ENTRIES], (unsigned long long) ne);
        }
    }
    if (ne == 0) {   // no cold pick: the call answers itself (the wait reads nent and returns at once)
        if (i == 0) st_release_sys(&c.L.resp(c.box, slot)->seq, seq);
        return;
    }
    cpu::MbReqHead* r = c.L.req(c.box, slot);
    const unsigned long long* es = (const unsigned long long*) ent;   // entries: sizeof(MbEnt), in 8-byte words
    unsigned long long* ed = (unsigned long long*) c.L.ent(r);
    for (int w = i; w < ne * (int) (sizeof(cpu::MbEnt) / 8); w += blockDim.x) ed[w] = es[w];
    const int4* xs = (const int4*) xq;                                 // rows: 16-byte words (q8_row % 16 == 0)
    int4* xd = (int4*) c.L.q8(r);
    const int nw = (int) ((size_t) T * c.L.q8_row() / 16);
    for (int w = i; w < nw; w += blockDim.x) xd[w] = xs[w];
    if (i == 0) {
        r->layer = (uint16_t) c.layer;
        r->nrows = (uint16_t) T;
        r->nent = (uint16_t) ne;
        r->flags = 0;
    }
    __threadfence_system();
    __syncthreads();
    if (i == 0) st_release_sys(&r->seq, seq);
}

// before the layer's sum: nothing when the call answered itself; else spin (thread 0 of each block, acquire at system
// scope) until the answer, a refusal (seq ^ MB_ABORT: ERR_ABORT) or limit_ns (ERR_TIMEOUT), then add every part's row
// for each row in resp.rows onto out (T rows, os floats apart, L.n_out values: the card's VRAM experts' sum), in part
// order; with columns, of a row's values [first, first + columns) alone. No longer than this card has flagged nothing: a
// flagged lead asks for nothing, so nothing comes. (The others do not know that, and wait their limit_ns once: then they are
// flagged themselves.) Block 0 times the wait: card 0's exposure to the CPU, by layer
__global__ void __launch_bounds__(WAIT_THREADS) k_tier_wait_add(CallDev c, int T, float* out, int os, unsigned* err, unsigned long long limit_ns, int first = 0, int columns = 0) {
    __shared__ int st;
    __shared__ uint32_t rows;
    if (*c.nent < 0 || T<1 || T>cpu::MB_ROWS) {
        if(threadIdx.x==0&&blockIdx.x==0)atomicOr(err,ERR_ABORT);
        return;
    }
    if (*c.nent == 0) return;
    const uint32_t seq = call_seq((uint32_t) c.ctl[1], c.call);
    cpu::MbRespHead* a = c.L.resp(c.box, c.L.slot_of(seq));
    if (threadIdx.x == 0) {
        const unsigned long long t0 = tier_clock();
        int s = wait_state(ld_acquire_sys(&a->seq), seq);
        const bool waited = s == W_PENDING;
        while (s == W_PENDING) {
            __nanosleep(64);
            s = wait_state(ld_acquire_sys(&a->seq), seq);
            if (s == W_PENDING && (tier_clock() - t0 > limit_ns || *static_cast<const volatile unsigned*>(err))) s = -1;
        }
        if (s == W_DONE) {
            rows = *(volatile uint32_t*) &a->rows;
        } else {
            atomicOr(err, s == W_ABORT ? ERR_ABORT : ERR_TIMEOUT);
            if (blockIdx.x == 0 && c.stats) atomicExch(&c.stats[S_LAST_ERR], s == W_ABORT ? (unsigned long long) *(volatile uint32_t*) &a->err : 0xffffull);
        }
        if (blockIdx.x == 0 && c.stats) {
            const unsigned long long dt = tier_clock() - t0;
            atomicAdd(&c.stats[S_WAIT_NS], dt);
            if (waited) atomicAdd(&c.stats[S_WAITS], 1ull);
            if (c.lstats) atomicAdd(&c.lstats[L_WAIT_NS], dt);
        }
        st = s;
    }
    __syncthreads();
    if (st != W_DONE) return;
    const int nq = (columns ? columns : c.L.n_out) / 4, parts = c.parts ? c.parts : c.L.parts;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < T * nq; idx += gridDim.x * blockDim.x) {
        const int t = idx / nq, j = first / 4 + idx - t * nq;
        if (!(rows >> t & 1u)) continue;
        float4* o = (float4*) (out + (size_t) t * os) + j;
        float4 v = *o;
        for (int p = 0; p < parts; ++p) {
            const float4 q = __ldcv((const float4*) c.L.part(a, p, t) + j);
            v.x += q.x;
            v.y += q.y;
            v.z += q.z;
            v.w += q.w;
        }
        *o = v;
    }
}

// The call of a window that adds the CPU's part to `out`, on the stream: every row whole, or the columns [first, first + columns) alone.
inline void wait_add(const CallDev& c, int T, float* out, int os, unsigned* err, unsigned long long limit_ns, cudaStream_t st, int first = 0, int columns = 0) {
    k_tier_wait_add<<<WAIT_BLOCKS, WAIT_THREADS, 0, st>>>(c, T, out, os, err, limit_ns, first, columns);
}

// a table flip between windows: entry i of two device tables (an expert's gate|up and down addresses) at once
__global__ void k_tier_set2(const char** a, const char** b, int i, const char* va, const char* vb) {
    a[i] = va;
    b[i] = vb;
}

}  // namespace fnx::tier
