// The Engine (engine.hpp) for Qwen3.8-Flash-Next: its layers, its embeddings and its expert arena; what both models'
// engines share is engine_common.cu's (engine_parts.hpp).
#include <cstdlib>
#include "engine.hpp"
#include "modules.hpp"
#include "engine_parts.hpp"
#include "env.hpp"
#include "peer_probe.hpp"
#include "pipe.cuh"          // ds41 WP5b
#include "pipe_remote.hpp"   // ds41 WP5b
#include "pass_watch.hpp"
#include "kv_capacity.hpp"

#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace fnx {


namespace {
const KvLayerSlots& kv_layers() {
    static const KvLayerSlots layout{procs() ? local_stage().lo : 0, procs() ? local_stage().hi : NL, !remote_next()};
    return layout;
}
size_t process_kvp_page(int c, bool q8) { return (size_t) kv_layers().count() * kvp_slot(c, q8); }
size_t process_kvp_page(int c) { return process_kvp_page(c, kv_q8()); }
// page-locked, mapped and portable: every card reads it in place, at the same address as the host's (UVA)
template <typename T> T* hmapped(size_t n) {
    void* p = nullptr;
    const cudaError_t e = cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped);
    if (e != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("cudaHostAlloc (mapped) of ") + std::to_string(n * sizeof(T)) + " bytes: " + cudaGetErrorString(e));
    }
    own_pinned(p);
    void* dp = nullptr;
    ck(cudaHostGetDevicePointer(&dp, p, 0), "mapped pointer");
    if (dp != p) throw std::runtime_error("mapped host memory has another address on the cards (no UVA): FNX_NGRAM=disk needs it");
    return (T*) p;
}

// layer 1's n-gram rows from the host once it says they are there (*flag == the window's tag, ctl[1]). The host's
// failure (want ^ NGRAM_ABORT) and a flag that never comes in NGRAM_WAIT_S set the window's error bits (64, 32) and
// leave the rows unread: the window runs on to its end and verify throws
__global__ void ngram_wait_copy_k(const volatile unsigned* flag, const int* ctl, const volatile float* src, float* dst, int n,
                                  unsigned* err) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const unsigned want = (unsigned) ctl[1];
        unsigned long long t0, t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        ok = 0;
        for (;;) {
            // acquire at system scope: the rows the host wrote before its release store are visible to this thread,
            // and the __syncthreads below carries that to the block's other threads
            unsigned f;
            asm volatile("ld.acquire.sys.u32 %0, [%1];" : "=r"(f) : "l"(flag) : "memory");
            if (f == want) {
                ok = 1;
                break;
            }
            if (f == (want ^ NGRAM_ABORT)) {
                atomicOr(err, 64u);
                break;
            }
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            if (t - t0 > NGRAM_WAIT_S * 1000000000ull) {
                atomicOr(err, 32u);
                break;
            }
            __nanosleep(256);
        }
    }
    __syncthreads();
    if (!ok) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
}  // namespace

// ---- ds41 WP5b: the hand-off between two processes' stages (pipe.hpp FNX_LAYERS, pipe.cuh). The first stage's cards
// after its last layer: the pending FFN write folded into R exactly as the next layer's hc read folds it (hc.cuh rprime,
// the same arithmetic: R + bo 2 sigmoid(inj / HC) by one fma), then each card sends its share of the rows; the last
// stage's cards take all the rows into R before their first layer, which reads them with nothing pending. Windows pass
// the number in device memory (a graph's), prompt chunks by value
namespace {
__device__ __forceinline__ float pipe_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__global__ void k_pipe_fold(float* R, const float* bo, const float* inj) {
    const int t = blockIdx.y;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < D; e += gridDim.x * blockDim.x) {
        const int c = e / N, i = e % N;
        float r = R[(size_t) t * D + e];
        r = fmaf(bo[(size_t) t * N + i], 2.0f * pipe_sigm(inj[t * HC + c] / (float) HC), r);
        R[(size_t) t * D + e] = r;
    }
}
PipeRow pipe_rows_of(float* R) {
    PipeRow r;
    r.add(R, D * (int) sizeof(float), (long long) D * (long long) sizeof(float));
    return r;
}
}  // namespace
void pipe_out(float* R, const float* bo, const float* inj, int T, const PipeLink& L, int c, const int* seqp, unsigned seq, unsigned* count,
              cudaStream_t st) {
    k_pipe_fold<<<dim3((D + 255) / 256, T), 256, 0, st>>>(R, bo, inj);
    ck(cudaGetLastError(), "pipe fold");
    pipe_send(L, PIPE_BY_NUMBER, pipe_rows_of(R), c, T, seqp, seq, count, st);
}
void pipe_in(float* R, int T, const PipeLink& L, const int* seqp, unsigned seq, unsigned* err, cudaStream_t st) {
    pipe_recv(L, PIPE_BY_NUMBER, pipe_rows_of(R), T, seqp, seq, err, st);
}
// ---- end ds41 WP5b

// a window's sum (bo_a, bo_f: rows of N) across the cards, around the ring or straight to every card (FNX_RING_DIRECT)
static void card_sum(CardBuf& b, float* x, int T, const unsigned* tag, int call, const RingMoe& m = {}) {
    if (b.direct.in) sum_direct(b.direct, x, T, call, b.st, m);
    else ring_sum(b.ring, x, T, tag, call, b.st, m);
}
// a window's hyper-connection read into b.mixed and b.xq, by this card alone or shared by the cards (FNX_HC_SHARE)
static void hc_mix(CardBuf& b, float* R, const float* bo, const float* inj_prev, const float* norm, const Q8S& down, const Q8S& up, const uint16_t* inj,
                   bool inj_q8, float eps, float* inject, int T, const unsigned* tag, int call) {
    if (b.hc_share.in && T >= hc_share_rows()) hc_read_shared(R, bo, inj_prev, norm, down, up, inj, inj_q8, eps, b.mixed, inject, b.hcs, b.ring.err, T, b.hc_share, tag, call, b.st, b.xq);
    else hc_read(R, bo, inj_prev, norm, down, up, inj, inj_q8, eps, b.mixed, inject, b.hcs, b.ring.err, T, b.st, b.xq);
}

Engine::Engine(Model& m, int max_ctx, int lanes) : m_(m), max_ctx_(max_ctx) {
    // the 27B build's settings: this Flash-Next engine has none of what they set, so one given is a mistake, not a
    // run of the default
    for (const char* k : {"FNX_PF_SKIP", "FNX_PF_SKIP_CONFIRM", "FNX_PF_SCORE_MIB", "FNX_PF_WINDOWS", "FNX_PF_SCORES",
                          "FNX_KV_PAGES", "FNX_KV_RESERVE_MIB"})
        if (std::getenv(k)) throw std::runtime_error(std::string(k) + " is the 27B's: Flash-Next has nothing it sets");
    if (!m.ple_rows) throw std::runtime_error("Engine: the model has no n-gram rows (a Load::HOLD model runs no engine)");
    if (ngram_late()) {   // as the engine is made, so a box that cannot map them refuses at start, not at a first token
        h_.ngram_late = hmapped<float>((size_t) MAXT * N);
        h_.ngram_flag = hmapped<unsigned>(1);
    }
    // the rotary's scaling (choose_rope, src/rope.hpp): the model's own YaRN, FNX_ROPE_SCALE / FNX_YARN_ORIG_CTX, or
    // both when they agree; set once here, before any graph capture. Positions past what the rotary covers have angles
    // the model never saw, so a context past that is refused here rather than served
    rope_.base = m_.rope_base;
    long long env_orig = 0;
    if (std::getenv("FNX_YARN_ORIG_CTX")) {
        env_orig = env_int("FNX_YARN_ORIG_CTX", 0);
        if (env_orig <= 0 || env_orig > INT32_MAX)
            throw std::runtime_error("FNX_YARN_ORIG_CTX: want a trained context length from 1 to " + std::to_string(INT32_MAX) + ", got " +
                                     std::to_string(env_orig));
    }
    const RopeChoice rc = choose_rope(m_.yarn_factor, m_.yarn_orig, m_.ctx_train, std::getenv("FNX_ROPE_SCALE") ? rope_scale() : -1.0, env_orig);
    if (max_ctx > rc.limit)
        throw std::runtime_error("context " + std::to_string(max_ctx) + " is past the " + std::to_string(rc.limit) + " the rotary covers (" +
                                 (rc.S ? "trained " + std::to_string(rc.orig) + " x YaRN " + std::to_string(rc.S)
                                       : "the model's trained length; FNX_ROPE_SCALE=S (--rope-scale S) covers trained x S") +
                                 ")");
    if (rc.S) {
        rope_ = yarn_rope(m_.rope_base, rc.orig, rc.S, NROT);
        std::fprintf(stderr, "fnx: rope scaling YaRN x%.4f%s: n_ctx_orig %lld, pairs %.0f..%.0f of %d blended, mscale %.4f\n", rc.S,
                     rc.from_model ? " (the model's own)" : "", rc.orig, rope_.c_low, rope_.c_high, NROT / 2, rope_.mscale);
        if (!rc.from_model && max_ctx <= m_.ctx_train)
            std::fprintf(stderr, "fnx: note: context %d is within the trained %d: the scaling changes every position's rotary "
                         "and no length needs it\n", max_ctx, m_.ctx_train);
    }
    const long long pf_rows = env_int("FNX_PF_ROWS", pf_c_);
    if (pf_rows < MAXT || pf_rows > 8192 || pf_rows % MAXT)
        throw std::runtime_error("FNX_PF_ROWS: a multiple of " + std::to_string(MAXT) + " from " + std::to_string(MAXT) + " to 8192, got " +
                                 std::to_string(pf_rows));
    pf_c_ = (int) pf_rows;
    hc1_rows();   // FNX_HC1 checked now, not at the first hc read (inside a graph capture)
    pf_jobs_ = pf_c_ * TOPK / PF_JOB + NEXP;   // jobs of up to PF_JOB pairs per expert, at most
    set_prompt_rows(pf_c_);
    lanes_param_ = std::max(lanes, 1);   // ds41 WP5b: the last of two processes makes its engine with the same
    const int extra_pages = (std::max(lanes, 1) - 1) * lane_block_pages();
    // the paged K/V pool: pages for the whole context (one more for the block a position past the last one needs)
    // and the extra lanes' blocks. Keep the full-layer f16 byte budget: int8 rows and process-local slots buy more
    // context pages in those bytes. Both processes budget for the larger slot count, so the smaller stage keeps
    // only positions the other can use. With no remote stage this is the old f16/int8 ratio.
    int ctx_pages = max_ctx / KVP_POS + 2;
    if (kv_q8() || procs()) {
        double ratio = 1e9;
        const KvLayerSlots& k = kv_layers();
        const int slots = kv_pipeline_slots(k.lo, k.hi);
        for (int cc = 0; cc < NCARD; ++cc)
            ratio = std::min(ratio, (double) kvp_page(cc, false) / ((size_t) slots * kvp_slot(cc, kv_q8())));
        ctx_pages = kv_context_pages(max_ctx, KVP_POS, ratio);
    }
    int n_pages = ctx_pages + extra_pages;
    if (procs())
        std::fprintf(stderr, "fnx: pipeline: K/V %d slots/page, %d context pages (%d positions), %d pages/lane block, %zu bytes/page/card\n",
                     kv_layers().count(), ctx_pages, ctx_pages * KVP_POS, lane_block_pages(), process_kvp_page(0) * sizeof(uint16_t));
    {   // before a card waits for another one, and before what is free on them is counted
        const auto t0 = std::chrono::steady_clock::now();
        int kernels = 0;
        size_t most = 0;
        for (const CardW& w : m.cards) ck(cudaSetDevice(w.dev), "cudaSetDevice"), kernels = load_modules(), most = std::max(most, modules_took.of(w.dev));
        std::fprintf(stderr, "fnx: %d kernels ahead on each of %d cards, %zu MiB a card, in %.0f ms\n", kernels, NCARD, most >> 20,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        for (const std::string& k : left_out(program_kernels(), code_modules()))
            std::fprintf(stderr, "fnx: a source file with kernels has no FNX_CODE_MODULE at its end: %s and its others are loaded in service, each at its first launch (src/modules.hpp)\n", k.c_str());
    }
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m.cards[c];
        CardBuf* b = new CardBuf();
        b->dev = w.dev;
        ck(cudaSetDevice(w.dev), "cudaSetDevice");
        for (int p = 0; p < NCARD; ++p)
            if (p != c) {
                const cudaError_t e = cudaDeviceEnablePeerAccess(p, 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) ck(e, "peer access");
                cudaGetLastError();
            }
        ck(cudaStreamCreateWithFlags(&b->st, cudaStreamNonBlocking), "stream");
        own_stream(b->st);
        ck(cudaStreamCreateWithFlags(&b->st2, cudaStreamNonBlocking), "stream");
        own_stream(b->st2);
        ck(cudaEventCreateWithFlags(&b->fork, cudaEventDisableTiming), "event");
        own_event(b->fork);
        ck(cudaEventCreateWithFlags(&b->join, cudaEventDisableTiming), "event");
        own_event(b->join);
        ck(cudaEventCreate(&b->ev0), "event");
        own_event(b->ev0);
        ck(cudaEventCreate(&b->ev1), "event");
        own_event(b->ev1);
        const int P = MAXT * TOPK, ffs = w.ff1 - w.ff0;
        b->R = dalloc<float>((size_t) MAXT * D);
        b->mixed = dalloc<float>((size_t) MAXT * N);
        b->bo_a = dalloc<float>((size_t) MAXT * N);
        b->bo_f = dalloc<float>((size_t) MAXT * N);
        b->inj_a = dalloc<float>(MAXT * HC);
        b->inj_f = dalloc<float>(MAXT * HC);
        b->hcs = dalloc<float>(hc_scratch_floats(MAXT));
        if (const int g = hc_prepare(b->hcs); g < hc_blocks())
            std::fprintf(stderr, "fnx: card %d: %d SMs: the hc read runs its %d blocks of work on %d\n", c, g, hc_blocks(), g);
        if (std::getenv("FNX_HC_BAR_WRAP")) {
            const long long n = env_int("FNX_HC_BAR_WRAP", 0);
            if (n <= 0 || n > 0xffffffffLL) throw std::runtime_error("FNX_HC_BAR_WRAP: want a barrier count > 0, got " + std::to_string(n));
            hc_preset_barrier(b->hcs, (unsigned) n);
        }
        b->xq = dalloc<uint8_t>((size_t) P * q8_1_bytes(N));
        b->qkvz = dalloc<float>((size_t) MAXT * (w.conv_ch() + w.nv() * HS));
        b->ab = dalloc<float>((size_t) MAXT * 2 * w.nv());
        b->gdn_scratch = dalloc<float>(gdn_scratch_floats(w.nv()));
        b->qg = dalloc<float>((size_t) MAXT * NQH * 2 * HD);
        b->k = dalloc<float>((size_t) MAXT * NKVH * HD);
        b->v = dalloc<float>((size_t) MAXT * NKVH * HD);
        b->att = dalloc<float>((size_t) MAXT * w.nq * HD);
        b->att_part = dalloc<float>(attn_scratch_floats(w.nq));
        b->logits = dalloc<float>((size_t) MAXT * (NEXP + 1));
        b->topw = dalloc<float>(P);
        b->topi = dalloc<int>(P);
        b->njobs = dalloc<int>(2);
        b->jobs_gu = dalloc<Job>(P + 1);
        b->jobs_dn = dalloc<Job>(P + 1);
        for (int T = 1; T <= MAXT; ++T) {
            Job j{};
            j.w = 0;
            j.n = T;
            for (int t = 0; t < T; ++t) { j.y[t] = t; j.out[t] = t; }
            b->dense[T] = dalloc<Job>(1);
            ck(cudaMemcpy(b->dense[T], &j, sizeof j, cudaMemcpyHostToDevice), "dense job");
        }
        if (w.ec.n_slots) b->cache_list = dalloc<int>(1 + P);
        b->gu = dalloc<float>((size_t) (P + MAXT) * 2 * ffs);
        b->part = dalloc<float>((size_t) (P + MAXT) * N);
        b->sh_gu = dalloc<float>((size_t) MAXT * 2 * ffs);
        b->sh_hq = dalloc<uint8_t>((size_t) MAXT * q8_1_bytes(ffs));
        b->sh_hf = dalloc<float>((size_t) MAXT * ffs);
        b->y32 = dalloc<float>((size_t) MAXT * w.nv() * HS);
        if (!std::getenv("FNX_NO_TWIN")) {
            // the split twins: xq's rows of n <= N columns sit at r q8_1_bytes(n), so r n < P N
            q8_twin(b->xq, (size_t) P * q8_1_bytes(N), dalloc<int8_t>((size_t) P * N), dalloc<float>((size_t) P * N / 32));
            q8_twin(b->sh_hq, (size_t) MAXT * q8_1_bytes(ffs), dalloc<int8_t>((size_t) MAXT * ffs), dalloc<float>((size_t) MAXT * ffs / 32));
            for (const void* q : {(const void*) b->xq, (const void*) b->sh_hq}) own([q] { q8_untwin(q); });
        }
        b->ple_emb = dalloc<float>((size_t) MAXT * N);
        b->ple_key = dalloc<float>((size_t) 3 * MAXT * D);   // key, then room for gated and normalized rows
        b->ple_val = dalloc<float>((size_t) MAXT * N);
        b->head_logits = dalloc<float>((size_t) MAXT * (w.v1 - w.v0));
        b->best_v = dalloc<float>(MAXT);
        b->best_i = dalloc<int>(MAXT);
        b->am_keys = dalloc<unsigned long long>(MAXT);
        if (c == 0 && env_flag("FNX_PREFETCH_PROBE")) {
            b->probe_logits = dalloc<float>((size_t) MAXT * NEXP);
            b->probe_guess = dalloc<int>((size_t) NL * MAXT * TOPK);
            b->probe_cnt = dalloc<unsigned long long>(7);
        }
        if (c == 0 && env_flag("FNX_ROUTE_COUNT")) {
            b->route_cnt = dalloc<unsigned>((size_t) 2 * NL * NEXP);
            ck(cudaMemset(b->route_cnt, 0, (size_t) 2 * NL * NEXP * sizeof(unsigned)), "route counts");
        }
        if (const long long tr = env_int("FNX_ROUTE_TRACE", 0); c == 0 && tr > 0) {
            b->route_trace_cap = (unsigned long long) tr * 1000000ull;
            void* hp = nullptr;   // in mapped host memory: no VRAM for it
            ck(cudaHostAlloc(&hp, b->route_trace_cap * sizeof(unsigned), cudaHostAllocMapped), "route trace");
            own_pinned(hp);
            b->route_trace = (unsigned*) hp;
            b->route_trace_len = dalloc<unsigned long long>(1);
            ck(cudaMemset(b->route_trace_len, 0, sizeof(unsigned long long)), "route trace");
        }
        b->S.assign(NL, nullptr);
        b->chist.assign(NL, nullptr);
        b->snap.assign(NL, nullptr);
        b->hsnap.assign(NL, nullptr);
        b->kc.assign(NL, nullptr);
        b->vc.assign(NL, nullptr);
        b->qsa_ring.assign(NL, nullptr);
        b->qsa_pooled.assign(NL, nullptr);
        b->qsa_y = dalloc<float>((size_t) MAXT * qsa_rows());
        b->qsa_q = dalloc<float>((size_t) MAXT * 512);
        b->qsa_scores = dalloc<float>((size_t) MAXT * qsa_own_ld(max_ctx / 4));   // this card's blocks' scores
        b->qsa_cells = dalloc<int>((size_t) MAXT * qsa_maxsel());
        b->qsa_ncells = dalloc<int>(MAXT);
        // the state after each row but the last, which the layer's own holds; with windows ahead that one too (stage_seal)
        const size_t snap_floats = (size_t) (can_ahead() ? MAXT : MAXT - 1) * w.nv() * HS * HS;
        int n_rec = 0;
        for (int l = 0; l < NL; ++l) n_rec += is_attn(l) || !card_has(c, l) ? 0 : 1;
        b->snap_block = dalloc<float>(snap_floats * n_rec);
        b->snap_block_bytes = snap_floats * n_rec * sizeof(float);
        for (int l = 0, k = 0; l < NL; ++l) {
            if (!card_has(c, l)) continue;   // ds41 WP5b: the other process's layer
            if (is_attn(l)) {
                b->qsa_ring[l] = dalloc<uint16_t>((size_t) qsa_ring_rows() * 128);
            } else {
                b->S[l] = dalloc<float>((size_t) w.nv() * HS * HS);
                b->chist[l] = dalloc<float>((size_t) 2 * 3 * w.conv_ch());
                b->snap[l] = b->snap_block + snap_floats * k++;
                b->hsnap[l] = dalloc<float>((size_t) MAXT * 3 * w.conv_ch());
            }
        }
        b->ple_hist = dalloc<float>((size_t) 9 * D);
        b->ple_hsnap = dalloc<float>((size_t) MAXT * 9 * D);
        // ---- ds41 WP5b: as one stage of two processes: the card's stage (all of this process's cards), and a window's
        // outputs a slot each (slot 0: the buffers above; FNX_STAGE_SLOTS, two on the first stage's process)
        b->sidx = staged() ? stage_of(c) : 0;
        b->spos = c, b->snc = NCARD;
        b->lo = staged() ? stages().of_card(c).lo : 0, b->hi = staged() ? stages().of_card(c).hi : NL;
        b->slots.resize((size_t) stage_slots());
        for (int sl = 0; sl < stage_slots(); ++sl) {
            CardBuf::SlotBufs& o = b->slots[(size_t) sl];
            if (sl == 0) {
                o.head_logits = b->head_logits, o.best_v = b->best_v, o.best_i = b->best_i, o.ple_hsnap = b->ple_hsnap;
                o.snap = b->snap, o.hsnap = b->hsnap;
            } else {
                o.head_logits = dalloc<float>((size_t) MAXT * (w.v1 - w.v0));
                o.best_v = dalloc<float>(MAXT);
                o.best_i = dalloc<int>(MAXT);
                o.ple_hsnap = dalloc<float>((size_t) MAXT * 9 * D);
                o.snap.assign(NL, nullptr);
                o.hsnap.assign(NL, nullptr);
                float* blk = dalloc<float>(snap_floats * n_rec);
                for (int l = 0, k = 0; l < NL; ++l)
                    if (!is_attn(l) && card_has(c, l)) {
                        o.snap[l] = blk + snap_floats * k++;
                        o.hsnap[l] = dalloc<float>((size_t) MAXT * 3 * w.conv_ch());
                    }
            }
            ck(cudaEventCreate(&o.ev0), "event");
            own_event(o.ev0);
            ck(cudaEventCreate(&o.ev1), "event");
            own_event(o.ev1);
        }
        if (procs()) {
            b->pipe_seq = dalloc<int>(1);
            ck(cudaMemset(b->pipe_seq, 0, sizeof(int)), "pipe seq");
            b->pipe_cnt = dalloc<unsigned>(1);
            ck(cudaMemset(b->pipe_cnt, 0, sizeof(unsigned)), "pipe count");
        }
        // ---- end ds41 WP5b
        b->ctl = dalloc<int>(2);
        b->ring.card = c;
        // sized for fp32 words (two per pair); fp16 pairs use the first half of each slot row's room
        b->ring.in = dalloc<unsigned long long>(ring_in_words(MAXT));
        b->ring.ag = dalloc<unsigned long long>(ring_ag_words(MAXT));
        b->ring.f32 = ring_f32();
        b->ring.err = dalloc<unsigned>(1);
        b->att_ring.card = c;
        b->att_ring.in = dalloc<unsigned long long>(att_ring_words());
        b->att_ring.err = b->ring.err;
        if (ring_direct()) {
            if (b->ring.f32) throw std::runtime_error("FNX_RING_DIRECT: its sums are fp16 (not with FNX_RING_F32=1)");
            b->direct.card = c;
            b->direct.in = dalloc<unsigned long long>(sum_direct_in_words());
            b->direct.ag = dalloc<unsigned long long>(sum_direct_ag_words());
            b->direct.err = b->ring.err;
            sum_direct_clear(b->direct);
        }
        if (hc_share_rows()) {
            if (!hc_share_fits()) throw std::runtime_error("FNX_HC_SHARE: two cards or more, each with an SM a block of the read (80)");
            b->hc_share.card = c;
            b->hc_share.in = dalloc<unsigned long long>(hc_share_words());
            ck(cudaMemset(b->hc_share.in, 0, hc_share_words() * sizeof(unsigned long long)), "hc share");
        }
        b->qx.card = c;
        b->qx.in = dalloc<unsigned long long>(qsax_in_words());
        b->qx.flags = dalloc<unsigned>(qsax_flag_words());
        b->qx.own = dalloc<unsigned long long>(qsax_own_words());
        b->qx.keys = dalloc<uint16_t>(qsax_keys_halves(max_ctx / 4));
        b->qx.gflags = dalloc<unsigned>(NCARD);
        b->qx.gcount = dalloc<unsigned>(1);
        b->qx.err = b->ring.err;
        ck(cudaMemset(b->qx.flags, 0, qsax_flag_words() * sizeof(unsigned)), "qsa flags");
        ck(cudaMemset(b->qx.gflags, 0, NCARD * sizeof(unsigned)), "qsa flags");
        ck(cudaMemset(b->qx.gcount, 0, sizeof(unsigned)), "qsa flags");
        cb_.push_back(b);
    }
    // every link carries a probe's stores before the ring's (src/peer_probe.hpp): one that drops them stops the engine
    // here, named, instead of in the first window's ring; a slow one is said and the engine goes on
    {
        std::vector<int> devs;
        for (int c = 0; c < NCARD; ++c) devs.push_back(m.cards[c].dev);
        for (const std::string& line : peer_report(probe_peer_stores(devs), NCARD)) std::fprintf(stderr, "%s\n", line.c_str());
    }
    for (int c = 0; c < NCARD; ++c) {
        cb_[c]->ring.next_in = cb_[(c + 1) % NCARD]->ring.in;
        cb_[c]->ring.next_ag = cb_[(c + 1) % NCARD]->ring.ag;
        cb_[c]->att_ring.next_in = cb_[(c + 1) % NCARD]->att_ring.in;
        for (int k = 0; k < NCARD; ++k) {   // QSA's exchange writes to every card, the direct sums too
            cb_[c]->direct.peer_in[k] = cb_[k]->direct.in;
            cb_[c]->direct.peer_ag[k] = cb_[k]->direct.ag;
            cb_[c]->hc_share.peer[k] = cb_[k]->hc_share.in;
            cb_[c]->qx.peer_in[k] = cb_[k]->qx.in;
            cb_[c]->qx.peer_flags[k] = cb_[k]->qx.flags;
            cb_[c]->qx.peer_keys[k] = cb_[k]->qx.keys;
            cb_[c]->qx.peer_gflags[k] = cb_[k]->qx.gflags;
        }
    }
    // the prompt path's buffers now, so the arena below is sized from what is left after them
    prefill_alloc();
    // ds41 WP5b: as one stage of two processes: the scheduler, the shared file and its links (the first stage's process
    // lays it out now, its prompt link sized by its passes, so the last's makes its engine meanwhile)
    stages_init();
    if (ngram_late())
        for (SlotHost& h : slot_host_) h.late = hmapped<float>((size_t) MAXT * N), h.late_flag = hmapped<unsigned>(1);
    // FNX_ARENA: the pool's own pages are as many as every card's free VRAM holds beside the arena pool's slots and
    // FNX_ARENA_RESERVE_MIB (FNX_ARENA_OWN_CAP=ctx: at most the context's and the lanes' blocks, the old rule), or
    // FNX_ARENA_BASE_PAGES; the slots follow the own pages in the same allocation,
    // and the pool grows into them (lent coldest first) up to where every card keeps 2 MAXT TOPK slots. The buffers
    // above and the draft layer (an Mtp is made before its Engine) are already allocated, so the reserve is only what
    // comes later: the window graphs captured at first use (with batched drafts a verify graph per row total), cuBLAS's
    // workspaces and the lanes' page tables. Default 512 (arena_reserve_mib: 768 with windows ahead): they took ~270 MiB
    // a card on three cards and ~340 on two, through one to six lanes, batched drafts and a 114k prompt. The engine's
    // kernels were a part of that as long as each was loaded at its first launch. They are there already: what they took
    // comes off the reserve (modules_took), of an engine made later too, and the pool has the pages it had
    if (m.arena) {
        const long long reserve_mib = env_int("FNX_ARENA_RESERVE_MIB", arena_reserve_mib());
        if (reserve_mib < 0) throw std::runtime_error("FNX_ARENA_RESERVE_MIB: want MiB >= 0, got " + std::to_string(reserve_mib));
        const auto reserve = [&](int c) { return reserve_after((size_t) reserve_mib << 20, modules_took.of(m.cards[(size_t) c].dev)); };
        for (int c = 0; c < NCARD; ++c)
            if (const size_t took = modules_took.of(m.cards[(size_t) c].dev); took > (size_t) reserve_mib << 20)
                std::fprintf(stderr, "fnx: arena: the kernels take %zu MiB of card %d, more than FNX_ARENA_RESERVE_MIB=%lld: nothing is held back for the window graphs, cuBLAS and the lanes' "
                                     "page tables\n", took >> 20, c, reserve_mib);
        // a card with less free VRAM than the slots, the reserve and the smallest own pool (two cards, another process
        // on it, a leak): the coldest experts that many slots' worth go to RAM, placed again, and the engine goes on.
        // Too few slots left for a window is still an error (Model::place_experts says so)
        for (int round = 0;; ++round) {
            int more = 0;
            size_t short_mib = 0;
            std::vector<int> more_c(NCARD, 0);   // each card's own: a card with room keeps its experts
            for (int c = 0; c < NCARD; ++c) {
                const ExpertCache& ec = m.cards[c].ec;
                if (ec.arena_pool < 0) throw std::runtime_error("FNX_ARENA: card " + std::to_string(c) + " has no arena pool");
                ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
                size_t fr = 0, tot = 0;
                ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
                const size_t sb = ec.slot_bytes[ec.arena_pool],
                             need = (size_t) ec.n[ec.arena_pool] * sb + reserve(c) + (size_t) (extra_pages + 1) * process_kvp_page(c) * sizeof(uint16_t) +
                                    2 * pf_stage_bytes(c);
                if (fr < need) {   // 256 MiB more than short, so the next engine's few MiB of drift place nothing again
                    more_c[(size_t) c] = (int) ((need - fr + (256u << 20) + sb - 1) / sb);
                    more = std::max(more, more_c[(size_t) c]);
                    short_mib = std::max(short_mib, (need - fr) >> 20);
                }
            }
            if (!more) break;
            if (round == 8) throw std::runtime_error("FNX_ARENA: VRAM still short after placing the experts again 8 times");
            // two 32 GB cards are short by design; on three or more the experts fit unless something else holds VRAM
            std::string which;
            for (int c = 0; c < NCARD; ++c)
                if (more_c[(size_t) c]) which += (which.empty() ? "" : ", ") + std::to_string(c) + " (" + std::to_string(more_c[(size_t) c]) + ")";
            std::fprintf(stderr, "fnx: VRAM short by %zu MiB on a card%s: more of the coldest experts to RAM on card(s) %s\n", short_mib,
                         NCARD >= 3 ? " (another process on it?)" : "", which.c_str());
            m.free_experts();
            for (int c = 0; c < NCARD; ++c) m.ram_extra[(size_t) c] += more_c[(size_t) c];
            m.place_experts();
        }
        prefill_stages();
        // the own pool is every page the tightest card holds past its slots and the reserve; FNX_ARENA_OWN_CAP=ctx
        // caps it at the context's pages and the lanes' blocks, as before
        const char* own_cap = std::getenv("FNX_ARENA_OWN_CAP");
        if (own_cap && std::strcmp(own_cap, "ctx") && std::strcmp(own_cap, "vram"))
            throw std::runtime_error(std::string("FNX_ARENA_OWN_CAP: ctx or vram (the default), not '") + own_cap + "'");
        if (!own_cap || !std::strcmp(own_cap, "vram")) n_pages = INT32_MAX;
        for (int c = 0; c < NCARD; ++c) {
            const ExpertCache& ec = m.cards[c].ec;
            if (ec.arena_pool < 0) throw std::runtime_error("FNX_ARENA: card " + std::to_string(c) + " has no arena pool");
            ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
            size_t fr = 0, tot = 0;
            ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
            const size_t slots = (size_t) ec.n[ec.arena_pool] * ec.slot_bytes[ec.arena_pool], page = process_kvp_page(c) * sizeof(uint16_t);
            const int fit = fr > slots + reserve(c) ? (int) ((fr - slots - reserve(c)) / page) : 0;
            if (fit <= extra_pages)
                throw std::runtime_error("FNX_ARENA: card " + std::to_string(c) + " has " + std::to_string(fr >> 20) + " MiB free: the arena's " +
                                         std::to_string(slots >> 20) + " MiB of slots, " + std::to_string(reserve(c) >> 20) +
                                         " MiB in reserve (FNX_ARENA_RESERVE_MIB) and the lanes' blocks do not fit");
            n_pages = std::min(n_pages, fit);
        }
        if (std::getenv("FNX_ARENA_BASE_PAGES")) {
            const long long want = env_int("FNX_ARENA_BASE_PAGES", 0);
            if (want <= extra_pages || want > n_pages)
                throw std::runtime_error("FNX_ARENA_BASE_PAGES: want " + std::to_string(extra_pages + 1) + " to " + std::to_string(n_pages) +
                                         " (the lanes' blocks take " + std::to_string(extra_pages) + ")");
            n_pages = (int) want;
        }
        arena_base_ = arena_w_ = n_pages;
        arena_cap_ = INT32_MAX;
        for (int c = 0; c < NCARD; ++c) {
            const ExpertCache& ec = m.cards[c].ec;
            const int p = ec.arena_pool, keep = 2 * MAXT * TOPK;
            const size_t page = process_kvp_page(c) * sizeof(uint16_t);
            const size_t room = (size_t) (ec.n[p] - keep) * ec.slot_bytes[p] + (arena_slot_off(c) - (size_t) n_pages * page);
            arena_cap_ = std::min(arena_cap_, n_pages + (int) (room / page));
        }
    } else {
        prefill_stages();
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf* b = cb_[c];
        ck(cudaSetDevice(b->dev), "cudaSetDevice");
        // the K/V pool and lane 0's page table (pages taken as it grows); with an arena the pool is its start and
        // n_pages counts the pages it can grow to
        if (m.arena) {
            ExpertCache& ec = m.cards[c].ec;
            const int p = ec.arena_pool;
            b->n_pages = arena_cap_;
            char* region = (char*) dalloc<uint8_t>(arena_slot_off(c) + (size_t) ec.n[p] * ec.slot_bytes[p]);
            b->pool = (uint16_t*) region;
            ec.pool[p] = region + arena_slot_off(c);
            m.cards[c].bytes += (size_t) ec.n[p] * ec.slot_bytes[p];
            arena_fill(c, b->st);
            size_t fr = 0, tot = 0;
            ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
            std::fprintf(stderr, "fnx: arena: card %d: %zu MiB free after its arena\n", c, fr >> 20);
        } else {
            b->n_pages = n_pages;
            b->pool = dalloc<uint16_t>((size_t) b->n_pages * process_kvp_page(c));
        }
        b->pt = dalloc<int>((size_t) b->n_pages);
        b->pg.pt = b->pt;
        b->pg.page = process_kvp_page(c);
        b->pg.rows = kvp_rows(c);
        b->pg.q8 = kv_q8();
        const size_t kv_halves = kvp_rows_halves(c, kv_q8());
        for (int l = 0, slot = 0; l < NL; ++l)
            if (is_attn(l) && proc_has(l)) {
                b->kc[l] = b->pool + (size_t) slot * kvp_slot(c);
                b->vc[l] = b->kc[l] + kv_halves;
                b->qsa_pooled[l] = b->kc[l] + 2 * kv_halves;
                ++slot;
            }
        {   // lane 0: the buffers above
            LaneDev L;
            L.pt = b->pt;
            L.S = b->S;
            L.chist = b->chist;
            L.ple_hist = b->ple_hist;
            L.ring = b->qsa_ring;
            L.ctl = dalloc<int>(2);
            b->lanes.push_back(L);
        }
    }
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "init sync"); }
    lanes_.emplace_back();
    for (int i = m.arena ? arena_base_ : cb_[0]->n_pages; i-- > 0;) free_pages_.push_back(i);   // taken from the back: low pages first
    if (m.arena) {
        std::string per;
        for (int c = 0; c < NCARD; ++c) {
            const ExpertCache& ec = m.cards[c].ec;
            const int p = ec.arena_pool;
            char buf[96];
            std::snprintf(buf, sizeof buf, "%s%d x %.2f MiB (%.1f GiB)", c ? ", " : "", ec.n[p], ec.slot_bytes[p] / 1048576.0,
                          (double) ec.n[p] * ec.slot_bytes[p] / (1ull << 30));
            per += buf;
        }
        char split[96] = "";
        if (m_.split_pages >= 0) std::snprintf(split, sizeof split, " (the auto FF split expected ~%d)", m_.split_pages);
        std::fprintf(stderr, "fnx: arena: the K/V pool's own %d pages (%d positions)%s, up to %d (%d positions) by lending the slots of %s\n",
                     arena_base_, arena_base_ * KVP_POS, split, arena_cap_, arena_cap_ * KVP_POS, per.c_str());
    }
    if (std::getenv("FNX_RING_TAG_START")) {
        const long long v = env_int("FNX_RING_TAG_START", 0);
        if (v < 1 || v >= (long long) TAG_END)
            throw std::runtime_error("FNX_RING_TAG_START: want 1.." + std::to_string(TAG_END - 1) + ", got " + std::to_string(v));
        tag_max_ = (unsigned) v;
    }
    // ds41 WP5b: the first of two processes waits for the last's engine. A lane's pages go by its positions, the same
    // count in both; the lanes' blocks are each process's own
    remote_ready((m.arena ? arena_cap_ : n_pages) - extra_pages, (m.arena ? arena_base_ : n_pages) - extra_pages);
}

void Engine::clear_rings() {
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "ring clear sync"); }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        ck(cudaMemset(b.ring.in, 0, ring_in_words(MAXT) * sizeof(unsigned long long)), "ring clear");
        ck(cudaMemset(b.ring.ag, 0, ring_ag_words(MAXT) * sizeof(unsigned long long)), "ring clear");
        ck(cudaMemset(b.att_ring.in, 0, att_ring_words() * sizeof(unsigned long long)), "ring clear");
        if (b.direct.in) sum_direct_clear(b.direct);
        if (b.hc_share.in) ck(cudaMemset(b.hc_share.in, 0, hc_share_words() * sizeof(unsigned long long)), "ring clear");
        ck(cudaMemset(b.qx.flags, 0, qsax_flag_words() * sizeof(unsigned)), "ring clear");
        ck(cudaMemset(b.qx.gflags, 0, NCARD * sizeof(unsigned)), "ring clear");
        ck(cudaMemset(b.qx.gcount, 0, sizeof(unsigned)), "ring clear");
        if (!pf_.empty()) pf_clear_ring(c);
    }
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "ring clear sync"); }
    std::fprintf(stderr, "fnx: ring tags reached %u: the rings' buffers cleared, tags start again\n", tag_max_);
    tag_max_ = 1;
}

void Engine::tags_room(unsigned n) {
    if (tag_max_ + n + 1u >= TAG_END) clear_rings();
}

// an arena's K/V pool grows by at least this many pages a lend (64: ~12k positions f16), so lends stay rare
constexpr int ARENA_STEP = 64;

size_t Engine::arena_slot_off(int c) const {
    return ((size_t) arena_base_ * process_kvp_page(c) * sizeof(uint16_t) + 255) & ~(size_t) 255;
}

// the arena pool as loaded: the slot tables back to the model's first assignment (an earlier engine in this process
// lent, reclaimed and replaced slots), every expert of the pool's layers at its host copy, then each slot's expert
// copied in from it
void Engine::arena_fill(int c, cudaStream_t st) {
    ExpertCache& ec = m_.cards[c].ec;
    const CardW& w = m_.cards[c];
    const int p = ec.arena_pool;
    // only the arena pool's part: the other pools' slots keep what an earlier engine copied into them, and their
    // tables say so
    const int s0 = ec.s0[p], n = ec.n[p];
    ck(cudaMemcpy(ec.owner + s0, w.ec_owner0.data() + s0, (size_t) n * sizeof(int), cudaMemcpyHostToDevice), "arena: owners");
    std::vector<int> slot_of((size_t) NL * NEXP);
    ck(cudaMemcpy(slot_of.data(), ec.slot_of, slot_of.size() * sizeof(int), cudaMemcpyDeviceToHost), "arena: slots");
    for (int l = 0; l < NL; ++l)
        if (ec.pool_of[l] == p)
            for (int e = 0; e < NEXP; ++e) slot_of[(size_t) l * NEXP + e] = w.ec_slot0[(size_t) l * NEXP + e];
    ck(cudaMemcpy(ec.slot_of, slot_of.data(), slot_of.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: slots");
    ck(cudaMemset(ec.ref + s0, 0, (size_t) n), "arena: refs");
    ck(cudaMemcpy(ec.hand + p, &ec.s0[p], sizeof(int), cudaMemcpyHostToDevice), "arena: hand");
    ck(cudaMemset(ec.lent + p, 0, sizeof(int)), "arena: lent");
    const std::vector<int> owner(w.ec_owner0.begin() + s0, w.ec_owner0.begin() + s0 + n);
    std::vector<const char*> epg((size_t) NL * NEXP), epd(epg.size());
    ck(cudaMemcpy(epg.data(), ec.ep_gu, epg.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    ck(cudaMemcpy(epd.data(), ec.ep_dn, epd.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    for (int l = 0; l < NL; ++l)
        if (ec.pool_of[l] == p)
            for (int e = 0; e < NEXP; ++e) {
                const size_t i = (size_t) l * NEXP + e;
                epg[i] = w.ec_host_gu[i];
                epd[i] = w.ec_host_dn[i];
            }
    // the slots' experts in one kernel reading their host copies (a copy call each ran the cards one after another)
    std::vector<int> list{n};
    for (int s = 0; s < ec.n[p]; ++s) {
        const int i = owner[(size_t) s];
        char* at = ec.pool[p] + (size_t) s * ec.slot_bytes[p];
        epg[(size_t) i] = at;
        epd[(size_t) i] = at + ec.dn_off[p];
        list.push_back(i);
    }
    int* dlist = dalloc<int>(list.size());
    ck(cudaMemcpy(dlist, list.data(), list.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: fill list");
    // the list (and the tables above) came by cudaMemcpy from pageable memory, which may return before its DMA lands, on
    // the legacy stream, which st (non-blocking) does not wait for
    ck(cudaStreamSynchronize(0), "arena: fill list");
    cache_copy(ec, p, dlist, st);
    ck(cudaMemcpyAsync(ec.ep_gu, epg.data(), epg.size() * sizeof(char*), cudaMemcpyHostToDevice, st), "arena: tables");
    // no wait here: the cards fill at once, and the constructor syncs every card before the engine is used (the tables
    // come from pageable vectors, copied out before cudaMemcpyAsync returns)
    ck(cudaMemcpyAsync(ec.ep_dn, epd.data(), epd.size() * sizeof(char*), cudaMemcpyHostToDevice, st), "arena: tables");
}

int Engine::arena_slots_for(int c, int w) const {
    const ExpertCache& ec = m_.cards[c].ec;
    const long need = (long) w * (long) (process_kvp_page(c) * sizeof(uint16_t)) - (long) arena_slot_off(c);
    if (need <= 0) return 0;
    const long sb = (long) ec.slot_bytes[ec.arena_pool];
    return (int) ((need + sb - 1) / sb);
}

std::vector<int> Engine::arena_lent() const {
    std::vector<int> v;
    if (arena_cap_)
        for (int c = 0; c < NCARD; ++c) v.push_back(arena_slots_for(c, arena_w_));
    if (last_lent_) v.push_back(1);
    return v;
}

// slots [to, from) of card c's arena pool, just given back empty: each takes one of the pool's experts not in a slot,
// the hottest first (the profile's score), copied in from its host copy (the card idle). Nothing lent then means every
// expert is in a slot, which the plan's early return relies on (cache_plan, moe.cuh)
void Engine::arena_refill(int c, int from, int to) {
    ExpertCache& ec = m_.cards[c].ec;
    const CardW& w = m_.cards[c];
    const int p = ec.arena_pool, s0 = ec.s0[p];
    std::vector<int> slot_of((size_t) NL * NEXP);
    ck(cudaMemcpy(slot_of.data(), ec.slot_of, slot_of.size() * sizeof(int), cudaMemcpyDeviceToHost), "arena: slots");
    std::vector<int> out;   // the pool's experts not in a slot
    for (int l = 0; l < NL; ++l)
        if (ec.pool_of[l] == p)
            for (int e = 0; e < NEXP; ++e)
                if (slot_of[(size_t) l * NEXP + e] < 0) out.push_back(l * NEXP + e);
    std::stable_sort(out.begin(), out.end(), [&](int a, int b) { return m_.score[(size_t) a] > m_.score[(size_t) b]; });
    if (ec.arena_full && to == 0 && (int) out.size() > from)
        throw std::runtime_error("arena: " + std::to_string(out.size()) + " experts out of a slot, " + std::to_string(from) + " slots to take them");
    const int n = std::min((int) out.size(), from - to);
    std::vector<int> owner((size_t) (from - to), -1);
    std::vector<const char*> epg((size_t) NL * NEXP), epd(epg.size());
    ck(cudaMemcpy(epg.data(), ec.ep_gu, epg.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    ck(cudaMemcpy(epd.data(), ec.ep_dn, epd.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    for (int k = 0; k < n; ++k) {
        const int i = out[(size_t) k], s = to + k;
        const LayerW& L = w.L[(size_t) (i / NEXP)];
        char* at = ec.pool[p] + (size_t) s * ec.slot_bytes[p];
        ck(cudaMemcpy(at, w.ec_host_gu[(size_t) i], L.gu_e_stride, cudaMemcpyDefault), "arena: refill");
        ck(cudaMemcpy(at + ec.dn_off[p], w.ec_host_dn[(size_t) i], L.down_e_stride, cudaMemcpyDefault), "arena: refill");
        epg[(size_t) i] = at;
        epd[(size_t) i] = at + ec.dn_off[p];
        slot_of[(size_t) i] = s0 + s;
        owner[(size_t) k] = i;
    }
    ck(cudaMemcpy(ec.ep_gu, epg.data(), epg.size() * sizeof(char*), cudaMemcpyHostToDevice), "arena: tables");
    ck(cudaMemcpy(ec.ep_dn, epd.data(), epd.size() * sizeof(char*), cudaMemcpyHostToDevice), "arena: tables");
    ck(cudaMemcpy(ec.slot_of, slot_of.data(), slot_of.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: slots");
    ck(cudaMemcpy(ec.owner + s0 + to, owner.data(), owner.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: owners");
    ck(cudaStreamSynchronize(0), "arena: tables");   // as arena_fill's list: landed before the next window's kernels read them
}

// lending: the slots' experts to RAM (their tables first), then K/V may write there; giving back: the pages are free,
// the slots come back and are filled again at once (arena_refill). Every card idle first: a window or a prompt pass in
// flight may read a slot being lent, or a page being given back
void Engine::arena_set(int w) {
    if (w == arena_w_) return;
    if (w < arena_base_ || w > arena_cap_) throw std::runtime_error("arena: top " + std::to_string(w) + " outside its range");
    const auto t0 = std::chrono::steady_clock::now();
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const ExpertCache& ec = m_.cards[c].ec;
        ck(cudaSetDevice(b.dev), "set");
        ck(cudaDeviceSynchronize(), "arena: cards idle");
        const int from = arena_slots_for(c, arena_w_), to = arena_slots_for(c, w);
        if (to > ec.n[ec.arena_pool] - 2 * MAXT * TOPK) throw std::runtime_error("arena: card " + std::to_string(c) + " would keep too few slots");
        arena_slots(ec, from, to, b.st);
        ck(cudaStreamSynchronize(b.st), "arena: slots");
        if (to < from) arena_refill(c, from, to);
        if (pass_watch_) pass_watch_->step();
    }
    if (w > arena_w_) {
        for (int pg = arena_w_; pg < w; ++pg) free_pages_.push_back(pg);
        // zeroed: they held expert weights, and the draft layer reads K/V it never wrote (batched windows skip it), which
        // as int8 rows and scales could be inf or NaN (the own pages only ever held finite K/V or zeros). On the windows'
        // stream, as the page table's entries (ensure_pages_of): before anything that writes or reads there
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            const size_t page = process_kvp_page(c) * sizeof(uint16_t);
            ck(cudaMemsetAsync((char*) cb_[c]->pool + (size_t) arena_w_ * page, 0, (size_t) (w - arena_w_) * page, cb_[c]->st), "arena: zero");
        }
        arena_last_lend_ = std::chrono::steady_clock::now();
    } else {
        free_pages_.erase(std::remove_if(free_pages_.begin(), free_pages_.end(), [&](int pg) { return pg >= w; }), free_pages_.end());
    }
    std::sort(free_pages_.begin(), free_pages_.end(), std::greater<int>());
    const int old = arena_w_;
    arena_w_ = w;
    const std::vector<int> now = arena_lent();
    std::string per;
    double gib = 0;
    for (int c = 0; c < NCARD; ++c) {
        const ExpertCache& ec = m_.cards[c].ec;
        per += (c ? " / " : "") + std::to_string(now[(size_t) c]);
        gib = std::max(gib, (double) now[(size_t) c] * ec.slot_bytes[ec.arena_pool] / (1ull << 30));
    }
    std::fprintf(stderr, "fnx: arena: K/V pool %d -> %d pages (own %d, at most %d); slots lent %s (up to %.2f GiB of a card's experts in RAM), in %.1f ms\n",
                 old, w, arena_base_, arena_cap_, per.c_str(), gib,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

// the last of two processes lends its own experts, by the pages the lanes hold and its own pool's (PK_READY): what the
// first can tell of it. It lent when they passed its own pages; it may have given back once they were under them, and
// no lend came, for longer than the hold it is asked with
bool Engine::last_lends(bool grew) {
    if (!remote_next() || !arena_cap_) return false;
    int held = 0;
    for (const LaneHost& L : lanes_) held += (int) L.pages.size();
    const auto now = std::chrono::steady_clock::now();
    if (held > last_own_) last_lent_ = true;
    if (grew && held > last_own_) last_lend_ = now;
    return last_lent_;
}

void Engine::arena_reclaim(double hold_s) {
    if (last_lends(false)) {
        PipeMsg m;
        m.put_f((float) hold_s);
        remote_->post(PK_RECLAIM, m);
        // asked again (the server's upkeep) until the hold is surely over there too
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - last_lend_).count() > hold_s + 5.0) last_lent_ = false;
    }
    if (!arena_cap_ || arena_w_ == arena_base_) return;
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - arena_last_lend_).count() < hold_s) return;
    if (const int top = kv_pool_top(arena_base_, lanes_); top < arena_w_) arena_set(top);
}

// FNX_ARENA_CHURN=1 (a test): before every window, ARENA_STEP more pages lent and the pool's top then given back to the
// highest page in use (those slots refilled), so lending and giving back run beside every kind of window
void Engine::arena_churn() {
    static const bool on = env_flag("FNX_ARENA_CHURN");
    if (!on || !arena_cap_) return;
    const int top = kv_pool_top(arena_base_, lanes_);
    arena_set(std::min(arena_cap_, std::max(arena_w_, top) + ARENA_STEP));
    arena_set(top);
}

void Engine::ensure_pages(int n_pos) { ensure_pages_of(cur_, n_pos); }

void Engine::ensure_pages_of(int lane, int n_pos) {
    LaneHost& L = lanes_[(size_t) lane];
    const int need = n_pos / KVP_POS + 1;   // the page of position n_pos too: a block's pooled key can sit one page on
    if (need > cb_[0]->n_pages) throw Refused("context full: " + std::to_string(n_pos) + " positions");
    const size_t had = L.pages.size();
    // with an arena, slots lent for what the free pages lack: at least ARENA_STEP pages at a time
    if (const int short_by = need - (int) had - (int) free_pages_.size(); short_by > 0 && arena_w_ < arena_cap_)
        arena_set(std::min(arena_cap_, arena_w_ + std::max(short_by, ARENA_STEP)));
    if (const int short_by = need - (int) had - (int) free_pages_.size(); short_by > 0 && on_pool_short && !in_pool_short_ && pending_.empty() && !sync_verify_) {
        const int was = cur_;
        const PassWatch::Rest elsewhere(pass_watch_);   // (other lanes' states go to RAM: as long as it takes)
        in_pool_short_ = true;
        try {
            on_pool_short(lane, short_by);
        } catch (...) {
            in_pool_short_ = false;
            throw;
        }
        in_pool_short_ = false;
        if (cur_ != was) throw std::runtime_error("on_pool_short left lane " + std::to_string(cur_) + " current, not " + std::to_string(was));
    }
    // all the pages or none: a lane holding pages its device page table lacks would write K/V through stale entries
    if (need - (int) had > (int) free_pages_.size())
        throw Refused("the K/V pool is full (" + std::to_string(n_pos) + " positions on this lane, " + std::to_string(need - (int) had) +
                      " more pages wanted, " + std::to_string(free_pages_.size()) + " free; raise FNX_MAX_CTX for the shared pool)");
    while ((int) L.pages.size() < need) {
        L.pages.push_back(free_pages_.back());
        free_pages_.pop_back();
    }
    if (L.pages.size() == had) return;
    last_lends(true);
    // in the stream's order: behind a window that runs (a guess's pages are taken then), before whatever reads them
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaMemcpyAsync(b->lanes[(size_t) lane].pt + had, L.pages.data() + had, (L.pages.size() - had) * sizeof(int), cudaMemcpyHostToDevice, b->st),
           "page table");
    }
}

std::vector<unsigned long long> Engine::probe_counts() const {
    const CardBuf& b = *cb_[0];
    if (!b.probe_cnt) return {};
    std::vector<unsigned long long> v(7);
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(v.data(), b.probe_cnt, 7 * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "probe counts");
    return v;
}

std::vector<unsigned> Engine::route_counts() const {
    const CardBuf& b = *cb_[0];
    if (!b.route_cnt) return {};
    std::vector<unsigned> v((size_t) 2 * NL * NEXP);
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(v.data(), b.route_cnt, v.size() * sizeof(unsigned), cudaMemcpyDeviceToHost), "route counts");
    return v;
}

std::vector<unsigned> Engine::route_trace(size_t from) const {
    const CardBuf& b = *cb_[0];
    if (!b.route_trace) return {};
    unsigned long long n = 0;
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(&n, b.route_trace_len, sizeof n, cudaMemcpyDeviceToHost), "route trace length");
    if (n > b.route_trace_cap) throw std::runtime_error("FNX_ROUTE_TRACE: " + std::to_string(n) + " picks, room for " +
                                                         std::to_string(b.route_trace_cap) + ": raise it");
    if (from >= n) return {};
    std::vector<unsigned> v((size_t) (n - from));
    std::memcpy(v.data(), b.route_trace + from, v.size() * sizeof(unsigned));
    return v;
}

std::vector<int> Engine::graph_key(const std::vector<int>& lanes) const {
    std::vector<int> k(lanes);
    for (int l : lanes) k.push_back(cb_[0]->lanes[(size_t) l].mrope != nullptr);
    k.push_back(cache_live());
    return k;
}

// a lane's states on each card, carved from a run of pool pages: recurrent states, conv histories (two halves), the
// PLE history, the QSA raw-key rings (every attention layer's and the draft layer's)
int Engine::lane_block_pages() const {
    const KvLayerSlots& k = kv_layers();
    return kv_lane_pages(process_kvp_page(0) * sizeof(uint16_t), qsa_ring_rows(), k.lo, k.hi);
}

int Engine::add_lane() {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("add_lane: a window is not committed");
    const size_t ring_bytes = (size_t) qsa_ring_rows() * 128 * sizeof(uint16_t);
    auto page_bytes = [](int c) { return process_kvp_page(c) * sizeof(uint16_t); };
    const int n = lane_block_pages();
    int start = kv_block_start(free_pages_, n, arena_cap_ ? arena_base_ : INT32_MAX);
    // an arena lends the run at its top (a lane's block stays as long as the engine: those slots stay lent)
    if (start < 0 && arena_w_ + n <= arena_cap_) {
        start = arena_w_;
        arena_set(arena_w_ + n);
        std::fprintf(stderr, "fnx: arena: lane %zu's block at pages %d..%d, lent for good (no run of %d free pages below)\n", lanes_.size(),
                     start, start + n - 1, n);
    }
    if (start < 0) throw std::runtime_error("add_lane: no run of " + std::to_string(n) + " free pages in the K/V pool");
    free_pages_.erase(std::remove_if(free_pages_.begin(), free_pages_.end(), [&](int p) { return p >= start && p < start + n; }),
                      free_pages_.end());
    LaneHost h;
    h.block0 = start;
    h.block_n = n;
    lanes_.push_back(h);
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        char* at = (char*) (b.pool + (size_t) start * process_kvp_page(c));
        ck(cudaMemsetAsync(at, 0, (size_t) n * page_bytes(c), b.st), "lane block");
        auto take = [&](size_t bytes) {
            char* p = at;
            at += (bytes + 255) & ~(size_t) 255;
            return p;
        };
        LaneDev L;
        L.pt = dalloc<int>((size_t) b.n_pages);
        L.S.assign(NL, nullptr);
        L.chist.assign(NL, nullptr);
        L.ring.assign(NL, nullptr);
        for (int l = 0; l < NL; ++l) {
            if (!proc_has(l)) continue;   // ds41 WP5b: the other process's layer
            if (is_attn(l)) {
                L.ring[l] = (uint16_t*) take(ring_bytes);
            } else {
                L.S[l] = (float*) take((size_t) w.nv() * HS * HS * 4);
                L.chist[l] = (float*) take((size_t) 2 * 3 * w.conv_ch() * 4);
            }
        }
        L.ple_hist = (float*) take((size_t) 9 * D * 4);
        L.mtp_ring = (uint16_t*) take(ring_bytes);
        L.ctl = dalloc<int>(2);
        b.lanes.push_back(L);
    }
    if (remote_next()) remote_post(PK_ADD_LANE);   // ds41 WP5b: the last stage's process alike
    return (int) lanes_.size() - 1;
}

// the token rows into each of the HC streams, and the PLE rows
void Engine::embed_into(int r, int k, int p0, const std::function<int(int)>& tok_at, const char*) {
    if (!h_.ple) h_.ple = halloc<float>((size_t) MAXT * N);
    std::vector<float> emb((size_t) k * N);
    embed_rows(p0, k, tok_at, emb.data(), h_.ple + (size_t) r * N);
    for (int j = 0; j < k; ++j)
        for (int c = 0; c < HC; ++c) std::memcpy(h_.R0 + (size_t) (r + j) * D + c * N, emb.data() + (size_t) j * N, N * sizeof(float));
}

void Engine::rows_upload(CardBuf& b, int T) {
    ck(cudaMemcpyAsync(b.R, h_.R0, (size_t) T * D * 4, cudaMemcpyHostToDevice, b.st), "R0");
    ck(cudaMemcpyAsync(b.ple_emb, h_.ple, (size_t) T * N * 4, cudaMemcpyHostToDevice, b.st), "ple");
}

// decode's last cold n-gram read (the last draft's rows, known only when the draft layer ends) cost prose2 0.45 ms a
// round on this box's NVMe before the window started; read behind layer 0 instead
bool Engine::ngram_late() const { return proc_has(PLE_LAYER) && m_.ple_rows->mode() == PleRows::Mode::DISK; }
bool Engine::ngram_reads_ahead() const { return proc_has(PLE_LAYER) && m_.ple_rows->reads_ahead(); }

void Engine::embed_tokens_into(int r, int k, int p0, const std::function<int(int)>& tok_at) {
    if (!h_.ngram_late) throw std::runtime_error("embed_tokens_into: the n-gram rows' mapped buffers were never made");
    std::vector<float> emb(N);
    for (int j = 0; j < k; ++j) {
        embed_token(tok_at(p0 + j), p0 + j, emb.data());
        for (int c = 0; c < HC; ++c) std::memcpy(h_.R0 + (size_t) (r + j) * D + c * N, emb.data(), N * sizeof(float));
    }
}

void Engine::rows_upload_tokens(CardBuf& b, int T) {
    ck(cudaMemcpyAsync(b.R, h_.R0, (size_t) T * D * 4, cudaMemcpyHostToDevice, b.st), "R0");
}

void Engine::ngram_rows_late(int k, int p0, const std::function<int(int)>& tok_at, unsigned tag) {
    ple_dequant(p0, k, tok_at, h_.ngram_late);
    __atomic_store_n(h_.ngram_flag, tag, __ATOMIC_RELEASE);
}

void Engine::ngram_prefetch(const std::vector<int>& tokens) const {
    if (!ngram_reads_ahead() || tokens.empty()) return;
    // the positions verify(tokens) embeds, read as it reads them
    const int h0 = (int) history_.size(), T = (int) tokens.size();
    std::vector<uint64_t> rows((size_t) T * PLE_HEADS);
    ple_window_rows(m_.ple, pos_, T, [&](int q) -> int64_t {
        const int t = q < h0 ? history_[(size_t) q] : tokens[(size_t) (q - h0)];
        return t >= IMAGE_TOK ? m_.ple_image : t;
    }, rows.data());
    m_.ple_rows->prefetch(std::move(rows));
}

void Engine::embed_rows(int p0, int T, const std::function<int(int)>& tok_at_cell, float* emb, float* ple) const {
    for (int t = 0; t < T; ++t) embed_token(tok_at_cell(p0 + t), p0 + t, emb + (size_t) t * N);
    ple_dequant(p0, T, tok_at_cell, ple);
}

void Engine::ple_dequant(int p0, int T, const std::function<int(int)>& tok_at_cell, float* ple) const {
    static const int8_t kv4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const Tensor& pt = *m_.ple_table;
    const size_t prb = m_.ple_rows->row_bytes();
    // one gather for the window: from the disk (FNX_NGRAM=disk) its misses are read together, by as many threads as
    // there are. The PLE n-grams read an image cell as the model's image token
    std::vector<uint64_t> rows((size_t) T * PLE_HEADS);
    ple_window_rows(m_.ple, p0, T, [&](int q) -> int64_t {
        const int t = tok_at_cell(q);
        return t >= IMAGE_TOK ? m_.ple_image : t;
    }, rows.data());
    const uint8_t* ram = m_.ple_rows->mode() == PleRows::Mode::RAM ? m_.ple_rows->ram_data(rows.size()) : nullptr;
    std::vector<uint8_t> raw;
    if (!ram) {
        raw.resize(rows.size() * prb);
        m_.ple_rows->gather(rows.data(), rows.size(), raw.data());
    }
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < PLE_HEADS; ++h) {
            const size_t i = (size_t) t * PLE_HEADS + h;
            const uint8_t* src = ram ? ram + rows[i] * prb : &raw[i * prb];
            for (int b = 0; b < PLE_DIM / 32; ++b) {
                float* dst = &ple[(size_t) t * N + h * PLE_DIM + b * 32];
                uint16_t dh;
                if (pt.type == T_Q8_0) {
                    std::memcpy(&dh, src + b * 34, 2);
                    const float d = h2f(dh);
                    for (int j = 0; j < 32; ++j) dst[j] = d * (float) (int8_t) src[b * 34 + 2 + j];
                    continue;
                }
                std::memcpy(&dh, src + b * 18, 2);   // IQ4_NL
                const float d = h2f(dh);
                const uint8_t* qs = src + b * 18 + 2;
                for (int j = 0; j < 16; ++j) {
                    dst[j] = d * kv4[qs[j] & 15];
                    dst[j + 16] = d * kv4[qs[j] >> 4];
                }
            }
        }
}

// a sequence's device state on one card, in a fixed order: (pointer, bytes) pieces
std::vector<std::pair<char*, size_t>> state_pieces(CardBuf& b, const CardW& w, bool mtp, int pos, bool kv, unsigned hist_half,
                                                   const std::vector<int>& pages) {
    return kv_state_pieces(kv_layers(), b, w, mtp, pos, kv, hist_half, pages, qsa_ring_rows(), KVP_POS);
}

// where the recurrent core writes its output as f32 for ssm_out, null when ssm_out reads q8_1: the same pointer goes
// to the core and to dense(), whose null check then catches the two disagreeing
static float* y32_for(const LayerW& L, CardBuf& b) { return L.ssm_out.type == T_F16 ? b.y32 : nullptr; }

// out[t][r] = W[r] . x[t]: the split Q8_0 kernel on xq, an F16 matrix's gemv on xf, or mmvq on xq for other types
void Engine::dense(const DW& W, const float* xf, const void* xq, float* out, CardBuf& b, int T) {
    if (W.s.q) q8s_gemv(W.s, W.n_out, W.n_in, xq, out, W.n_out, T, b.st);
    else if (W.type == T_F16) {
        if (!xf) throw std::runtime_error("dense: an F16 matrix where only Q8_0 activations are made");
        gemv_f16((const uint16_t*) W.p, xf, out, W.n_out, W.n_in, T, b.st);
    } else mmvq(W, 0, b.dense[T], nullptr, 1, xq, out, W.n_out, b.st);
}

// the PLE layer's key and value projections of b.ple_emb: on its f32 rows when the GGUF's matrices are BF16 (the
// 35B's), else on its q8_1 rows (in b.xq)
void Engine::ple_dense(const CardW& w, CardBuf& b, int T) {
    if (w.ple_key.type != w.ple_value.type) throw std::runtime_error("ple: the key and value projections differ in type");
    if (w.ple_key.type == T_BF16) {
        gemv_bf16((const uint16_t*) w.ple_key.p, b.ple_emb, b.ple_key, w.ple_key.n_out, w.ple_key.n_in, T, b.st);
        gemv_bf16((const uint16_t*) w.ple_value.p, b.ple_emb, b.ple_val, w.ple_value.n_out, w.ple_value.n_in, T, b.st);
        return;
    }
    quantize_q8_1(b.ple_emb, b.xq, N, T, b.st);
    dense(w.ple_key, b.ple_emb, b.xq, b.ple_key, b, T);
    dense(w.ple_value, b.ple_emb, b.xq, b.ple_val, b, T);
}

// an attention layer's mixer after its hc read (mixed in b.xq): q/k/v, the window's K/V into kc/vc at ctl[0], the
// attention, the output projection into b.bo_a
void Engine::attention(int T, CardBuf& b, const CardW& w, const LayerW& L, uint16_t* kc, uint16_t* vc, const int* ctl,
                       uint16_t* qsa_ring, uint16_t* qsa_pooled, int call) {
    // the indexer first (it reads mixed / its q8 copy, which the projections below leave as they are): this card's
    // selection list goes to the other cards while q, k and v are made and written; the lists are merged after
    if (!L.idx_wq) dense(L.idx_qk, b.mixed, b.xq, b.qsa_y, b, T);
    const unsigned* tag = (const unsigned*) (ctl + 1);
    qsa_head(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, L.idx_qn, L.idx_kn, qsa_ring, qsa_pooled, b.pg, b.qsa_q, b.qsa_scores, max_ctx_ / 4, ctl, T,
             m_.eps, rope_of(b.mrope), b.qx, tag, call, b.st);
    if (L.wq.s.q && L.wk.s.q && L.wv.s.q && L.wq.n_in == L.wk.n_in && L.wq.n_in == L.wv.n_in &&
        L.wq.n_out + L.wk.n_out + L.wv.n_out >= 8192) {   // q, k and v in one launch (compiled for 8192 rows and more)
        const Q8S ws[3] = {L.wq.s, L.wk.s, L.wv.s};
        const int rows[3] = {L.wq.n_out, L.wk.n_out, L.wv.n_out};
        float* const outs[3] = {b.qg, b.k, b.v};
        q8s_gemv_segs(ws, rows, outs, rows, 3, L.wq.n_in, b.xq, T, b.st);
    } else {
        dense(L.wq, b.mixed, b.xq, b.qg, b, T);
        dense(L.wk, b.mixed, b.xq, b.k, b, T);
        dense(L.wv, b.mixed, b.xq, b.v, b, T);
    }
    attn_prep_append(b.qg, b.k, b.v, L.q_norm, L.k_norm, kc, vc, b.pg, b.att_ring.card, T, ctl, m_.eps, rope_of(b.mrope), b.st);
    qsa_pick_end(b.qsa_cells, b.qsa_ncells, ctl, LaneRows{}, T, b.qx, tag, call, b.st);
    attn(b.qg, kc, vc, b.pg, b.att, b.att_ring, tag, call, ctl, T, b.att_part, b.st, b.qsa_cells, b.qsa_ncells);
    quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
    dense(L.wo, b.att, b.xq, b.bo_a, b, T);
}

// the FFN half: the hc read with the attention half's write folded in, the shared expert (in the router's and the
// routed gate|up's launches on Q4_K layers, else on the second stream beside the router), the routing and the routed
// experts, the weighted sum across the cards into b.bo_f
void Engine::ffn_half(int T, int call, CardBuf& b, const CardW& w, const LayerW& L, float* R, const int* ctl) {
    const int P = T * TOPK, ffs = w.ff1 - w.ff0;
    hc_mix(b, R, b.bo_a, b.inj_a, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], L.hc_inj_q8[1], m_.eps, b.inj_f, T, (const unsigned*) (ctl + 1), call);
    // the shared expert (rows P + t of part): its gate|up in the router's launch and its swiglu and down in the routed
    // gate|up's (Q4_K experts), else on the second stream (a fork and a join cost ~5 us more than the launches' blocks)
    const bool sh_in = L.gu_e.type == T_Q4_K && L.sh_gu.s.q && L.sh_down.s.q && ffs % 32 == 0 && ffs <= SH_MAXF;
    if (!sh_in) {
        ck(cudaEventRecord(b.fork, b.st), "fork");
        ck(cudaStreamWaitEvent(b.st2, b.fork, 0), "fork wait");
        // a 16-bit GGUF's (F16) on the f32 rows: mixed, and swiglu's as f32
        if (L.sh_gu.s.q) q8s_gemv(L.sh_gu.s, 2 * ffs, N, b.xq, b.sh_gu, 2 * ffs, T, b.st2);
        else if (L.sh_gu.type == T_F16) gemv_f16((const uint16_t*) L.sh_gu.p, b.mixed, b.sh_gu, 2 * ffs, N, T, b.st2);
        else mmvq(L.sh_gu, 0, b.dense[T], nullptr, 1, b.xq, b.sh_gu, 2 * ffs, b.st2);   // Q6_K (UD-IQ4_XS's): ggml's vec_dot
        if (L.sh_down.s.q) {
            swiglu_stacked_q8_1(b.sh_gu, b.sh_hq, ffs, T, b.st2);
            q8s_gemv(L.sh_down.s, N, ffs, b.sh_hq, b.part + (size_t) P * N, N, T, b.st2);
        } else {
            swiglu_stacked_f32(b.sh_gu, b.sh_hf, ffs, T, b.st2);
            gemv_f16((const uint16_t*) L.sh_down.p, b.sh_hf, b.part + (size_t) P * N, N, ffs, T, b.st2);
        }
        ck(cudaEventRecord(b.join, b.st2), "join");
    }
    const int lyr = (int) (&L - w.L.data());
    // experts in RAM: the router's last block plans this window's slots (the prefetch probe scores the picks against
    // the slots as they were, so with it the plan runs after, in moe_cache)
    const bool live = cache_live() && lyr >= 0 && lyr < NL;
    const bool plan_in_router = live && !b.probe_cnt;
    router_route(L.router, b.mixed, b.logits, T, b.topi, b.topw, b.jobs_gu, b.jobs_dn, b.njobs, b.st, plan_in_router ? &w.ec : nullptr,
                 lyr, b.cache_list, sh_in ? &L.sh_gu.s : nullptr, 2 * ffs, b.xq, b.sh_gu);
    if (const int l = lyr; l >= 0 && l < NL) {
        if (b.route_cnt) route_count(b.topi, P, b.route_cnt + (size_t) l * NEXP, b.st);
        if (b.route_trace) fnx::route_trace(b.topi, P, l, b.route_trace, b.route_trace_len, b.route_trace_cap, b.st);
        if (b.probe_cnt) {
            if (l > 0)
                probe_score(b.topi, b.probe_guess + (size_t) l * MAXT * TOPK, T, w.ec.n_slots ? w.ec.slot_of + (size_t) l * NEXP : nullptr,
                            b.probe_cnt, b.st);
            if (l + 1 < NL) {
                gemv_f32(w.L[(size_t) l + 1].router, b.mixed, b.probe_logits, NEXP, N, T, b.st);
                probe_guess(b.probe_logits, T, b.probe_guess + (size_t) (l + 1) * MAXT * TOPK, b.st);
            }
        }
        // the planned experts copied into their slots before the MoE kernels read the layer's tables
        if (live) moe_cache(l, L.gu_e_stride, L.down_e_stride, w.ec, b.cache_list, b.st, plan_in_router ? nullptr : b.jobs_gu, b.njobs);
    }
    if (sh_in) moe_gate_up(L.gu_e, L.gu_e_stride, b.jobs_gu, b.njobs, P, b.xq, b.gu, b.st, &L.sh_down.s, ffs, b.sh_gu, b.part + (size_t) P * N);
    else moe_gate_up(L.gu_e, L.gu_e_stride, b.jobs_gu, b.njobs, P, b.xq, b.gu, b.st);
    moe_down(L.down_e, L.down_e_stride, b.jobs_dn, b.njobs, P, b.gu, b.part, b.st);
    if (!sh_in) ck(cudaStreamWaitEvent(b.st, b.join, 0), "join wait");
    RingMoe m;
    m.part = b.part;
    m.topw = b.topw;
    m.logits = b.logits;
    card_sum(b, b.bo_f, T, (const unsigned*) (ctl + 1), call, m);
}

// every card's work for one window of T rows, in stream order (captured into a graph unless dumping)
void Engine::enqueue(int T, bool dumps) {
    const float eps = m_.eps;
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            if (!card_mine(c)) continue;   // capture()
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    auto dd = [&](const std::string& name, int layer, const float* p, int n) {
        if (dumps) dump_dev(name, layer, p, T, n);
    };
    const bool late = ngram_late();
    // ds41 WP5b: one stage of two processes: its layers; the rows in from the first stage's process, or out to the last's
    const int lo = procs() ? local_stage().lo : 0, hi = procs() ? local_stage().hi : NL;
    if (remote_prev()) each([&](int, CardBuf& b, const CardW&) { pipe_in(b.R, T, remote_->win, b.pipe_seq, 0, err_word(b), b.st); });
    for (int l = lo; l < hi; ++l) {
        if (capture_cut_ && l > lo && (l - lo) % cut_every_ == 0) capture_cut_();
        const bool pending = l > lo;
        // ---- attention half
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            bool apply = pending;
            if (l == PLE_LAYER) {
                if (late) {
                    ngram_wait_copy_k<<<1, 1024, 0, b.st>>>(h_.ngram_flag, b.ctl, h_.ngram_late, b.ple_emb, T * N, err_word(b));
                    ck(cudaGetLastError(), "ngram wait");
                }
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                apply = false;
                ple_dense(w, b, T);
                ple_post(b.R, b.ple_key, b.ple_val, w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv, w.ple_conv,
                         b.ple_hist, b.ple_hsnap, T, eps, b.st, b.ple_key + (size_t) MAXT * D);
            }
            hc_mix(b, b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], L.hc_inj_q8[0], eps, b.inj_a, T,
                   (const unsigned*) (b.ctl + 1), call);
            if (!is_attn(l)) {
                const int nv = w.nv(), ch = w.conv_ch();
                // ab beside qkvz in one launch (a fork and a join: ~5 us more; compiled for 4096..8191 rows)
                if (L.qkvz.s.q && 2 * nv <= 160 && L.qkvz.n_out >= 4096 && L.qkvz.n_out < 8192) {
                    q8s_gemv_f32(L.qkvz.s, L.qkvz.n_out, L.qkvz.n_in, b.xq, b.qkvz, L.ab, b.mixed, b.ab, 2 * nv, T, b.st);
                } else {
                    ck(cudaEventRecord(b.fork, b.st), "fork");
                    ck(cudaStreamWaitEvent(b.st2, b.fork, 0), "fork wait");
                    gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st2);
                    ck(cudaEventRecord(b.join, b.st2), "join");
                    dense(L.qkvz, b.mixed, b.xq, b.qkvz, b, T);
                    ck(cudaStreamWaitEvent(b.st, b.join, 0), "join wait");
                }
                gdn_core(b.qkvz, b.ab, b.chist[l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.S[l], b.xq, b.ctl, b.gdn_scratch, b.snap[l],
                         b.hsnap[l], w.nk, nv, w.vmap, T, eps, b.st, y32_for(L, b));
                dense(L.ssm_out, y32_for(L, b), b.xq, b.bo_a, b, T);
            } else {
                attention(T, b, w, L, b.kc[l], b.vc[l], b.ctl, b.qsa_ring[l], b.qsa_pooled[l], 128 + l);
            }
            card_sum(b, b.bo_a, T, (const unsigned*) (b.ctl + 1), call);
        });
        ++call;
        dd("hc_mixed", l, cb_[0]->mixed, N);
        dd("mixer_out", l, cb_[0]->bo_a, N);
        // ---- FFN half
        each([&](int, CardBuf& b, const CardW& w) { ffn_half(T, call, b, w, w.L[l], b.R, b.ctl); });
        ++call;
        dd("ffn_mixed", l, cb_[0]->mixed, N);
        dd("ffn_out", l, cb_[0]->bo_f, N);
        dd("R_pending", l, cb_[0]->R, D);
        dd("inj_ffn", l, cb_[0]->inj_f, HC);
    }
    if (remote_next()) {   // ds41 WP5b: the head is the last stage's process's
        each([&](int c, CardBuf& b, const CardW&) { pipe_out(b.R, b.bo_f, b.inj_f, T, remote_->win, c, b.pipe_seq, 0, b.pipe_cnt, b.st); });
        return;
    }
    // ---- head: the final mixer (no injection) with the last write folded in, then this card's vocabulary
    each([&](int c, CardBuf& b, const CardW& w) {
        // no sum before the next window's first read, call 0: an odd call, so the other buffer set (hc_share.hpp)
        hc_mix(b, b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, false, eps, b.inj_a, T, (const unsigned*) (b.ctl + 1), call + 1);
        dense(w.out, b.mixed, b.xq, b.head_logits, b, T);
        argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
    });
    dd("result_norm", -1, cb_[0]->mixed, N);
}

// enqueue()'s layers for a window of one row per lane (row r: lanes[r]): the shared work over all rows, the
// sequence's own work (the PLE block, the recurrent core, QSA, the rotation, the K/V append, the attention partials)
// per row with its lane's state and ctl
void Engine::enqueue_batch(const std::vector<int>& lanes) {
    const int T = (int) lanes.size();
    const float eps = m_.eps;
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            if (!card_mine(c)) continue;   // capture()
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    // ds41 WP5b: one stage of two processes: its layers; the rows in from the first stage's process, or out to the last's
    const int lo = procs() ? local_stage().lo : 0, hi = procs() ? local_stage().hi : NL;
    if (remote_prev()) each([&](int, CardBuf& b, const CardW&) { pipe_in(b.R, T, remote_->win, b.pipe_seq, 0, err_word(b), b.st); });
    for (int l = lo; l < hi; ++l) {
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            bool apply = l > lo;
            if (l == PLE_LAYER) {
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                apply = false;
                ple_dense(w, b, T);
                for (int r = 0; r < T; ++r)   // gated and normed rows past every key row (ple_key holds 3 MAXT rows)
                    ple_post(b.R + (size_t) r * D, b.ple_key + (size_t) r * D, b.ple_val + (size_t) r * N, w.ple_norm_key, w.ple_norm_query,
                             w.ple_norm_conv, w.ple_conv, b.lanes[(size_t) lanes[r]].ple_hist, b.ple_hsnap, 1, eps, b.st,
                             b.ple_key + (size_t) MAXT * D);
            }
            hc_mix(b, b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], L.hc_inj_q8[0], eps, b.inj_a, T,
                   (const unsigned*) (b.ctl + 1), call);
            if (!is_attn(l)) {
                const int nv = w.nv();
                gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st);
                dense(L.qkvz, b.mixed, b.xq, b.qkvz, b, T);
                float** rec = b.lane_gdn[gtab_];
                const GdnLanes gl{rec + (size_t) l * MAXT, rec + (size_t) (NL + l) * MAXT, b.lane_rows[gtab_]};
                gdn_core_lanes(b.qkvz, b.ab, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.gdn_scratch, w.nk, nv, w.vmap, gl, T, eps, b.st, y32_for(L, b));
                dense(L.ssm_out, y32_for(L, b), b.xq, b.bo_a, b, T);
            } else {
                if (!L.idx_wq) dense(L.idx_qk, b.mixed, b.xq, b.qsa_y, b, T);
                else qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
                dense(L.wq, b.mixed, b.xq, b.qg, b, T);
                dense(L.wk, b.mixed, b.xq, b.k, b, T);
                dense(L.wv, b.mixed, b.xq, b.v, b, T);
                const int mp = max_ctx_ / 4;
                for (int r = 0; r < T; ++r) {   // every row's indexer query and keys, then its selection list sent
                    const LaneDev& LD = b.lanes[(size_t) lanes[r]];
                    KvPages pg = b.pg;   // the card's page size and rows, the lane's table
                    pg.pt = LD.pt;
                    qsa_index(b.qsa_y + (size_t) r * qsa_rows(), L.idx_qn, L.idx_kn, LD.ring[l], b.qsa_pooled[l], pg, b.qsa_q + (size_t) r * 512,
                              LD.ctl, 1, eps, rope_of(LD.mrope), b.att_ring.card, b.st);
                }
                // every row's selection and attention partials at once, each on its lane's position and pages; the
                // other cards' lists come in while the K/V rows are written
                const LaneRows lr{b.lane_rows[gtab_], b.lane_rows[gtab_] + MAXT};
                const unsigned* tag = (const unsigned*) (b.ctl + 1);
                qsa_pick_begin(b.qsa_q, b.qsa_pooled[l], b.pg, b.qsa_scores, mp, nullptr, lr, T, b.qx, tag, 128 + l, b.st);
                for (int r = 0; r < T; ++r) {
                    const LaneDev& LD = b.lanes[(size_t) lanes[r]];
                    KvPages pg = b.pg;
                    pg.pt = LD.pt;
                    attn_prep(b.qg + (size_t) r * NQH * 2 * HD, b.k + (size_t) r * NKVH * HD, L.q_norm, L.k_norm, NQH, NKVH, LD.ctl, 1, eps,
                              rope_of(LD.mrope), b.st);
                    kv_append(b.k + (size_t) r * NKVH * HD, b.v + (size_t) r * NKVH * HD, b.kc[l], b.vc[l], pg, b.att_ring.card, 1, LD.ctl,
                              b.st);
                }
                qsa_pick_end(b.qsa_cells, b.qsa_ncells, nullptr, lr, T, b.qx, tag, 128 + l, b.st);
                attn_part_lanes(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_part, b.st, b.qsa_cells, b.qsa_ncells, b.att_ring.card);
                attn_finish(b.qg, b.att, b.att_ring, tag, 128 + l, T, b.att_part, b.st);
                quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
                dense(L.wo, b.att, b.xq, b.bo_a, b, T);
            }
            card_sum(b, b.bo_a, T, (const unsigned*) (b.ctl + 1), call);
        });
        ++call;
        each([&](int, CardBuf& b, const CardW& w) { ffn_half(T, call, b, w, w.L[l], b.R, b.ctl); });
        ++call;
    }
    if (remote_next()) {   // ds41 WP5b: the head is the last stage's process's
        each([&](int c, CardBuf& b, const CardW&) { pipe_out(b.R, b.bo_f, b.inj_f, T, remote_->win, c, b.pipe_seq, 0, b.pipe_cnt, b.st); });
        return;
    }
    each([&](int, CardBuf& b, const CardW& w) {
        // no sum before the next window's first read, call 0: an odd call, so the other buffer set (hc_share.hpp)
        hc_mix(b, b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, false, eps, b.inj_a, T, (const unsigned*) (b.ctl + 1), call + 1);
        dense(w.out, b.mixed, b.xq, b.head_logits, b, T);
        argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
    });
}

// enqueue_batch()'s layers for a window of several rows a lane (verify_rows): the shared work over all rows as there;
// each lane's own work over its rows as a window of its own does it (the rows chained through its recurrent state, the
// state and histories after each row kept for commit_rows), and every row's selection and attention partials at once,
// each at its own position (row_pos) on its lane's pages
// With row_lanes_ (FNX_GRAPH_BY_ROWS) nothing here is any lane's: the rows find theirs, up to so many, by the graph's table (row_table.hpp), whatever `lanes` says, and of
// `counts` only their sum counts
void Engine::enqueue_rows(const std::vector<int>& lanes, const std::vector<int>& counts) {
    const RowSegs sg = row_segs(counts);
    const int T = sg.T, nl = (int) lanes.size(), any = row_lanes_;
    const float eps = m_.eps;
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            if (!card_mine(c)) continue;   // capture()
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    // ds41 WP5b: one stage of two processes: its layers; the rows in from the first stage's process, or out to the last's
    const int lo = procs() ? local_stage().lo : 0, hi = procs() ? local_stage().hi : NL;
    if (remote_prev()) each([&](int, CardBuf& b, const CardW&) { pipe_in(b.R, T, remote_->win, b.pipe_seq, 0, err_word(b), b.st); });
    for (int l = lo; l < hi; ++l) {
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            bool apply = l > lo;
            if (l == PLE_LAYER) {
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                apply = false;
                ple_dense(w, b, T);
                if (any) {
                    const RowTable* t = b.row_tables[gtab_];
                    ple_post_rows(b.R, b.ple_key, b.ple_val, w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv, w.ple_conv, t->ple, b.ple_hsnap, t->row0, t->count, any, T,
                                  eps, b.st, b.ple_key + (size_t) MAXT * D);
                }
                for (int i = 0; i < nl && !any; ++i) {   // gated and normed rows past every key row (ple_key holds 3 MAXT rows)
                    const size_t r = (size_t) sg.r0[(size_t) i];
                    ple_post(b.R + r * D, b.ple_key + r * D, b.ple_val + r * N, w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv,
                             w.ple_conv, b.lanes[(size_t) lanes[i]].ple_hist, b.ple_hsnap + r * 9 * D, counts[(size_t) i], eps, b.st,
                             b.ple_key + (size_t) MAXT * D);
                }
            }
            hc_mix(b, b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], L.hc_inj_q8[0], eps, b.inj_a, T,
                   (const unsigned*) (b.ctl + 1), call);
            if (!is_attn(l)) {
                const int nv = w.nv();
                gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st);
                dense(L.qkvz, b.mixed, b.xq, b.qkvz, b, T);
                float** rec = b.lane_gdn[gtab_];
                if (any) {   // one launch, whatever row counts the lanes have
                    const RowTable* t = b.row_tables[gtab_];
                    const GdnLanes gl{t->S[l], t->hist[l], t->ctl, t->row0, b.snap[l], b.hsnap[l], t->count};
                    gdn_core_rows(b.qkvz, b.ab, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.gdn_scratch, w.nk, nv, w.vmap, gl, any, T, eps, b.st, y32_for(L, b));
                } else for (const RowGroup& g : sg.groups) {
                    const GdnLanes gl{rec + (size_t) l * MAXT + g.s0, rec + (size_t) (NL + l) * MAXT + g.s0, b.seg_ctl[gtab_] + g.s0,
                                      b.seg_row0[gtab_] + g.s0, b.snap[l], b.hsnap[l]};
                    gdn_core_segs(b.qkvz, b.ab, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.gdn_scratch, w.nk, nv, w.vmap, gl, g.n,
                                  g.count, eps, b.st, y32_for(L, b));
                }
                dense(L.ssm_out, y32_for(L, b), b.xq, b.bo_a, b, T);
            } else {
                if (!L.idx_wq) dense(L.idx_qk, b.mixed, b.xq, b.qsa_y, b, T);
                else qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
                dense(L.wq, b.mixed, b.xq, b.qg, b, T);
                dense(L.wk, b.mixed, b.xq, b.k, b, T);
                dense(L.wv, b.mixed, b.xq, b.v, b, T);
                const int mp = max_ctx_ / 4;
                const RowTable* t = any ? b.row_tables[gtab_] : nullptr;
                const LaneRows lr = any ? LaneRows{t->pos, t->pt} : LaneRows{b.lane_rows[gtab_], b.lane_rows[gtab_] + MAXT};
                if (any)
                    qsa_index(b.qsa_y, L.idx_qn, L.idx_kn, nullptr, b.qsa_pooled[l], b.pg, b.qsa_q, nullptr, T, eps, rope_of(nullptr), b.att_ring.card, b.st, lr, t->ring[l]);
                for (int i = 0; i < nl && !any; ++i) {   // every lane's indexer rows, then the selection lists sent
                    const LaneDev& LD = b.lanes[(size_t) lanes[i]];
                    KvPages pg = b.pg;   // the card's page size and rows, the lane's table
                    pg.pt = LD.pt;
                    const size_t r = (size_t) sg.r0[(size_t) i];
                    const int k = counts[(size_t) i];
                    qsa_index(b.qsa_y + r * qsa_rows(), L.idx_qn, L.idx_kn, LD.ring[l], b.qsa_pooled[l], pg, b.qsa_q + r * 512, LD.ctl, k, eps,
                              rope_of(LD.mrope), b.att_ring.card, b.st);
                }
                const unsigned* tag = (const unsigned*) (b.ctl + 1);
                qsa_pick_begin(b.qsa_q, b.qsa_pooled[l], b.pg, b.qsa_scores, mp, nullptr, lr, T, b.qx, tag, 128 + l, b.st);
                if (any) {
                    attn_prep(b.qg, b.k, L.q_norm, L.k_norm, NQH, NKVH, nullptr, T, eps, rope_of(nullptr), b.st, lr);
                    kv_append(b.k, b.v, b.kc[l], b.vc[l], b.pg, b.att_ring.card, T, nullptr, b.st, lr);
                }
                for (int i = 0; i < nl && !any; ++i) {   // the K/V rows while the other cards' lists come in
                    const LaneDev& LD = b.lanes[(size_t) lanes[i]];
                    KvPages pg = b.pg;
                    pg.pt = LD.pt;
                    const size_t r = (size_t) sg.r0[(size_t) i];
                    const int k = counts[(size_t) i];
                    attn_prep(b.qg + r * NQH * 2 * HD, b.k + r * NKVH * HD, L.q_norm, L.k_norm, NQH, NKVH, LD.ctl, k, eps,
                              rope_of(LD.mrope), b.st);
                    kv_append(b.k + r * NKVH * HD, b.v + r * NKVH * HD, b.kc[l], b.vc[l], pg, b.att_ring.card, k, LD.ctl, b.st);
                }
                qsa_pick_end(b.qsa_cells, b.qsa_ncells, nullptr, lr, T, b.qx, tag, 128 + l, b.st);
                attn_part_lanes(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_part, b.st, b.qsa_cells, b.qsa_ncells, b.att_ring.card);
                attn_finish(b.qg, b.att, b.att_ring, tag, 128 + l, T, b.att_part, b.st);
                quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
                dense(L.wo, b.att, b.xq, b.bo_a, b, T);
            }
            card_sum(b, b.bo_a, T, (const unsigned*) (b.ctl + 1), call);
        });
        ++call;
        each([&](int, CardBuf& b, const CardW& w) { ffn_half(T, call, b, w, w.L[l], b.R, b.ctl); });
        ++call;
    }
    if (remote_next()) {   // ds41 WP5b: the head is the last stage's process's
        each([&](int c, CardBuf& b, const CardW&) { pipe_out(b.R, b.bo_f, b.inj_f, T, remote_->win, c, b.pipe_seq, 0, b.pipe_cnt, b.st); });
        return;
    }
    each([&](int, CardBuf& b, const CardW& w) {
        // no sum before the next window's first read, call 0: an odd call, so the other buffer set (hc_share.hpp)
        hc_mix(b, b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, false, eps, b.inj_a, T, (const unsigned*) (b.ctl + 1), call + 1);
        dense(w.out, b.mixed, b.xq, b.head_logits, b, T);
        argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
    });
}

}  // namespace fnx

namespace fnx {

void Engine::mtp_attach(const Mtp& mtp) {
    if (remote_next()) {   // ds41 WP5b: the draft layer is the last stage's process's (its Mtp here holds nothing)
        mtp_ = &mtp;
        return;
    }
    const int draft_slot = kv_layers().draft_slot();   // reject an absent slot before allocating any draft buffers
    if (mtp.cards.size() != (size_t) NCARD) throw std::runtime_error("mtp_attach: the draft layer is not on every card");
    mtp_ = &mtp;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        const MtpCard& mc = mtp.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        b.mtp_emb = dalloc<float>((size_t) MAXT * N);
        b.mtp_en = dalloc<float>((size_t) MAXT * N);
        b.mtp_e2 = dalloc<float>((size_t) MAXT * N);
        b.mtp_src = dalloc<float>((size_t) MAXT * D);
        b.mtp_hn = dalloc<float>((size_t) MAXT * D);
        b.mtp_h2 = dalloc<float>((size_t) MAXT * D);
        b.mtp_R = dalloc<float>((size_t) MAXT * D);
        b.mtp_kc = b.pool + (size_t) draft_slot * kvp_slot(c);   // the draft layer: the pool's last slot
        b.mtp_vc = b.mtp_kc + kvp_rows_halves(c, kv_q8());
        b.lanes[0].mtp_ring = dalloc<uint16_t>((size_t) qsa_ring_rows() * 128);   // lanes after 0 carry theirs in their blocks
        b.mtp_qsa_ring = b.lanes[(size_t) cur_].mtp_ring;
        b.mtp_qsa_pooled = b.mtp_kc + 2 * kvp_rows_halves(c, kv_q8());
        b.mtp_logits = dalloc<float>((size_t) MAXT * std::max(1, mc.dv1 - mc.dv0));
        b.mtp_bv = dalloc<float>(MAXT);
        b.mtp_bi = dalloc<int>(MAXT);
        b.mtp_ctl = dalloc<int>(2);
        b.mtp_pen = dalloc<int>(1 + 2 * PEN_CAP);
        b.mtp_pen_par = dalloc<float>(3);
        b.mtp_tk_v = dalloc<float>(TOPK_N);
        b.mtp_tk_i = dalloc<int>(TOPK_N);
        b.mtp_tk_err = dalloc<unsigned>(1);
        b.mtp_zero = dalloc<int>(1);
        ck(cudaMemset(b.mtp_zero, 0, 4), "mtp zero");
    }
    if (!h_.mtp_emb) {
        h_.mtp_emb = halloc<float>((size_t) MAXT * N);
        h_.mtp_ctl = halloc<int>(2);
        h_.mtp_pen = halloc<int>((size_t) NCARD * (1 + 2 * PEN_CAP));
        h_.mtp_pen_par = halloc<float>(3);
        h_.mtp_tk_v = halloc<float>((size_t) NCARD * TOPK_N);
        h_.mtp_tk_i = halloc<int>((size_t) NCARD * TOPK_N);
        h_.mtp_tk_err = halloc<unsigned>(NCARD);
    }
    draft_index_.assign((size_t) m_.vocab, -1);
    for (size_t i = 0; i < mtp.vocab.size(); ++i) draft_index_[(size_t) mtp.vocab[i]] = (int) i;
    if (!h_.bv) {
        h_.bv = halloc<float>(NCARD * MAXT);
        h_.bi = halloc<int>(NCARD * MAXT);
        h_.err = halloc<unsigned>(NCARD);
    }
}

// one draft-layer window of T rows from b.mtp_src (rows of D) and b.mtp_emb (the tokens' embeddings), cells at
// mtp_ctl[0]: R = fc_hidden(rms(src) w) per stream (the 35B: an RMS per stream, as its GGUF's nextn.hnorm [HC][N]) + fc_embedding(rms(emb) w), then the layer as a main attention
// layer, then the final mixer and this card's draft head rows
void Engine::mtp_enqueue(int T) {
    const float eps = m_.eps;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        const MtpCard& mc = mtp_->cards[c];
        const LayerW& L = mc.L;
        ck(cudaSetDevice(b.dev), "set");
        rms_norm_rows(b.mtp_emb, mc.norm_emb, b.mtp_en, T, N, eps, b.st);
        quantize_q8_1(b.mtp_en, b.xq, N, T, b.st);
        dense(mc.fc_emb, nullptr, b.xq, b.mtp_e2, b, T);
#if FNX_35B
        rms_norm_streams(b.mtp_src, mc.norm_hid, b.mtp_hn, T, eps, b.st);
#else
        rms_norm_rows(b.mtp_src, mc.norm_hid, b.mtp_hn, T, D, eps, b.st);
#endif
        quantize_q8_1(b.mtp_hn, b.xq, N, HC * T, b.st);
        for (int r0 = 0; r0 < HC * T; r0 += MAXT)   // every stream of every row through fc_hidden
            q8s_gemv(mc.fc_hid.s, N, N, (const uint8_t*) b.xq + (size_t) r0 * q8_1_bytes(N), b.mtp_h2 + (size_t) r0 * N, N,
                     std::min(MAXT, HC * T - r0), b.st);
        add_streams(b.mtp_h2, b.mtp_e2, b.mtp_R, T, b.st);
        hc_mix(b, b.mtp_R, nullptr, nullptr, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], L.hc_inj_q8[0], eps, b.inj_a, T,
               (const unsigned*) (b.mtp_ctl + 1), 0);
        attention(T, b, w, L, b.mtp_kc, b.mtp_vc, b.mtp_ctl, b.mtp_qsa_ring, b.mtp_qsa_pooled, 128);
        card_sum(b, b.bo_a, T, (const unsigned*) (b.mtp_ctl + 1), 0);
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        ffn_half(T, 1, b, m_.cards[c], mtp_->cards[c].L, b.mtp_R, b.mtp_ctl);
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const MtpCard& mc = mtp_->cards[c];
        ck(cudaSetDevice(b.dev), "set");
        hc_mix(b, b.mtp_R, b.bo_f, b.inj_f, mc.mix_norm, mc.mix_down, mc.mix_up, nullptr, false, eps, b.inj_a, T, (const unsigned*) (b.mtp_ctl + 1), 3);
        dense(mc.head, b.mixed, b.xq, b.mtp_logits, b, T);
        penalize_row(b.mtp_logits + (size_t) (T - 1) * (mc.dv1 - mc.dv0), mc.dv1 - mc.dv0, b.mtp_pen, b.mtp_pen_par, b.st);
        argmax(b.mtp_logits, mc.dv1 - mc.dv0, T, mc.dv0, b.mtp_bv, b.mtp_bi, b.am_keys, b.ring.err, b.st);
    }
}

// ---- several lanes' draft calls in one (engine.hpp draft_lanes, FNX_DRAFT_LANES)
bool Engine::drafts_lanes() {
    static const bool on = [] {
        const long long v = env_int("FNX_DRAFT_LANES", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_DRAFT_LANES: 0 or 1, got " + std::to_string(v));
        return v == 1;
    }();
    return on;
}

// mtp_enqueue for the asks' rows, one ask's after another's: its attention as a batched window's (enqueue_rows), each lane at
// its own cells, page table and indexer ring; the rest does not know the lanes. Not captured: the lanes and their row counts
// change from call to call, and a card's launches run beside its own work
void Engine::mtp_enqueue_lanes(int c, const std::vector<DraftAsk>& asks) {
    CardBuf& b = *cb_[c];
    const CardW& w = m_.cards[c];
    const MtpCard& mc = mtp_->cards[c];
    const LayerW& L = mc.L;
    const CardBuf::DraftLanes& d = b.dl;
    const float eps = m_.eps;
    const unsigned* tag = (const unsigned*) (d.ctl + 1);
    const int nv = mc.dv1 - mc.dv0, mp = max_ctx_ / 4;
    int T = 0;
    for (const DraftAsk& a : asks) T += (int) a.tokens.size();
    auto each_lane = [&](auto&& f) {   // f(lane, its page table, first row, rows, cells)
        int r = 0;
        for (size_t i = 0; i < asks.size(); ++i) {
            const LaneDev& LD = b.lanes[(size_t) asks[i].lane];
            KvPages pg = b.pg;
            pg.pt = LD.pt;
            const int k = (int) asks[i].tokens.size();
            f(LD, pg, (size_t) r, k, d.ctl + 2 * i);
            r += k;
        }
    };
    rms_norm_rows(b.mtp_emb, mc.norm_emb, b.mtp_en, T, N, eps, b.st);
    quantize_q8_1(b.mtp_en, b.xq, N, T, b.st);
    dense(mc.fc_emb, nullptr, b.xq, b.mtp_e2, b, T);
#if FNX_35B
    rms_norm_streams(b.mtp_src, mc.norm_hid, b.mtp_hn, T, eps, b.st);
#else
    rms_norm_rows(b.mtp_src, mc.norm_hid, b.mtp_hn, T, D, eps, b.st);
#endif
    quantize_q8_1(b.mtp_hn, b.xq, N, HC * T, b.st);
    for (int r0 = 0; r0 < HC * T; r0 += MAXT)   // every stream of every row through fc_hidden
        q8s_gemv(mc.fc_hid.s, N, N, (const uint8_t*) b.xq + (size_t) r0 * q8_1_bytes(N), b.mtp_h2 + (size_t) r0 * N, N, std::min(MAXT, HC * T - r0), b.st);
    add_streams(b.mtp_h2, b.mtp_e2, b.mtp_R, T, b.st);
    hc_mix(b, b.mtp_R, nullptr, nullptr, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], L.hc_inj_q8[0], eps, b.inj_a, T, tag, 0);
    if (!L.idx_wq) dense(L.idx_qk, b.mixed, b.xq, b.qsa_y, b, T);
    else qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
    dense(L.wq, b.mixed, b.xq, b.qg, b, T);
    dense(L.wk, b.mixed, b.xq, b.k, b, T);
    dense(L.wv, b.mixed, b.xq, b.v, b, T);
    each_lane([&](const LaneDev& LD, const KvPages& pg, size_t r, int k, const int* ctl) {
        qsa_index(b.qsa_y + r * qsa_rows(), L.idx_qn, L.idx_kn, LD.mtp_ring, b.mtp_qsa_pooled, pg, b.qsa_q + r * 512, ctl, k, eps, rope_of(LD.mrope), b.att_ring.card,
                  b.st);
    });
    const LaneRows lr{d.rows, d.rows + MAXT};
    qsa_pick_begin(b.qsa_q, b.mtp_qsa_pooled, b.pg, b.qsa_scores, mp, nullptr, lr, T, b.qx, tag, 128, b.st);
    each_lane([&](const LaneDev& LD, const KvPages& pg, size_t r, int k, const int* ctl) {
        attn_prep(b.qg + r * NQH * 2 * HD, b.k + r * NKVH * HD, L.q_norm, L.k_norm, NQH, NKVH, ctl, k, eps, rope_of(LD.mrope), b.st);
        kv_append(b.k + r * NKVH * HD, b.v + r * NKVH * HD, b.mtp_kc, b.mtp_vc, pg, b.att_ring.card, k, ctl, b.st);
    });
    qsa_pick_end(b.qsa_cells, b.qsa_ncells, nullptr, lr, T, b.qx, tag, 128, b.st);
    attn_part_lanes(b.qg, b.mtp_kc, b.mtp_vc, b.pg, lr, T, b.att_part, b.st, b.qsa_cells, b.qsa_ncells, b.att_ring.card);
    attn_finish(b.qg, b.att, b.att_ring, tag, 128, T, b.att_part, b.st);
    quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
    dense(L.wo, b.att, b.xq, b.bo_a, b, T);
    card_sum(b, b.bo_a, T, tag, 0);
    ffn_half(T, 1, b, w, L, b.mtp_R, d.ctl);
    hc_mix(b, b.mtp_R, b.bo_f, b.inj_f, mc.mix_norm, mc.mix_down, mc.mix_up, nullptr, false, eps, b.inj_a, T, tag, 3);
    dense(mc.head, b.mixed, b.xq, b.mtp_logits, b, T);
    each_lane([&](const LaneDev&, const KvPages&, size_t r, int k, const int* ctl) {
        const size_t i = (size_t) (ctl - d.ctl) / 2;
        penalize_row(b.mtp_logits + (r + (size_t) k - 1) * (size_t) nv, nv, d.pen + i * (1 + 2 * PEN_CAP), d.par + 3 * i, b.st);
    });
    argmax(b.mtp_logits, nv, T, mc.dv0, b.mtp_bv, b.mtp_bi, b.am_keys, b.ring.err, b.st);
}

std::vector<Engine::Drafted> Engine::draft_lanes(const std::vector<DraftAsk>& asks, bool from_main, bool cands) {
    if (!mtp_) throw std::runtime_error("draft: no draft layer attached");
    if (!h_.R0) throw std::runtime_error("draft: no window has run (it drafts from a window's rows)");
    if (rec_on()) throw std::runtime_error("FNX_REC: not with FNX_DRAFT_LANES=1");
    const int n = (int) asks.size();
    int T = 0;
    std::vector<bool> seen(lanes_.size(), false);
    for (const DraftAsk& a : asks) {
        const int k = (int) a.tokens.size();
        if (a.lane < 0 || a.lane >= (int) lanes_.size() || seen[(size_t) a.lane]) throw std::runtime_error("draft: a lane once, and one there is");
        if (k < 1 || a.src < 0 || a.src + k > MAXT || a.pos0 < 0 || a.pos0 + k > max_ctx_) throw std::runtime_error("draft: a lane's rows or cells out of range");
        seen[(size_t) a.lane] = true;
        T += k;
    }
    if (n < 1 || T > MAXT) throw std::runtime_error("draft: 1..MAXT rows over the lanes");
    for (const DraftAsk& a : asks) ensure_pages_of(a.lane, a.pos0 + (int) a.tokens.size());
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Drafted> out((size_t) n);
    if (remote_next()) {   // the draft layer is the last stage's process's
        PipeMsg m;
        m.put(n), m.put((int) from_main), m.put((int) cands);
        for (const DraftAsk& a : asks) {
            m.put(a.lane), m.put(a.src), m.put(a.pos0), m.put_list(a.tokens), m.put((int) a.pen);
            if (!a.pen) continue;
            m.put_f(a.row.repeat), m.put_f(a.row.freq), m.put_f(a.row.present);
            m.put((int) a.row.counts.size());
            for (const auto& tc : a.row.counts) m.put(tc.first), m.put(tc.second);
        }
        PipeMsg r = remote_->call(PK_DRAFT_LANES, m, PK_DRAFTED_LANES);
        last_draft_gpu_ms = r.get_f();
        for (Drafted& d : out) {
            d.tok = r.get();
            d.cands.resize((size_t) r.get());
            for (auto& vt : d.cands) vt.first = r.get_f(), vt.second = r.get();
        }
        r.done();
        last_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return out;
    }
    constexpr int PW = 1 + 2 * PEN_CAP;
    for (int c = 0; c < NCARD && !cb_[c]->dl.ctl; ++c) {
        CardBuf::DraftLanes& d = cb_[c]->dl;
        ck(cudaSetDevice(cb_[c]->dev), "set");
        d.pen = dalloc<int>((size_t) MAXT * PW), d.pos = dalloc<int>(MAXT), d.tk_i = dalloc<int>((size_t) MAXT * TOPK_N), d.zero = dalloc<int>(MAXT);
        d.par = dalloc<float>((size_t) MAXT * 3), d.tk_v = dalloc<float>((size_t) MAXT * TOPK_N);
        d.rows = dalloc<const int*>((size_t) 2 * MAXT);
        ck(cudaMemset(d.zero, 0, MAXT * sizeof(int)), "draft zeros");
        d.h_ctl = halloc<int>((size_t) MAXT * 2), d.h_pen = halloc<int>((size_t) MAXT * PW), d.h_pos = halloc<int>(MAXT);
        d.h_tk_i = halloc<int>((size_t) MAXT * TOPK_N), d.h_par = halloc<float>((size_t) MAXT * 3), d.h_tk_v = halloc<float>((size_t) MAXT * TOPK_N);
        d.h_rows = halloc<const int*>((size_t) 2 * MAXT);
        d.ctl = dalloc<int>((size_t) MAXT * 2);
    }
    {
        int r = 0;
        for (const DraftAsk& a : asks)
            for (size_t t = 0; t < a.tokens.size(); ++t) embed_token(a.tokens[t], a.pos0 + (int) t + 1, h_.mtp_emb + (size_t) r++ * N);
    }
    const int tag = (int) ring_tag();
    for (const DraftAsk& a : asks)
        if ((int) a.row.counts.size() > PEN_CAP) throw std::runtime_error("draft: more penalized tokens than " + std::to_string(PEN_CAP));
    std::vector<float> took((size_t) NCARD, 0.f);
    on_cards([&](int c) {
        if (!card_drafts(c)) return;
        CardBuf& b = *cb_[c];
        CardBuf::DraftLanes& d = b.dl;
        const MtpCard& mc = mtp_->cards[c];
        ck(cudaSetDevice(b.dev), "set");
        auto up = [&](void* dev, const void* host, size_t bytes) { ck(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, b.st), "draft inputs"); };
        int r = 0;
        for (int i = 0; i < n; ++i) {
            const DraftAsk& a = asks[(size_t) i];
            const int k = (int) a.tokens.size();
            d.h_ctl[2 * i] = a.pos0, d.h_ctl[2 * i + 1] = tag;
            for (int t = 0; t < k; ++t) {
                d.h_pos[r + t] = a.pos0 + t;
                d.h_rows[r + t] = d.pos + r + t;
                d.h_rows[MAXT + r + t] = b.lanes[(size_t) a.lane].pt;
            }
            // the penalized tokens in this card's slice of the draft vocabulary: {how many, indexes, counts}
            int* hp = d.h_pen + (size_t) i * PW;
            int m = 0;
            if (a.pen) {
                d.h_par[3 * i] = a.row.repeat, d.h_par[3 * i + 1] = a.row.freq, d.h_par[3 * i + 2] = a.row.present;
                for (const auto& [tok, cnt] : a.row.counts) {
                    const int di = tok >= 0 && tok < (int) draft_index_.size() ? draft_index_[(size_t) tok] : -1;
                    if (di >= mc.dv0 && di < mc.dv1) hp[1 + m] = di - mc.dv0, hp[1 + PEN_CAP + m] = cnt, ++m;
                }
                std::memmove(hp + 1 + m, hp + 1 + PEN_CAP, (size_t) m * 4);
            } else {
                d.h_par[3 * i] = 1.f, d.h_par[3 * i + 1] = d.h_par[3 * i + 2] = 0.f;
            }
            hp[0] = m;
            up(d.pen + (size_t) i * PW, hp, (size_t) (1 + 2 * m) * 4);
            ck(cudaMemcpyAsync(b.mtp_src + (size_t) r * ROW_W, draft_src(b, from_main) + (size_t) a.src * ROW_W, (size_t) k * ROW_W * 4, cudaMemcpyDeviceToDevice, b.st),
               "draft source rows");
            r += k;
        }
        up(b.mtp_emb, h_.mtp_emb, (size_t) T * N * 4);
        up(d.ctl, d.h_ctl, (size_t) n * 2 * 4);
        up(d.pos, d.h_pos, (size_t) T * 4);
        up(d.par, d.h_par, (size_t) n * 3 * 4);
        up(d.rows, d.h_rows, (size_t) 2 * MAXT * sizeof(const int*));
        ck(cudaEventRecord(b.ev0, b.st), "event");
        mtp_enqueue_lanes(c, asks);
        const int nv = mc.dv1 - mc.dv0;
        if (cands && nv > 0) {   // the asks' last rows are penalized already
            ck(cudaMemsetAsync(b.mtp_tk_err, 0, 4, b.st), "draft top err");
            fnx::top_tokens(b.mtp_logits, nv, T, mc.dv0, d.zero, d.zero, d.zero, 1, d.par, d.tk_v, d.tk_i, b.mtp_tk_err, b.st);
        }
        ck(cudaEventRecord(b.ev1, b.st), "event");
        auto down = [&](void* host, const void* dev, size_t bytes) { ck(cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, b.st), "drafts"); };
        down(h_.bv + (size_t) c * MAXT, b.mtp_bv, (size_t) T * 4);
        down(h_.bi + (size_t) c * MAXT, b.mtp_bi, (size_t) T * 4);
        down(&h_.err[c], err_word(b), 4);
        if (cands && nv > 0) {
            down(d.h_tk_v, d.tk_v, (size_t) T * TOPK_N * 4);
            down(d.h_tk_i, d.tk_i, (size_t) T * TOPK_N * 4);
            down(h_.mtp_tk_err + c, b.mtp_tk_err, 4);
        }
        ck(cudaStreamSynchronize(b.st), "draft sync");
        ck(cudaEventElapsedTime(&took[(size_t) c], b.ev0, b.ev1), "event time");
    });
    unsigned err = 0;
    last_draft_gpu_ms = 0.0;
    for (int c = 0; c < NCARD; ++c)
        if (card_drafts(c)) err |= h_.err[c], last_draft_gpu_ms = std::max(last_draft_gpu_ms, (double) took[(size_t) c]);
    if (const char* e = window_error(err, true)) throw std::runtime_error(std::string("draft: ") + e);
    int r = -1;
    for (int i = 0; i < n; ++i) {
        r += (int) asks[(size_t) i].tokens.size();   // the ask's last row
        auto best = [&](int c) { return h_.bv[(size_t) c * MAXT + (size_t) r]; };
        int at = stage(stages().draft).c0;
        for (int c = at + 1; c < NCARD; ++c)
            if (mtp_->cards[c].dv1 > mtp_->cards[c].dv0 && best(c) > best(at)) at = c;
        Drafted& d = out[(size_t) i];
        d.tok = mtp_->vocab[h_.bi[(size_t) at * MAXT + (size_t) r]];
        if (!cands) continue;
        for (int c = 0; c < NCARD; ++c) {
            if (mtp_->cards[c].dv1 <= mtp_->cards[c].dv0) continue;
            if (h_.mtp_tk_err[c] & 16u) throw std::runtime_error("draft: the draft layer's logits hold a NaN or inf");
            const CardBuf::DraftLanes& dl = cb_[c]->dl;
            for (int k = 0; k < TOPK_N; ++k)
                d.cands.emplace_back(dl.h_tk_v[(size_t) r * TOPK_N + (size_t) k], mtp_->vocab[dl.h_tk_i[(size_t) r * TOPK_N + (size_t) k]]);
        }
        std::sort(d.cands.begin(), d.cands.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        d.cands.resize(TOPK_N);
    }
    last_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

}  // namespace fnx

FNX_CODE_MODULE
