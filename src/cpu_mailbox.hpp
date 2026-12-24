// The CPU expert pool's mailbox: how a stage's lead card hands the host the window's cold experts (an FFN call's
// experts no card holds) and waits for their partial outputs (src/cpu_pool.hpp serves it). Plain structs and byte
// offsets, so the cards' publish and wait kernels (WP6) and the host share one definition.
//
// One mailbox a stage: slots of [request | response] in host memory the lead card maps (cudaHostAlloc portable |
// mapped, write-back: never write-combined, the host reads the requests and the pool's workers write the parts).
// A request is one FFN call of a window: its seq is the window's tag (the device's ctl[1]) x 64 + the call, so a graph
// replay gets a fresh number, and it goes in slot seq % slots. A stage runs its layers in order and waits for each
// call's answer before the next call, so a slot is free again once its answer was read.
//
// The device's side of one call (and FakeDevice below, which the tests drive the same way):
//   1. no cold expert in the window: resp.seq = seq (a system-scope release store), nothing published, no host work;
//   2. else the request: layer, nrows, nent, the entries (one cold expert each, with every window row that picked it:
//      the batching over lanes and draft rows is the router's one job per distinct expert), the window's q8_1 rows of
//      the FFN input (the engine's xq buffer, k_in values a row, ggml's block_q8_1), then __threadfence_system() and
//      a system-scope release store of req.seq;
//   3. the shared and VRAM experts run while the host computes;
//   4. before the ring sum, an acquire spin at system scope on resp.seq (ld.acquire.sys, as ngram_wait_copy_k): seq
//      means resp.rows and the parts are there (part p of row t for every row in resp.rows, rows not in it untouched);
//      seq ^ MB_ABORT means the host refused it (resp.err says why: the window must throw); no answer in the card's
//      wait limit is an error bit too.
// The host (MbService, cpu_pool.hpp) polls req.seq of every slot with acquire loads, copies the request (head,
// entries, rows) into its own memory and checks and computes that copy on its NUMA parts' pools, writes resp.rows /
// resp.err, then release-stores resp.seq. The pool's workers write the parts before the service thread takes their
// done counts (acquire), so the parts are visible before resp.seq.
// A card that gave up on a call (its wait limit) may publish that slot's next call at once, even while the service
// still computes the abandoned one: the service never reads the live slot after its copy, so the abandoned call's
// computation stays within its own copy (and its answer, under the old seq, is never read); a call whose slot was
// republished before its copy was made is answered seq ^ MB_ABORT with MB_ERR_STALE.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifndef FNX_HD
#ifdef __CUDACC__
#define FNX_HD __host__ __device__ __forceinline__
#else
#define FNX_HD inline
#endif
#endif

namespace fnx::cpu {

constexpr int MB_ROWS = 32;       // ds41 WP11b: six block lanes carry 30 rows
constexpr int MB_ENT_ROWS = 32;   // window rows an entry has at most: one expert's rows in a window
constexpr int MB_MAX_PARTS = 4;   // partial outputs a row (the pool's NUMA parts)
// resp.seq = seq ^ MB_ABORT: the host refused or could not compute the request. Requests number 1 .. MB_SEQ_END - 1
// (tags stay below 2^24, so tag x 64 + call stays below 2^30): seq ^ MB_ABORT is never a request's seq, and 0 is
// never one either (a fresh slot's)
constexpr uint32_t MB_ABORT = 0x40000000u;
constexpr uint32_t MB_SEQ_END = MB_ABORT;

// resp.err of an aborted request
enum MbErr : uint32_t {
    MB_OK = 0,
    MB_ERR_SEQ = 1,      // seq 0, at or past MB_SEQ_END, or not this slot's (seq % slots)
    MB_ERR_LAYER = 2,    // a layer the pool has no cold slots for
    MB_ERR_ROWS = 3,     // nrows 0 or past MB_ROWS
    MB_ERR_NENT = 4,     // more entries than the mailbox holds
    MB_ERR_EXPERT = 5,   // an expert id past the layer's experts, or one expert in two entries
    MB_ERR_COLD = 6,     // an expert with no copy in the RAM arena (the tier's tables and the device's disagree)
    MB_ERR_ENTRY = 7,    // an entry's row count outside 1 .. MB_ENT_ROWS, a row past nrows, or a row twice
    MB_ERR_WEIGHT = 8,   // a routing weight that is not finite
    MB_ERR_STOP = 9,     // the service stopped (or the engine aborted the calls in flight) before computing it
    MB_ERR_POOL = 10,    // the pool refused or failed: another thread held run(), or the host code threw (its message is on stderr)
    MB_ERR_STALE = 11,   // the slot held another call by the time its copy was made (its card gave up on this one)
    MB_ERR_LIMIT = 12,   // a request of legal counts and more entry rows than the pool holds (PoolOpts::max_rows)
};

// one cold expert and the window rows that picked it
struct MbEnt {
    int32_t expert;              // the expert's id in the layer
    int32_t n;                   // rows, 1 .. MB_ENT_ROWS
    uint8_t row[MB_ENT_ROWS];    // window rows (indexes into the request's q8_1 rows), distinct
    float w[MB_ENT_ROWS];        // their routing weights (applied after the expert's down, as the VRAM experts' are)
};
static_assert(sizeof(MbEnt) == 168, "MbEnt: the device writes it field by field at these offsets");

struct MbReqHead {   // a request's first 64 bytes
    uint32_t seq;      // written last by the device
    uint16_t layer;    // the model's layer number
    uint16_t nrows;    // window rows published, 1 .. MB_ROWS
    uint16_t nent;     // entries, 0 .. the layout's max_ent (0: answered with no rows)
    uint16_t flags;    // 0 (no flag is defined yet)
    uint32_t pad[13];
};
static_assert(sizeof(MbReqHead) == 64, "MbReqHead: one cache line");

struct MbRespHead {   // a response's first 64 bytes
    uint32_t seq;     // written last by the host: the request's seq, or seq ^ MB_ABORT
    uint32_t rows;    // bit t: part[p][t] holds window row t's partial output for every part p
    uint32_t err;     // MbErr: 0 when answered
    uint32_t parts;   // how many there are for the card to add up: one for each of the pool's NUMA nodes, or 1 if the pool has done it (SvcOpts::sum)
    uint32_t pad[12];
};
static_assert(sizeof(MbRespHead) == 64, "MbRespHead: one cache line");

FNX_HD size_t mb_align64(size_t n) { return (n + 63) / 64 * 64; }

// Where everything is in a mailbox of `slots` slots (a power of two, at most 64, as the 64 calls of a tag).
// Request s at base + s * slot_bytes(): its head, the entries (max_ent of MbEnt from byte 64), then MB_ROWS q8_1 rows
// of k_in values (k_in / 32 blocks of 36 bytes: f16 d, f16 sum, 32 int8). Its response right after: the head, then
// part p's row t (n_out f32, a 64-byte aligned row) at part_off + (p * MB_ROWS + t) * part_row().
struct MbLayout {
    int k_in = 0;      // the experts' input width (gate / up columns)
    int n_out = 0;     // their output width (down rows)
    int parts = 0;     // partial outputs a row
    int max_ent = 0;   // entries a request holds at most
    int slots = 0;

    FNX_HD size_t q8_row() const { return (size_t) k_in / 32 * 36; }
    FNX_HD size_t ent_off() const { return 64; }
    FNX_HD size_t q8_off() const { return mb_align64(64 + (size_t) max_ent * sizeof(MbEnt)); }
    FNX_HD size_t req_bytes() const { return mb_align64(q8_off() + (size_t) MB_ROWS * q8_row()); }
    FNX_HD size_t part_row() const { return mb_align64((size_t) n_out * 4) / 4; }   // floats
    FNX_HD size_t part_off() const { return 64; }
    FNX_HD size_t resp_bytes() const { return 64 + (size_t) parts * MB_ROWS * part_row() * 4; }
    FNX_HD size_t slot_bytes() const { return req_bytes() + resp_bytes(); }
    FNX_HD size_t bytes() const { return (size_t) slots * slot_bytes(); }
    FNX_HD int slot_of(uint32_t seq) const { return (int) (seq & (uint32_t) (slots - 1)); }
    FNX_HD bool ok() const {
        return k_in > 0 && k_in % 32 == 0 && n_out > 0 && n_out % 8 == 0 && parts >= 1 && parts <= MB_MAX_PARTS &&
               max_ent >= 1 && max_ent <= 65535 && slots >= 1 && slots <= 64 && (slots & (slots - 1)) == 0;
    }

    FNX_HD MbReqHead* req(void* base, int s) const { return (MbReqHead*) ((char*) base + (size_t) s * slot_bytes()); }
    FNX_HD MbEnt* ent(MbReqHead* r) const { return (MbEnt*) ((char*) r + ent_off()); }
    FNX_HD uint8_t* q8(MbReqHead* r) const { return (uint8_t*) r + q8_off(); }
    FNX_HD MbRespHead* resp(void* base, int s) const {
        return (MbRespHead*) ((char*) base + (size_t) s * slot_bytes() + req_bytes());
    }
    FNX_HD float* part(MbRespHead* r, int p, int t) const {
        return (float*) ((char*) r + part_off()) + ((size_t) p * MB_ROWS + t) * part_row();
    }
};

#if !defined(__CUDA_ARCH__)
// What a call must fit into before anything is written to its slot: MB_ROWS rows at most, no more entries than the
// layout holds, and a layout that says what it holds. A device that writes past either runs past the slot into what
// follows (the host would then read that as part of the request), so every publisher checks these first: FakeDevice and
// FakeCard below do, and the cards' publish kernel must too. Loud rather than a clamp: a caller that trips this has a
// mailbox too small for the windows it publishes.
inline void mb_fit(const MbLayout& L, int nrows, int nent) {
    if (!L.ok() || nrows < 1 || nrows > MB_ROWS || nent < 0 || nent > L.max_ent) {
        std::fprintf(stderr,
                     "mailbox: a call of %d rows and %d entries does not fit a slot (at most %d rows, %d entries; layout %s: "
                     "k_in %d n_out %d parts %d max_ent %d slots %d)\n",
                     nrows, nent, MB_ROWS, L.max_ent, L.ok() ? "ok" : "invalid", L.k_in, L.n_out, L.parts, L.max_ent, L.slots);
        std::abort();
    }
}

// The device's side of the protocol on the host, for the tests (and as its plain statement): what WP6's publish and
// wait kernels do, with x86's ordering (stores are not reordered with stores, loads not with loads) where the cards
// use __threadfence_system and ld.acquire.sys.
struct FakeDevice {
    MbLayout L;
    void* base = nullptr;

    enum Wait { DONE, ABORTED, TIMEOUT };

    // step 2: the request of call `seq` (its slot's previous answer must have been read)
    void publish(uint32_t seq, int layer, int nrows, const void* q8_rows, const MbEnt* ents, int nent) const {
        mb_fit(L, nrows, nent);
        MbReqHead* r = L.req(base, L.slot_of(seq));
        r->layer = (uint16_t) layer;
        r->nrows = (uint16_t) nrows;
        r->nent = (uint16_t) nent;
        r->flags = 0;
        MbEnt* e = L.ent(r);
        for (int i = 0; i < nent; ++i) e[i] = ents[i];
        const uint8_t* src = (const uint8_t*) q8_rows;
        uint8_t* dst = L.q8(r);
        for (size_t i = 0; i < (size_t) nrows * L.q8_row(); ++i) dst[i] = src[i];
        __atomic_store_n(&r->seq, seq, __ATOMIC_RELEASE);
    }
    // step 1: a call with no cold expert answers itself
    void self_answer(uint32_t seq) const {
        MbRespHead* a = L.resp(base, L.slot_of(seq));
        __atomic_store_n(&a->seq, seq, __ATOMIC_RELEASE);
    }
    // step 4: spin until the answer, the host's abort or `timeout_ns` (steady_clock-like nanoseconds from now_ns)
    template <typename Now>
    Wait wait(uint32_t seq, uint64_t timeout_ns, Now now_ns, uint32_t* err = nullptr) const {
        const MbRespHead* a = L.resp(base, L.slot_of(seq));
        const uint64_t t0 = now_ns();
        for (unsigned spin = 0;; ++spin) {
            const uint32_t s = __atomic_load_n(&a->seq, __ATOMIC_ACQUIRE);
            if (s == seq) return DONE;
            if (s == (seq ^ MB_ABORT)) {
                if (err) *err = __atomic_load_n(&a->err, __ATOMIC_RELAXED);
                return ABORTED;
            }
            if ((spin & 255u) == 0 && now_ns() - t0 > timeout_ns) return TIMEOUT;
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
    }
};
#endif

}  // namespace fnx::cpu
