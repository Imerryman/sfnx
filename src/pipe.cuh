// The pipeline stages' hand-off on the cards (ds41 WP5; pipe.hpp's PipeLink): a window's rows from the last layer of one
// stage to the first of the next, through page-locked host memory both stages' cards map. Generalized from the
// two-process prototype's kernels (branch nano-pipe, nano_engine.cu: the fenced copy, the release of a window number at
// system scope, the acquire spin with a timeout): here one process, a link of slots in its own mapped memory, every
// card of the sending stage storing its share of the rows over its own link with a flag of its own, and a row's payload
// the model's.
//
// A row's payload (PipeRow): up to PIPE_PIECES pieces back to back, each a device array of rows (bytes a row, a row
// stride), 16-byte multiples and aligned. Nano's is one piece, its three streams; ds41's (WP9) its four streams, then
// per query layer 20's candidate block ids and the latest index source's top-512 ids, then the source-20 K/V records the
// window completed (WP8's integration contract). Prompt chunks cross the same way through a link of their own (bigger
// rows; the hand-off number passed by value, as a chunk runs uncaptured).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "pipe.hpp"

namespace fnx {

constexpr int PIPE_PIECES = 6;
struct PipeRow {
    char* p[PIPE_PIECES] = {};
    int bytes[PIPE_PIECES] = {};
    long long stride[PIPE_PIECES] = {};   // bytes from a row to the next
    int n = 0;
    int row_bytes() const {
        int s = 0;
        for (int i = 0; i < n; ++i) s += bytes[i];
        return s;
    }
    void add(void* ptr, int b, long long st) {
        if (n == PIPE_PIECES) throw std::runtime_error("pipe: more than " + std::to_string(PIPE_PIECES) + " pieces a row");
        if (b <= 0 || b % 16 || st % 16 || ((uintptr_t) ptr & 15u))
            throw std::runtime_error("pipe: a row piece of " + std::to_string(b) + " bytes, stride " + std::to_string(st) + ": 16-byte multiples, aligned");
        p[n] = (char*) ptr, bytes[n] = b, stride[n] = st;
        ++n;
    }
};

// a copy's blocks: one thread a word, up to 64 blocks
constexpr int PIPE_BLOCKS = 64;
inline int pipe_blocks(long long words) { return words >= PIPE_BLOCKS * 256 ? PIPE_BLOCKS : words <= 256 ? 1 : (int) ((words + 255) / 256); }

// word w (16 bytes) of row r's payload: its piece's address
__device__ __forceinline__ uint4* pipe_word(const PipeRow& pr, int r, int w) {
    int off = w * 16, k = 0;
    while (k + 1 < pr.n && off >= pr.bytes[k]) off -= pr.bytes[k++];
    return (uint4*) (pr.p[k] + (long long) r * pr.stride[k] + off);
}

// a link's slots as a kernel finds one: slot `fixed`, or (fixed < 0; ds41 WP5b) the hand-off number modulo the slots, so
// one captured graph serves every slot (two processes number their windows alike)
struct PipeSlots {
    char* rows;            // slot 0's rows
    unsigned* flags;       // slot 0's flags (this card's, for a send)
    size_t slot_bytes;     // a slot's rows
    int flag_words;        // a slot's flags
    int slots, fixed;
    __device__ __forceinline__ int of(unsigned s) const { return fixed >= 0 ? fixed : (int) (s % (unsigned) slots); }
};
inline PipeSlots pipe_slots(const PipeLink& L, int slot, int k) {
    return {L.rows, L.flags + (size_t) k * PIPE_FLAG_WORDS, L.slot_bytes(), L.senders * PIPE_FLAG_WORDS, L.slots, slot};
}

// the sending stage's card: rows [r0, r1) of the window from its pieces into the slot's rows, then (the last block to be
// through; each fences its stores at system scope, once, behind its barrier, before it counts) its flag = the window's
// hand-off number, a release at system scope. seqp: the number in device memory (a window's graph), else seq
static __global__ void __launch_bounds__(256) k_pipe_send(PipeRow src, PipeSlots ps, int row_bytes, const int* seqp, unsigned seq,
                                                          int r0, int r1, unsigned* count) {
    const unsigned s = seqp ? (unsigned) *seqp : seq;
    const int sl = ps.of(s);
    char* rows = ps.rows + (size_t) sl * ps.slot_bytes;
    unsigned* flag = ps.flags + (size_t) sl * ps.flag_words;
    const int rw = row_bytes / 16, nw = (r1 - r0) * rw;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < nw; e += gridDim.x * blockDim.x) {
        const int r = r0 + e / rw, w = e % rw;
        *(uint4*) (rows + (size_t) r * row_bytes + (size_t) w * 16) = *pipe_word(src, r, w);
    }
    __syncthreads();
    if (threadIdx.x) return;
    __threadfence_system();
    if (atomicAdd(count, 1u) + 1u == gridDim.x) {
        *count = 0u;
        __threadfence_system();   // the other blocks' fenced stores, seen through the counter, come before the flag
        asm volatile("st.release.sys.u32 [%0], %1;" ::"l"(flag), "r"(s) : "memory");
    }
}

// the receiving stage's card, in two launches. First one block, a thread a sending card: until that card's flag holds the
// window's number, then a fence at system scope. A flag that does not come in PIPE_WAIT_S sets PIPE_ERR (the window runs
// to its end and the engine throws). One block looks, not each of the copy's: their reads of one flag go over the link one
// after another, ~2 us each, and made 64 blocks take 120 us for a row
static __global__ void k_pipe_wait(PipeSlots ps, const int* seqp, unsigned seq, unsigned* err) {
    const unsigned s = seqp ? (unsigned) *seqp : seq;
    const unsigned* f = ps.flags + (size_t) ps.of(s) * ps.flag_words + (size_t) threadIdx.x * PIPE_FLAG_WORDS;
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (*(const volatile unsigned*) f != s) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > PIPE_WAIT_S * 1000000000ull) {
            atomicOr(err, PIPE_ERR);
            return;
        }
        __nanosleep(128);
    }
    __threadfence_system();
}
// then all T rows of the slot into its pieces, which stay as they were after a flag that did not come
static __global__ void __launch_bounds__(256) k_pipe_recv(PipeSlots ps, int row_bytes, PipeRow dst, const int* seqp, unsigned seq, int T,
                                                          const unsigned* err) {
    if (*(const volatile unsigned*) err & PIPE_ERR) return;
    const char* rows = ps.rows + (size_t) ps.of(seqp ? (unsigned) *seqp : seq) * ps.slot_bytes;
    const int rw = row_bytes / 16, nw = T * rw;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < nw; e += gridDim.x * blockDim.x) {
        const int r = e / rw, w = e % rw;
        *pipe_word(dst, r, w) = __ldcv((const uint4*) (rows + (size_t) r * row_bytes + (size_t) w * 16));
    }
}

// card k of the sending stage's ring (of `senders`): its rows of a window of T, rows [k T / senders, (k + 1) T / senders)
inline int pipe_share_lo(int T, int k, int senders) { return (int) ((long long) T * k / senders); }

// the launches (on stream st; checked). link slot `slot` (PIPE_BY_NUMBER: the number's, ds41 WP5b); count: the card's own
// block counter (device, zeroed)
constexpr int PIPE_BY_NUMBER = -1;
inline void pipe_send(const PipeLink& L, int slot, const PipeRow& src, int k, int T, const int* seqp, unsigned seq, unsigned* count, cudaStream_t st) {
    if (src.row_bytes() != L.row_bytes || T < 1 || T > L.rows_max || k < 0 || k >= L.senders || slot < PIPE_BY_NUMBER || slot >= L.slots)
        throw std::runtime_error("pipe send: a row of " + std::to_string(src.row_bytes()) + " bytes (the link's " + std::to_string(L.row_bytes) + "), " +
                                 std::to_string(T) + " rows (at most " + std::to_string(L.rows_max) + "), card " + std::to_string(k) + " of " +
                                 std::to_string(L.senders) + ", slot " + std::to_string(slot));
    const int r0 = pipe_share_lo(T, k, L.senders), r1 = pipe_share_lo(T, k + 1, L.senders);
    k_pipe_send<<<pipe_blocks((long long) (r1 - r0) * L.row_bytes / 16), 256, 0, st>>>(src, pipe_slots(L, slot, k), L.row_bytes, seqp, seq, r0, r1, count);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("pipe send: ") + cudaGetErrorString(e));
}
inline void pipe_recv(const PipeLink& L, int slot, const PipeRow& dst, int T, const int* seqp, unsigned seq, unsigned* err, cudaStream_t st) {
    if (dst.row_bytes() != L.row_bytes || T < 1 || T > L.rows_max || slot < PIPE_BY_NUMBER || slot >= L.slots)
        throw std::runtime_error("pipe receive: a row of " + std::to_string(dst.row_bytes()) + " bytes (the link's " + std::to_string(L.row_bytes) +
                                 "), " + std::to_string(T) + " rows (at most " + std::to_string(L.rows_max) + "), slot " + std::to_string(slot));
    const PipeSlots ps = pipe_slots(L, slot, 0);
    k_pipe_wait<<<1, L.senders, 0, st>>>(ps, seqp, seq, err);
    k_pipe_recv<<<pipe_blocks((long long) T * L.row_bytes / 16), 256, 0, st>>>(ps, L.row_bytes, dst, seqp, seq, T, err);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("pipe receive: ") + cudaGetErrorString(e));
}

// a link's memory: page-locked, mapped, portable (every card reads and writes it in place at the host's address, UVA),
// flags zeroed (a number is never 0: the engine's hand-off numbers start at 1). own_pinned_fn takes each allocation
// (the engine's owned list frees it)
template <typename Own> PipeLink pipe_link_alloc(int slots, int rows_max, int row_bytes, int senders, Own own_pinned_fn) {
    if (slots < 1 || rows_max < 1 || row_bytes < 16 || row_bytes % 16 || senders < 1)
        throw std::runtime_error("pipe link: " + std::to_string(slots) + " slots of " + std::to_string(rows_max) + " rows of " + std::to_string(row_bytes) +
                                 " bytes from " + std::to_string(senders) + " cards");
    PipeLink L;
    L.slots = slots, L.rows_max = rows_max, L.row_bytes = row_bytes, L.senders = senders;
    auto get = [&](size_t bytes) {
        void* p = nullptr;
        const cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped);
        if (e != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error("pipe link: page-locked mapped host memory for " + std::to_string(bytes >> 20) + " MiB: " + cudaGetErrorString(e));
        }
        own_pinned_fn(p);
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, p, 0) != cudaSuccess || dp != p) {
            cudaGetLastError();
            throw std::runtime_error("pipe link: mapped host memory has another address on the cards (no UVA)");
        }
        std::memset(p, 0, bytes);
        return (char*) p;
    };
    L.rows = get((size_t) slots * L.slot_bytes());
    L.flags = (unsigned*) get((size_t) slots * senders * PIPE_FLAG_WORDS * sizeof(unsigned));
    return L;
}

}  // namespace fnx
