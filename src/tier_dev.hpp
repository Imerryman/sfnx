// The cards' side of the CPU pool's mailbox (src/cpu_mailbox.hpp), as plain functions that both the publish and wait
// kernels (src/tier_kernels.cuh) and the CPU tests (tools/tier_test.cpp, through FakeCard below) run, so the tests hold
// the kernels' own logic: the call's number, how a window's picks become the request's entries (one cold expert each
// with every window row that picked it, across lanes and draft rows), the answer's states, and the window's error bits.
//
// A window of T rows has n = T * k picks, pick i the expert expert[i] of row i / k (a row's k experts are distinct).
// Pass 1, a thread a pick: first_cold(i) is the first pick of pick i's expert when that expert is cold (no VRAM copy),
// -1 for a VRAM pick. Pass 2, from every pick's first_cold: entry_of(i) gives the entry (the first picks before its
// first, in pick order), the pick's place among its expert's picks (its rank: rows ascend) and the entry's row count.
// Every value depends on the picks alone, so the entries are the same whatever order threads run in.
#pragma once

#include <cstdint>

#include "cpu_mailbox.hpp"

namespace fnx::tier {

// a request's number: the window's tag (the device's ctl[1]) x 64 + the call (Nano and ds41 use the layer number), so a
// graph replay gets a fresh number from the tag it reads at run time
constexpr int CALLS = 64;
FNX_HD uint32_t call_seq(uint32_t tag, int call) { return tag * (uint32_t) CALLS + (uint32_t) call; }

template <typename Cold>
FNX_HD int first_cold(const int* expert, int i, Cold cold) {
    const int e = expert[i];
    if (!cold(e)) return -1;
    for (int j = 0; j < i; ++j)
        if (expert[j] == e) return j;
    return i;
}

// false for a VRAM pick; else its entry, its rank in the entry and (meaningful on every pick) the entry's rows
FNX_HD bool entry_of(const int* first, int n, int i, int* entry, int* rank, int* rows) {
    const int f = first[i];
    if (f < 0) return false;
    int en = 0;
    for (int j = 0; j < f; ++j) en += first[j] == j;
    int rk = 0, cnt = 0;
    for (int j = 0; j < n; ++j)
        if (first[j] == f) {
            rk += j < i;
            ++cnt;
        }
    *entry = en;
    *rank = rk;
    *rows = cnt;
    return true;
}

// the request's entries: the distinct cold experts
FNX_HD int entry_count(const int* first, int n) {
    int c = 0;
    for (int j = 0; j < n; ++j) c += first[j] == j;
    return c;
}
FNX_HD int cold_count(const int* first, int n) {
    int c = 0;
    for (int j = 0; j < n; ++j) c += first[j] >= 0;
    return c;
}

// what an answer slot's seq says about call seq
enum WaitState : int { W_PENDING = 0, W_DONE = 1, W_ABORT = 2 };
FNX_HD int wait_state(uint32_t got, uint32_t seq) { return got == seq ? W_DONE : got == (seq ^ cpu::MB_ABORT) ? W_ABORT : W_PENDING; }

// the window's error bits a call sets (the engine's error word; Nano's window_error names them)
constexpr unsigned ERR_TIMEOUT = 1u << 12;   // the CPU pool's answer did not come within the wait limit
constexpr unsigned ERR_ABORT = 1u << 13;     // the host refused the call or stopped (resp.err says why)

// card 0's counters (u64), and per layer
enum Stat : int {
    S_CALLS = 0,      // calls (a window's MoE layers)
    S_PUBLISHED,      // calls with a cold expert (the rest answered themselves)
    S_PICKS,          // picks
    S_COLD,           // cold picks (the CPU's rows, summed over entries)
    S_ENTRIES,        // entries (distinct cold experts a call, summed)
    S_WAIT_NS,        // card 0's time spinning on answers
    S_WAITS,          // waits that found no answer yet (exposed)
    S_LAST_ERR,       // the last refusal's MbErr (0xffff: a timeout)
    S_N
};
enum LStat : int { L_CALLS = 0, L_COLD, L_ENTRIES, L_WAIT_NS, L_N };

#if !defined(__CUDA_ARCH__)
// The card's side of a call on the host, with the kernels' functions, for the tests: publish (or answer itself) and
// wait. x86's ordering (no store reordered with stores, no load with loads) stands in for __threadfence_system and
// ld.acquire.sys.
struct FakeCard {
    cpu::MbLayout L;
    void* base = nullptr;
    int k = 0;   // picks a row

    // returns the entries published (0: answered itself). expert / w: the window's T * k picks; cold(e); q8: T rows
    template <typename Cold>
    int publish(uint32_t seq, int layer, int T, const int* expert, const float* w, Cold cold, const void* q8) const {
        const int n = T * k;
        int first[cpu::MB_ROWS * 32];
        for (int i = 0; i < n; ++i) first[i] = first_cold(expert, i, cold);
        const int ne = entry_count(first, n);
        if (ne == 0) {
            __atomic_store_n(&L.resp(base, L.slot_of(seq))->seq, seq, __ATOMIC_RELEASE);
            return 0;
        }
        cpu::mb_fit(L, T, ne);   // the bound the publish kernel checks too: past it the request runs out of its slot
        cpu::MbReqHead* r = L.req(base, L.slot_of(seq));
        cpu::MbEnt* E = L.ent(r);
        for (int i = 0; i < ne; ++i) E[i] = cpu::MbEnt{};
        for (int i = 0; i < n; ++i) {
            int en, rk, rows;
            if (!entry_of(first, n, i, &en, &rk, &rows)) continue;
            if (rk == 0) E[en].expert = expert[i], E[en].n = rows;
            E[en].row[rk] = (uint8_t) (i / k);
            E[en].w[rk] = w[i];
        }
        r->layer = (uint16_t) layer;
        r->nrows = (uint16_t) T;
        r->nent = (uint16_t) ne;
        r->flags = 0;
        const uint8_t* src = (const uint8_t*) q8;
        uint8_t* dst = L.q8(r);
        for (size_t i = 0; i < (size_t) T * L.q8_row(); ++i) dst[i] = src[i];
        __atomic_store_n(&r->seq, seq, __ATOMIC_RELEASE);
        return ne;
    }
    // spins as the wait kernel does: W_DONE, W_ABORT, or -1 (no answer within limit_ns of now_ns)
    template <typename Now>
    int wait(uint32_t seq, uint64_t limit_ns, Now now_ns, uint32_t* err = nullptr) const {
        const cpu::MbRespHead* a = L.resp(base, L.slot_of(seq));
        const uint64_t t0 = now_ns();
        for (unsigned spin = 0;; ++spin) {
            const int s = wait_state(__atomic_load_n(&a->seq, __ATOMIC_ACQUIRE), seq);
            if (s == W_ABORT && err) *err = __atomic_load_n(&a->err, __ATOMIC_RELAXED);
            if (s != W_PENDING) return s;
            if ((spin & 255u) == 0 && now_ns() - t0 > limit_ns) return -1;
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
    }
};
#endif

}  // namespace fnx::tier
