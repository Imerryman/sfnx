// The prompt path's chunk sum on the copy engines (pf_common.cuh, pf_ring_run) as a list of steps for card g of n: a
// reduce-scatter then an all-gather round the ring, each card sending only to the next. The rows are cut in n parts
// (part k: rows [k C / n, (k + 1) C / n)); card g sends its own addend of part g to g + 1, each card after adds its own
// and sends it on (hop s carries part g - s), so card g finishes part g + 1 after n - 1 hops; the finished parts then go
// round n - 1 times more (forwarded n - 2 times). Two cards: halves, one hop each way. Plain C++ (no CUDA), so
// tools/pf_ring_plan_test.cpp checks it on the CPU: the same steps as the two- and three-card sequences, and every
// count's sum complete with nothing read before its flag.
#pragma once

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fnx {

struct PfRingOp {
    enum Kind {
        PACK,      // this card's addend of part `part` (x's rows) to the send buffer as f16
        ADD,       // receive slot `hop` + this card's addend of `part`: into the send buffer, or (fin) the gathered
                   // rows' place for that part (finished)
        SEND,      // the send buffer to the next card's receive slot `hop` (part's rows)
        PASS,      // the finished part `part` from the gathered rows to the same place on the next card
        SIGNAL,    // flag `step` on the next card (after this card's copies so far)
        WAIT,      // until this card's flag `step` is set
        OUT        // the gathered rows (every part finished) back into x
    };
    Kind k;
    int part = -1, hop = -1, step = -1;
    bool fin = false;
    bool operator==(const PfRingOp& o) const { return k == o.k && part == o.part && hop == o.hop && step == o.step && fin == o.fin; }
};

// flags a set holds: a sum's 2 n - 2 steps, four at least (two cards' set laid out as three cards')
constexpr int pf_ring_steps(int n) { return 2 * n - 2 > 4 ? 2 * n - 2 : 4; }

// Seed the waits at the same number as the counter. A GEQ stream wait compares the signed difference, so zero
// can look newer once the counter is more than 2^31 ahead of it.
template <typename Fill>
void pf_seed_flags(unsigned start, std::initializer_list<std::pair<unsigned*, std::size_t>> flags, Fill fill) {
    for (const auto& [dst, words] : flags)
        if (dst) fill(dst, start, words);
}

// Leave a whole pass of headroom even when a flag has stayed idle since the last reset.
constexpr bool pf_seq_needs_reset(unsigned seq) { return seq >= (1u << 30); }

template <class Chunks>
bool pf_beside_pass(int hc_rows, const Chunks& chunks, int short_rows, bool staging, bool overlap, bool moe_q8) {
    return hc_rows == 3 && chunks.size() == 2 && !staging && overlap && !moe_q8 &&
           std::all_of(chunks.begin(), chunks.end(), [=](const auto& c) { return (int) c.tokens.size() > short_rows; });
}

// Post every reduce before the first product (which may load a cuBLAS kernel).
// Post every product before any gather can wait for it. If a collective submission
// fails, the remaining producers must publish their flags so the queued peers can drain.
template <class Sum, class Read, class Gather, class Release>
void pf_beside_submit(std::size_t count, Sum sum, Read read, Gather gather, Release release) {
    std::size_t i = 0;
    try {
        for (; i < count; ++i) sum(i);
    } catch (...) {
        for (; i < count; ++i) release(i, false);
        throw;
    }
    for (i = 0; i < count; ++i) read(i);
    try {
        for (i = 0; i < count; ++i) gather(i);
    } catch (...) {
        for (; i < count; ++i) release(i, true);
        throw;
    }
}

template <class Wait, class Take>
void pf_beside_take(Wait wait, Take take) {
    wait();
    take();
}

// All cards publish their part of the final residual before the draft can take it.
template <class Send, class Wait>
void pf_draft_handoff(bool dealt, Send send, Wait wait) {
    send();
    if (dealt) wait();
}

// part card g finishes in the reduce-scatter, and sends first in the all-gather
constexpr int pf_ring_part(int n, int g) { return (g + 1) % n; }

// card g's steps; every op's part is in [0, n), hop in [0, n - 1) and step in [0, pf_ring_steps(n)) where it has one, so
// pf_ring_run indexes its slots and flags with them unchecked
inline std::vector<PfRingOp> pf_ring_plan(int n, int g) {
    if (n < 2 || g < 0 || g >= n)
        throw std::invalid_argument("pf_ring_plan: card " + std::to_string(g) + " of " + std::to_string(n) + " (2 cards at least)");
    using K = PfRingOp;
    auto mod = [n](int v) { return ((v % n) + n) % n; };
    std::vector<PfRingOp> ops;
    ops.push_back({K::PACK, g});
    ops.push_back({K::SEND, g, 0});
    ops.push_back({K::SIGNAL, -1, -1, 0});
    for (int s = 1; s < n - 1; ++s) {   // hop s: part g - s with s addends; add mine, on to g + 1
        ops.push_back({K::WAIT, -1, -1, s - 1});
        ops.push_back({K::ADD, mod(g - s), s - 1});
        ops.push_back({K::SEND, mod(g - s), s});
        ops.push_back({K::SIGNAL, -1, -1, s});
    }
    {   // part g + 1 with the other cards' addends: add mine, finished; keep it, send it on
        const int c = pf_ring_part(n, g);
        ops.push_back({K::WAIT, -1, -1, n - 2});
        PfRingOp add{K::ADD, c, n - 2};
        add.fin = true;
        ops.push_back(add);
        ops.push_back({K::PASS, c});
        ops.push_back({K::SIGNAL, -1, -1, n - 1});
    }
    for (int f = 1; f < n - 1; ++f) {   // part g - f + 1 arrived finished from g - 1: forward it
        ops.push_back({K::WAIT, -1, -1, n - 2 + f});
        ops.push_back({K::PASS, mod(g - f + 1)});
        ops.push_back({K::SIGNAL, -1, -1, n - 1 + f});
    }
    ops.push_back({K::WAIT, -1, -1, 2 * n - 3});   // the last part arrived: all here
    ops.push_back({K::OUT});
    for (const PfRingOp& o : ops)
        if (o.part < -1 || o.part >= n || o.hop < -1 || o.hop >= n - 1 || o.step < -1 || o.step >= pf_ring_steps(n))
            throw std::logic_error("pf_ring_plan: card " + std::to_string(g) + " of " + std::to_string(n) + ": a step out of range");
    return ops;
}

// Keep the ring's add order and the card that finishes each part. Between the halves that card works on the part's
// rows, then puts what it made in the gather buffer. Each half has its own sequence number and buffer set.
inline std::vector<PfRingOp> pf_deal_plan(int n, int g, bool gather) {
    auto ops = pf_ring_plan(n, g);
    const auto first_pass = std::find_if(ops.begin(), ops.end(), [](const PfRingOp& o) { return o.k == PfRingOp::PASS; });
    if (gather) ops.erase(ops.begin(), first_pass);
    else ops.erase(first_pass, ops.end());
    return ops;
}

}  // namespace fnx
