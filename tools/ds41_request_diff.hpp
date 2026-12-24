// Two requests to the CPU pool, or two lists of the experts a card computes itself, byte for byte: what is not the same, in words. For the test that holds one way of making them to another on the cards
// (ds41_share_test); that each fault gets its own name is checked without a card (ds41_contract_test).
// Every byte counts. What the pool reads of a request (CpuPool's service, src/cpu_pool.cpp: the head, `nent` entries up to their `n` rows, `nrows` rows of the input) and what an expert's kernel reads of a job
// (its rows up to `n`) is told apart from what is left behind them, which nobody reads.
#pragma once
#include "../src/cpu_mailbox.hpp"
#include <algorithm>
#include <cstring>
#include <string>

namespace fnx {
struct Unlike {
    size_t read = 0, left = 0;   // bytes that differ in what somebody reads, and behind it
    std::string first, behind;   // the first of each
    explicit operator bool() const { return read || left; }
    std::string text() const { return (read ? first : behind) + " (" + std::to_string(read) + " bytes that somebody reads, " + std::to_string(left) + " behind them)"; }
    // `bytes` at a and b; what: said if they are the first that differ
    template <class F> void hold(bool is_read, const void* a, const void* b, size_t bytes, F what) {
        size_t n = 0;
        for (size_t i = 0; i < bytes; ++i) n += static_cast<const char*>(a)[i] != static_cast<const char*>(b)[i];
        if (!n) return;
        auto& said = is_read ? first : behind;
        if (said.empty()) said = what();
        (is_read ? read : left) += n;
    }
};
template <class X> std::string not_but(X is, X was) { return " " + std::to_string(is) + ", not " + std::to_string(was); }

// was, is: two mailboxes of the same layout, all their slots. How much of a slot is read says the request in `was`.
inline Unlike requests_unlike(const cpu::MbLayout& L, void* was, void* is) {
    Unlike d;
    for (int s = 0; s < L.slots; ++s) {
        cpu::MbReqHead *a = L.req(was, s), *b = L.req(is, s);
        if (!std::memcmp(a, b, L.slot_bytes())) continue;
        const std::string at = "slot " + std::to_string(s) + ": ";
        d.hold(true, &a->seq, &b->seq, 4, [&] { return at + "sequence number" + not_but(b->seq, a->seq); });
        d.hold(true, &a->layer, &b->layer, 2, [&] { return at + "layer" + not_but(b->layer, a->layer); });
        d.hold(true, &a->nrows, &b->nrows, 2, [&] { return at + "rows of the window" + not_but(b->nrows, a->nrows); });
        d.hold(true, &a->nent, &b->nent, 2, [&] { return at + "entries" + not_but(b->nent, a->nent); });
        d.hold(true, &a->flags, &b->flags, 2, [&] { return at + "flags" + not_but(b->flags, a->flags); });
        d.hold(false, a->pad, b->pad, sizeof a->pad, [&] { return at + "the head's unused words"; });
        for (int i = 0; i < L.max_ent; ++i) {
            const cpu::MbEnt &x = L.ent(a)[i], &y = L.ent(b)[i];
            const bool used = i < a->nent;
            const std::string e = at + (used ? "entry " : "behind the last entry, ") + std::to_string(i) + ": ";
            d.hold(used, &x.expert, &y.expert, 4, [&] { return e + "expert" + not_but(y.expert, x.expert); });
            d.hold(used, &x.n, &y.n, 4, [&] { return e + "its number of rows" + not_but(y.n, x.n); });
            for (int r = 0; r < cpu::MB_ENT_ROWS; ++r) {
                const bool in = used && r < x.n;
                const std::string row = e + (in ? "its row " : "behind its last row, ") + std::to_string(r);
                d.hold(in, &x.row[r], &y.row[r], 1, [&] { return row + " is the window's" + not_but(int(y.row[r]), int(x.row[r])); });
                d.hold(in, &x.w[r], &y.w[r], 4, [&] { return row + " has another weight"; });
            }
        }
        const char *p = reinterpret_cast<const char*>(a), *q = reinterpret_cast<const char*>(b);
        const size_t ents = L.ent_off() + size_t(L.max_ent) * sizeof(cpu::MbEnt);
        d.hold(false, p + ents, q + ents, L.q8_off() - ents, [&] { return at + "between entries and rows"; });
        for (int t = 0; t < cpu::MB_ROWS; ++t)
            d.hold(t < a->nrows, L.q8(a) + size_t(t) * L.q8_row(), L.q8(b) + size_t(t) * L.q8_row(), L.q8_row(), [&] { return at + (t < a->nrows ? "" : "behind the window's last row, ") + "row " + std::to_string(t) + " of the input"; });
        const size_t rows = L.q8_off() + size_t(cpu::MB_ROWS) * L.q8_row();
        d.hold(false, p + rows, q + rows, L.req_bytes() - rows, [&] { return at + "behind the rows"; });
        d.hold(true, p + L.req_bytes(), q + L.req_bytes(), L.resp_bytes(), [&] { return at + "the CPU's answer"; });
    }
    return d;
}
// was, is: n jobs each (src/kernels.hpp)
template <class Job> Unlike jobs_unlike(const Job* was, const Job* is, size_t n) {
    Unlike d;
    for (size_t i = 0; i < n; ++i) {
        const Job &x = was[i], &y = is[i];
        const std::string j = "job " + std::to_string(i) + " of " + std::to_string(n) + ": ";
        d.hold(true, &x.w, &y.w, 4, [&] { return j + "expert" + not_but(y.w, x.w); });
        d.hold(true, &x.n, &y.n, 4, [&] { return j + "its number of rows" + not_but(y.n, x.n); });
        for (int r = 0; r < int(sizeof x.y / sizeof *x.y); ++r) {
            const bool in = r < x.n;
            const std::string row = j + (in ? "its row " : "behind its last row, ") + std::to_string(r);
            d.hold(in, &x.y[r], &y.y[r], 4, [&] { return row + " is the window's" + not_but(y.y[r], x.y[r]); });
            d.hold(in, &x.out[r], &y.out[r], 4, [&] { return row + " goes to" + not_but(y.out[r], x.out[r]); });
        }
    }
    return d;
}
}  // namespace fnx
