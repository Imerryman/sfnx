// FNX_DS41_BULK_ROWS=N: a long prompt goes through the model up to N rows at a time and a layer at a time, every kernel over all of a
// chunk's rows (src/ds41_bulk.cu). This file is what the host decides for it: the chunks, who keeps which rows, and who computes a
// layer's experts.
//
// A cold expert costs the CPU pool its read from RAM, 0.14 ms, with up to three or four rows, and about 65 us and 22 us a row from there (0.18 ms
// with five, 0.27 with nine); copied to the cards it costs 18.8 MB of their links, 0.8 ms on the two that four of them share, whatever its rows. A
// chunk of 3,400 rows asks a layer for some 150 cold experts, a few with hundreds of rows and most with a handful: the busiest are copied, 50
// or so, while the CPU computes the rest.
//
// Most rows of a long prompt need only half of the layers. After layer 20 no layer makes compressed rows: rows meet only in the windows of
// 128 (blocks_of), so what comes after a read's end sees 127 rows of layer 39, those 127 more of layer 38, and so on. A row further back
// leaves its compressed row and index key at layer 20 and is done: a chunk sheds rows as it goes deeper.
#pragma once

#include "big_job.hpp"
#include "cpu_mailbox.hpp"
#include "env.hpp"
#include "model.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx::ds41 {

constexpr int BULK_WATCHED = 2048;    // rows of a chunk: FNX_DS41_BULK_QUICK's second bit
constexpr int BULK_PRICED = 512;      // and FNX_DS41_BULK_CPU_US, unless it says otherwise
struct BulkOption {
    int rows = 0;     // a chunk's, at most; 0: off
    int least = 0;    // FNX_DS41_BULK_LEAST: shorter reads go in windows
    int copy = 1;     // FNX_DS41_BULK_COPY: cold experts to the cards: 0 none, 1 by cost, 2 all
    int skip = 1;     // FNX_DS41_BULK_SKIP=0: every row through every layer; 2: so too, in the chunks of 1, to hold one to the other
    int at_once = 1;  // FNX_DS41_BULK_AT_ONCE: chunks on their way through the first stage at once, 1 or 2 (each has its own room on the cards)
    // FNX_DS41_BULK_BESIDE=N: other streams' windows run on the cards between a read's layers, and the CPU pool takes a read's experts in pieces of N, so that a
    // window waits for a piece and not for the layer. Only as many pieces as there is room for their rows (bulk_pieces): a chunk half as long as `rows` has two a
    // layer, one as long a single one. The same pieces whether anybody else is there or not: the same bits.
    int beside = 0;
    // FNX_DS41_BULK_BESIDE_FROM=N: only beside a read with N rows to go or more. A shorter one has the cards to itself, and the streams wait: 191 rows took 2.1 s
    // beside two that wrote and 0.9 alone, and gave the two 0.1 s of writing for that.
    int beside_from = 0;
    // FNX_DS41_BULK_TRACK, bits, which leave the same bits: a read on a track of its own beside those windows. 1: its kernels have streams of their own, where they stood in line
    // behind each whole pass of a window: while a window waits for the CPU the read computes, and the other way round. 2: the windows' boundaries are cut where their barrier is
    // (HC_APART), as the read's are: a whole one holds what it has of a card until the last of its blocks has a place. 4: the windows' streams go first wherever a place on a card
    // comes free. What keeps two tracks from standing still for ever, or from computing with another expert's weights:
    //   - none of the read's kernels waits: not for others of its own blocks, not for another card, not for the CPU. Many of a window's do. One waiting kind on a card at a time cannot
    //     be waited for by the other; two could each hold a part of a card, or of two cards.
    //   - every stream has a hardware queue of its own (track_queues): streams that share one wait for each other, and that is a wait nobody sees.
    //   - no expert changes its place in the cards' tables while a read looks at them (Residency::hold_flips).
    int track = 0;
    int track_nap = 0;      // the lab's: up to so many us, by chance, between a read's launches on one card and on the next, for the cards to come to them in every order
    bool ordered = false;   // FNX_DS41_BULK_AGAINST: a row's experts are added up in an order that other rows have no part in
    // FNX_DS41_BULK_QUICK, bits, which leave the same bits. 1: the cards start before a chunk's Engram rows are there and wait for each
    // table where it is read. 2: a chunk of up to BULK_WATCHED rows is watched, not slept on: a thread takes 50 us to wake, five times a layer. 4:
    // the CPU's part has a thread that stays, not a new one a layer (ds41_crew.hpp).
    int quick = 0;
    // FNX_DS41_BULK_CPU_US=LEAST,EACH,ROW[,ROWS]: what an expert costs the CPU pool, us, in a chunk of up to ROWS rows (512; bulk_prices): LEAST, its
    // read from RAM, or EACH and ROW a row where that is more. cpu_pool_bench on a chunk's calls says 141,65,22.5
    double cpu_least = 0, cpu_each = 145, cpu_row = 10;
    int cpu_rows = BULK_PRICED;
};
constexpr int BULK_RAW_EXPERTS = 4;   // experts a buffer for copies from RAM holds, and a launch of them takes
constexpr int BULK_TAPS = 128;        // the last rows of a prompt, as far back as a window, or the draft, looks
constexpr int BULK_LEAST = 64;        // rows: two windows'
// FNX_DS41_BULK_TRACK's hardware queues. The driver gives a program 8, or as many as CUDA_DEVICE_MAX_CONNECTIONS says at its first call, 32 at most; a card has 12 to 14 streams. With
// two in one queue a window's sum that waits for another card can stand before the read's work here, and the read's before that window's sum there: neither would end.
constexpr int TRACK_QUEUES = 32;
inline void track_queues() {   // at a program's start: a later change means nothing to the driver
    if (env_int("FNX_DS41_BULK_TRACK", 0)) ::setenv("CUDA_DEVICE_MAX_CONNECTIONS", std::to_string(TRACK_QUEUES).c_str(), 0);
}
inline int hardware_queues() { return int(env_int("CUDA_DEVICE_MAX_CONNECTIONS", 8)); }
// The priority of the windows' streams, 0 as any stream's and any read's: what lies past a card's range is taken as its end.
constexpr int window_turn(const BulkOption& o) { return o.track & 4 ? -1 : 0; }
inline BulkOption bulk_option(bool staged_pool, bool compact) {
    BulkOption o;
    const auto rows = env_int("FNX_DS41_BULK_ROWS", 0), least = env_int("FNX_DS41_BULK_LEAST", BULK_LEAST), copy = env_int("FNX_DS41_BULK_COPY", o.copy);
    const auto skip = env_int("FNX_DS41_BULK_SKIP", 1), at_once = env_int("FNX_DS41_BULK_AT_ONCE", o.at_once);
    if (rows && (rows < 512 || rows > 8192 || rows % 256)) throw std::runtime_error("FNX_DS41_BULK_ROWS: 0 or 512 to 8192 by 256");
    if (least < 2 * MAXT || least > 1 << 20) throw std::runtime_error("FNX_DS41_BULK_LEAST: " + std::to_string(2 * MAXT) + " rows or more");
    if (copy < 0 || copy > 2) throw std::runtime_error("FNX_DS41_BULK_COPY: 0, 1 or 2");
    o.ordered = env_int("FNX_DS41_BULK_AGAINST", 0) != 0;
    const auto beside = env_int("FNX_DS41_BULK_BESIDE", o.beside);
    if (beside < 0 || beside > NEXP) throw std::runtime_error("FNX_DS41_BULK_BESIDE: 0 to " + std::to_string(NEXP) + " experts");
    const auto from = env_int("FNX_DS41_BULK_BESIDE_FROM", 0);
    if (from < 0 || from > 1 << 20 || (from && !beside)) throw std::runtime_error("FNX_DS41_BULK_BESIDE_FROM: 0 to 1048576 rows, with FNX_DS41_BULK_BESIDE");
    o.beside_from = int(from);
    if (at_once < 1 || at_once > 2) throw std::runtime_error("FNX_DS41_BULK_AT_ONCE: 1 or 2");
    const auto track = env_int("FNX_DS41_BULK_TRACK", 0);
    if (track < 0 || track > 7 || (track && !(track & 1)) || (track && !beside)) throw std::runtime_error("FNX_DS41_BULK_TRACK: 0, 1, 3, 5 or 7, with FNX_DS41_BULK_BESIDE");
    if (track && at_once > 1) throw std::runtime_error("FNX_DS41_BULK_TRACK goes with FNX_DS41_BULK_AT_ONCE=1");
    if (track && hardware_queues() < TRACK_QUEUES)
        throw std::runtime_error("FNX_DS41_BULK_TRACK needs CUDA_DEVICE_MAX_CONNECTIONS=" + std::to_string(TRACK_QUEUES) + " from the program's start, not " + std::to_string(hardware_queues()));
    const auto nap = env_int("FNX_DS41_BULK_TRACK_NAP", 0);
    if (nap < 0 || nap > 100000 || (nap && !track)) throw std::runtime_error("FNX_DS41_BULK_TRACK_NAP: 0 to 100000 us, with FNX_DS41_BULK_TRACK");
    o.track = int(track), o.track_nap = int(nap);
    const auto quick = env_int("FNX_DS41_BULK_QUICK", o.quick);
    if (quick < 0 || quick > 7) throw std::runtime_error("FNX_DS41_BULK_QUICK: 0 to 7");
    if (skip < 0 || skip > 2) throw std::runtime_error("FNX_DS41_BULK_SKIP: 0, 1 or 2");
    if (const char* us = std::getenv("FNX_DS41_BULK_CPU_US"))
        if (char end; (std::sscanf(us, "%lf,%lf,%lf,%d%c", &o.cpu_least, &o.cpu_each, &o.cpu_row, &o.cpu_rows, &end) != 4 &&
                       std::sscanf(us, "%lf,%lf,%lf%c", &o.cpu_least, &o.cpu_each, &o.cpu_row, &end) != 3) ||
                      !(o.cpu_least >= 0 && o.cpu_least <= 1e6 && o.cpu_each >= 0 && o.cpu_each <= 1e6 && o.cpu_row > 0 && o.cpu_row <= 1e6) ||   // (nor inf, nor nan)
                      o.cpu_rows < 64 || o.cpu_rows > 8192)
            throw std::runtime_error("FNX_DS41_BULK_CPU_US: LEAST,EACH,ROW us, and up to how many rows a chunk (64 to 8192)");
    if (!rows) return {};   // (the others are in their ranges, too)
    if (!staged_pool || !compact) throw std::runtime_error("FNX_DS41_BULK_ROWS needs two stages, the full CPU pool and FNX_DS41_COMPACT=1 (the plan makes room for it)");
    o.rows = int(rows), o.least = int(least), o.copy = int(copy), o.skip = int(skip), o.at_once = int(at_once), o.beside = int(beside), o.quick = int(quick);
    return o;
}

// FNX_DS41_BULK_SHARED=N: the server reads a prompt in bulk beside streams that decode, too, at most N rows before they have their turn, which
// then lasts FNX_DS41_BULK_SHARED_PCT hundredths of the time the rows took. 0: it reads in windows then, one for each of theirs.
struct BulkShare {
    int rows = 0;
    double part = 1;
};
inline BulkShare bulk_share_option(bool bulk) {
    const auto rows = env_int("FNX_DS41_BULK_SHARED", 0), pct = env_int("FNX_DS41_BULK_SHARED_PCT", 100);
    if (rows && (rows < 4 * MAXT || rows > 8192)) throw std::runtime_error("FNX_DS41_BULK_SHARED: 0 or " + std::to_string(4 * MAXT) + " to 8192 rows");
    if (pct < 1 || pct > 1000) throw std::runtime_error("FNX_DS41_BULK_SHARED_PCT: 1 to 1000");
    if (!rows) return {};
    if (!bulk) throw std::runtime_error("FNX_DS41_BULK_SHARED needs FNX_DS41_BULK_ROWS");
    return {int(rows), double(pct) / 100};
}

// How many of a read's last rows layer l has to have for all that comes after to be what it would be: those of its own window (128 at the
// last layer, the draft's reach too), and what the layers above it read. All of them up to layer 20; nothing reads the last one's answers.
constexpr int SHARED_ROWS = 20;   // the last layer whose compressed rows later layers read
constexpr int rows_needed(int l) { return l <= SHARED_ROWS ? INT32_MAX : l >= NL ? 0 : BULK_TAPS + (BULK_TAPS - 1) * (NL - 1 - l); }

struct BulkChunk {
    int rows = 0;
    int behind = 0;       // the read's rows after its last one
    bool whole = false;   // all of them through every layer
    // Its last so many rows go into layer l and leave their K/V rows there. Those it computes answers and experts for are the ones that go
    // into the next.
    int kept(int l) const { return whole ? rows : int(std::clamp((long long) rows_needed(l) - behind, 0ll, (long long) rows)); }
    // Whether a stage that begins with layer `first` has any expert to compute for it. Cut at layer 20 the second one takes every row of a chunk far behind, but only to
    // keep them.
    bool experts_from(int first) const { return kept(first + 1) > 0; }
    // The draft begins from the last BULK_TAPS rows of a read, whichever chunks have them; with every row in every layer a read can also end here
    // (may_stop).
    bool seeds(bool may_stop) const { return behind < BULK_TAPS || (may_stop && whole); }
};
// A read of n rows in chunks of nearly one size, none over the option's: a short one would leave a stage waiting. Empty: too short.
inline std::vector<BulkChunk> bulk_chunks(size_t n, const BulkOption& o) {
    if (!o.rows || n < size_t(o.least)) return {};
    std::vector<BulkChunk> out;
    const size_t k = (n + size_t(o.rows) - 1) / size_t(o.rows);
    for (size_t i = 0; i < k; ++i) out.push_back({int(n * (i + 1) / k - n * i / k), int(n - n * (i + 1) / k), o.skip != 1});
    return out;
}

// Of the CPU pool's time what is a stage's while chunk c is in it. The stages work on neighbours: while the first has c the second has the one before it, and the
// other way round. Half, if the other one computes experts for its chunk; by the plan, not by the clock. second_from: the second stage's first layer.
inline double bulk_cpu_share(const std::vector<BulkChunk>& chunks, int c, bool second, int second_from) {
    const int other = second ? c + 1 : c - 1;
    return other >= 0 && other < int(chunks.size()) && chunks[size_t(other)].experts_from(second ? 0 : second_from) ? 0.5 : 1;
}

// Part p of C rows cut in G: rows [lo(p), lo(p + 1)).
inline int bulk_lo(int C, int G, int p) { return int((long long) C * p / G); }

// ---------------------------------------------------------------- who computes a layer's cold experts
struct BulkCost {
    double least_us = 0, each_us = 145, row_us = 10;   // BulkOption's cpu_*
    double copy_us = 780;                // an expert over the stage's links
    double cpu_share = 0.5;              // of the pool's time that is this stage's: the other one works on its own chunk meanwhile
    double cpu_us(int rows) const { return std::max(least_us, each_us + row_us * rows); }
};
// What a chunk of so many rows is dealt out by. FNX_DS41_BULK_CPU_US is for the short ones: an expert has two rows there and costs its read from RAM whoever
// computes it, so a copy only takes the cards' time (190 rows: 632 ms, 559 with 141,65,22.5). With thousands of rows it is the CPU's arithmetic and the
// links, and dealt out by those prices 64,000 rows took 8% longer, two chunks at once on the same links.
inline BulkCost bulk_prices(const BulkOption& o, int rows) {
    BulkCost c;
    if (rows <= o.cpu_rows) c.least_us = o.cpu_least, c.each_us = o.cpu_each, c.row_us = o.cpu_row;
    return c;
}
struct BulkSplit {
    std::vector<int> copied, cpu;        // copied: the most rows first; cpu: ascending
    double copy_us = 0, cpu_us = 0;
};
// count[NEXP]: the rows that picked each expert. The experts with the most rows are copied, as many as bring the later of the two sides'
// ends down, and none beyond the time RAM needs for all of them, whoever reads them. By counts and constants alone, never by how fast
// anything ran: the two sides round differently, and a prompt read twice must leave the same bits.
template <class InVram>
BulkSplit bulk_split(const std::vector<int>& count, InVram in_vram, const BulkCost& c, int copy) {
    std::vector<int> cold;
    for (int e = 0; e < int(count.size()); ++e)
        if (count[size_t(e)] && !in_vram(e)) cold.push_back(e);
    std::stable_sort(cold.begin(), cold.end(), [&](int a, int b) { return count[size_t(a)] > count[size_t(b)]; });
    const auto cpu_of = [&](int e) { return c.cpu_us(count[size_t(e)]) / c.cpu_share; };
    double left = 0;
    for (int e : cold) left += cpu_of(e);
    size_t best = 0;
    const double least = double(cold.size()) * c.least_us / c.cpu_share;
    double end = std::max(left, least), rest = left;
    if (copy == 1)
        for (size_t k = 1; k <= cold.size() && end > least; ++k) {
            rest -= cpu_of(cold[k - 1]);
            const double t = std::max({double(k) * c.copy_us, rest, least});
            if (t < end) end = t, best = k;
        }
    if (copy == 2) best = cold.size();
    BulkSplit s;
    s.copied.assign(cold.begin(), cold.begin() + long(best));
    s.cpu.assign(cold.begin() + long(best), cold.end());
    for (int e : s.cpu) s.cpu_us += cpu_of(e) * c.cpu_share;
    s.copy_us = double(best) * c.copy_us;
    std::sort(s.cpu.begin(), s.cpu.end());
    return s;
}

// ---------------------------------------------------------------- the picks, by expert
// A chunk's picks [rows][TOPK] turned round: expert e's are pick[at[e] .. at[e + 1]), in row order.
struct BulkPicks {
    std::vector<int> count, at, pick;
    int rows = 0;
    void set(const int* ex, int n) {
        rows = n;
        count.assign(NEXP, 0);
        for (int p = 0; p < n * TOPK; ++p) {
            if (ex[p] < 0 || ex[p] >= NEXP) throw std::runtime_error("ds41 bulk: the router returned expert " + std::to_string(ex[p]));
            ++count[size_t(ex[p])];
        }
        at.assign(NEXP + 1, 0);
        for (int e = 0; e < NEXP; ++e) at[size_t(e) + 1] = at[size_t(e)] + count[size_t(e)];
        pick.resize(size_t(n) * TOPK);
        std::vector<int> next(at.begin(), at.end() - 1);
        for (int p = 0; p < n * TOPK; ++p) pick[size_t(next[size_t(ex[p])]++)] = p;
    }
};

// One launch's picks: jobs of one expert and up to PF_JOB rows for the tensor cores, then for each row that has picks among them which
// they are. A pick's gate and up, activation and output lie at its place in the launch.
struct BulkLaunch {
    std::vector<BigJob> gu, dn;      // gu: y the chunk's rows; dn: y the picks' places. out: the picks' places
    std::vector<float> w;            // [picks]
    std::vector<int> row, at, item;  // row[i] takes places item[at[i] .. at[i + 1]), in the order of the experts
    int picks() const { return int(w.size()); }
};
// `experts` in launches of at most `most` picks (a multiple of PF_JOB). name(i): what a job calls experts[i].
template <class Name>
std::vector<BulkLaunch> bulk_launches(const BulkPicks& p, const float* weight, const std::vector<int>& experts, int most, Name name) {
    if (most < PF_JOB || most % PF_JOB) throw std::logic_error("ds41 bulk: launches of whole jobs");
    std::vector<BulkLaunch> out;
    std::vector<int> of;                     // [place of the open launch]: its chunk row
    std::vector<int> next(size_t(p.rows) + 1);
    const auto close = [&] {                 // the places by row, those of a row in the order they were given out
        if (out.empty()) return;
        auto& l = out.back();
        std::fill(next.begin(), next.end(), 0);
        for (int r : of) ++next[size_t(r)];
        l.at.assign(1, 0);
        int before = 0;
        for (int r = 0; r < p.rows; ++r) {
            const int n = next[size_t(r)];
            next[size_t(r)] = before;
            if (!n) continue;
            before += n;
            l.row.push_back(r);
            l.at.push_back(before);
        }
        l.item.resize(of.size());
        for (size_t i = 0; i < of.size(); ++i) l.item[size_t(next[size_t(of[i])]++)] = int(i);
    };
    for (size_t i = 0; i < experts.size(); ++i) {
        const int e = experts[i], n = p.count[size_t(e)];
        for (int from = 0; from < n; from += PF_JOB) {
            const int k = std::min(PF_JOB, n - from);
            if (out.empty() || out.back().picks() + k > most) {
                close();
                out.emplace_back();
                out.back().w.reserve(size_t(most));
                of.clear();
            }
            auto& l = out.back();
            BigJob g{}, d{};
            g.w = d.w = name(int(i));
            g.n = d.n = k;
            for (int j = 0; j < k; ++j) {
                const int q = p.pick[size_t(p.at[size_t(e)] + from + j)], place = l.picks();
                g.y[j] = q / TOPK;
                g.out[j] = d.y[j] = d.out[j] = place;
                l.w.push_back(weight[q]);
                of.push_back(q / TOPK);
            }
            l.gu.push_back(g);
            l.dn.push_back(d);
        }
    }
    close();
    return out;
}

// The CPU's experts as the pool takes them: a batch of up to MB_ROWS rows, each expert's rows in it one entry.
struct BulkCpu {
    std::vector<cpu::MbEnt> ent;
    std::vector<int> slot, first;    // slot: each entry's place in RAM; first: [batches + 1] into both
    std::vector<unsigned char> on;   // [row]: it has a part of the CPU's
    int entry_rows = 0;
};
template <class Slot>
BulkCpu bulk_cpu(const BulkPicks& p, const float* weight, const std::vector<int>& experts, Slot slot_of) {
    BulkCpu c;
    const int batches = (p.rows + cpu::MB_ROWS - 1) / cpu::MB_ROWS;
    c.on.assign(size_t(p.rows), 0);
    std::vector<size_t> next;
    for (int e : experts) next.push_back(size_t(p.at[size_t(e)]));
    c.first.push_back(0);
    for (int b = 0; b < batches; ++b) {
        const int end = (b + 1) * cpu::MB_ROWS;
        for (size_t i = 0; i < experts.size(); ++i) {
            const size_t stop = size_t(p.at[size_t(experts[i]) + 1]);
            if (next[i] == stop || p.pick[next[i]] / TOPK >= end) continue;
            cpu::MbEnt m{};
            m.expert = experts[i];
            for (; next[i] < stop && p.pick[next[i]] / TOPK < end; ++next[i]) {
                const int q = p.pick[next[i]], r = q / TOPK;
                m.row[m.n] = uint8_t(r - b * cpu::MB_ROWS);
                m.w[m.n++] = weight[q];
                c.on[size_t(r)] = 1;
            }
            c.entry_rows += m.n;
            c.ent.push_back(m);
            c.slot.push_back(slot_of(experts[i]));
        }
        c.first.push_back(int(c.ent.size()));
    }
    return c;
}

// The CPU's experts in pieces of about `piece` (0: all in one), each a run of the pool with output rows of its own: at most `most` of them.
inline std::vector<std::vector<int>> bulk_pieces(const std::vector<int>& experts, int piece, int most) {
    const size_t n = experts.size(), k = piece ? std::clamp<size_t>((n + size_t(piece) - 1) / size_t(piece), 1, size_t(std::max(1, most))) : 1;
    std::vector<std::vector<int>> out;
    for (size_t i = 0; i < k; ++i) out.emplace_back(experts.begin() + long(n * i / k), experts.begin() + long(n * (i + 1) / k));
    return out;
}

// ---------------------------------------------------------------- a card's buffers
// Pieces of a block, 256 bytes apart; without a block, how much they take.
struct Carve {
    char* base = nullptr;
    size_t at = 0;
    template <class T> T* take(size_t n) {
        at = (at + 255) / 256 * 256;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

}  // namespace fnx::ds41
