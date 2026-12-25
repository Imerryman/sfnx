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
#include <array>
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
    bool ordered = false;   // FNX_DS41_BULK_AGAINST: a row's experts are added up in an order that other rows have no part in
    // FNX_DS41_BULK_QUICK, bits, which leave the same bits. 1: the cards start before a chunk's Engram rows are there and wait for each
    // table where it is read. 2: a chunk of up to BULK_WATCHED rows is watched, not slept on: a thread takes 50 us to wake, five times a layer. 4:
    // the CPU's part has a thread that stays, not a new one a layer (ds41_crew.hpp).
    int quick = 0;
    // FNX_DS41_BULK_CPU_US=LEAST,EACH,ROW[,ROWS]: what an expert costs the CPU pool, us, in a chunk of up to ROWS rows (512; bulk_prices): LEAST, its
    // read from RAM, or EACH and ROW a row where that is more. cpu_pool_bench on a chunk's calls says 141,65,22.5
    double cpu_least = 0, cpu_each = 145, cpu_row = 10;
    int cpu_rows = BULK_PRICED;
    // FNX_DS41_BULK_CPU_US_MID=LEAST,EACH,ROW,ROWS: the same for a read of more rows than that, up to ROWS, that is one chunk. (A longer one's chunks have the prices above, whatever their size: two at once
    // on the same links are another matter.) Not set: such a read has those too
    double mid_least = 0, mid_each = 0, mid_row = 0;
    int mid_rows = 0;
    bool split_loads = false;   // FNX_DS41_BULK_SPLIT_LOADS=1: bulk_copies_for_loads
};
constexpr int BULK_RAW_EXPERTS = 4;   // experts a buffer for copies from RAM holds, and a launch of them takes
// Such buffers a card, of `each` bytes: three at least, and up to six in the `room` that a layer's attention half has taken there anyway, behind the `taken` bytes of the
// experts' half, which lies in the same place. A buffer is free once its experts are computed, and the first are computed behind all those in VRAM: with three the
// fourth copy waited for them, and a layer of 4,000 rows copies seven buffers' worth on eight cards.
constexpr int BULK_RAWS_LEAST = 3, BULK_RAWS = 6;
constexpr int bulk_raws(size_t room, size_t taken, size_t each) {
    return int(std::clamp(room > taken ? (room - taken) / each : size_t(0), size_t(BULK_RAWS_LEAST), size_t(BULK_RAWS)));
}
constexpr int BULK_TAPS = 128;        // the last rows of a prompt, as far back as a window, or the draft, looks
constexpr int BULK_LEAST = 64;        // rows: two windows'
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
    const auto quick = env_int("FNX_DS41_BULK_QUICK", o.quick);
    if (quick < 0 || quick > 7) throw std::runtime_error("FNX_DS41_BULK_QUICK: 0 to 7");
    if (skip < 0 || skip > 2) throw std::runtime_error("FNX_DS41_BULK_SKIP: 0, 1 or 2");
    if (const char* us = std::getenv("FNX_DS41_BULK_CPU_US"))
        if (char end; (std::sscanf(us, "%lf,%lf,%lf,%d%c", &o.cpu_least, &o.cpu_each, &o.cpu_row, &o.cpu_rows, &end) != 4 &&
                       std::sscanf(us, "%lf,%lf,%lf%c", &o.cpu_least, &o.cpu_each, &o.cpu_row, &end) != 3) ||
                      !(o.cpu_least >= 0 && o.cpu_least <= 1e6 && o.cpu_each >= 0 && o.cpu_each <= 1e6 && o.cpu_row > 0 && o.cpu_row <= 1e6) ||   // (nor inf, nor nan)
                      o.cpu_rows < 64 || o.cpu_rows > 8192)
            throw std::runtime_error("FNX_DS41_BULK_CPU_US: LEAST,EACH,ROW us, and up to how many rows a chunk (64 to 8192)");
    if (const char* us = std::getenv("FNX_DS41_BULK_CPU_US_MID"))
        if (char end; std::sscanf(us, "%lf,%lf,%lf,%d%c", &o.mid_least, &o.mid_each, &o.mid_row, &o.mid_rows, &end) != 4 ||
                      !(o.mid_least >= 0 && o.mid_least <= 1e6 && o.mid_each >= 0 && o.mid_each <= 1e6 && o.mid_row > 0 && o.mid_row <= 1e6) || o.mid_rows <= o.cpu_rows || o.mid_rows > 8192)
            throw std::runtime_error("FNX_DS41_BULK_CPU_US_MID: LEAST,EACH,ROW us, and up to how many rows a read of one chunk (more than FNX_DS41_BULK_CPU_US's " + std::to_string(o.cpu_rows) + ", to 8192)");
    const auto loads = env_int("FNX_DS41_BULK_SPLIT_LOADS", 0);
    if (loads < 0 || loads > 1) throw std::runtime_error("FNX_DS41_BULK_SPLIT_LOADS: 0 or 1");
    o.split_loads = loads;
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
    bool alone = false;   // it is all of its read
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
    for (size_t i = 0; i < k; ++i) out.push_back({int(n * (i + 1) / k - n * i / k), int(n - n * (i + 1) / k), o.skip != 1, k == 1});
    return out;
}

// Of the CPU pool's time what is a stage's while chunk c is in it. The stages work on neighbours: while the first has c the second has the one before it, and the
// other way round. Half, if the other one computes experts for its chunk; by the plan, not by the clock. second_from: the second stage's first layer.
inline double bulk_cpu_share(const std::vector<BulkChunk>& chunks, int c, bool second, int second_from) {
    const int other = second ? c + 1 : c - 1;
    return other >= 0 && other < int(chunks.size()) && chunks[size_t(other)].experts_from(second ? 0 : second_from) ? 0.5 : 1;
}

// Why a read of n rows cannot be held, bit for bit, to the same one stopped behind its first chunk and read on (FNX_DS41_BULK_AGAINST=3); "": it can. What is left at the stop is planned by itself.
// Where that moves a border, experts have other numbers of rows, others of them go to the CPU, and the two sides round differently, whatever the stop did. second_from: the second stage's first layer.
inline std::string bulk_stop_refusal(size_t n, const BulkOption& o, int second_from) {
    bool ever = true;   // a shorter read may do; false where this one is too short already
    const auto why = [&](size_t rows) -> std::string {
        if (o.skip != 1) return ever = false, "with FNX_DS41_BULK_SKIP=" + std::to_string(o.skip) + " it leaves the lane whole, not half read";
        const auto whole = bulk_chunks(rows, o);
        if (whole.size() < 2) return ever = false, "they are one chunk";
        int at = whole[0].rows, there = at, moved = 0;
        const auto rest = bulk_chunks(rows - size_t(at), o);
        if (rest.empty()) return ever = false, "the " + std::to_string(rows - size_t(at)) + " left behind it are too few for a bulk read and go through windows";
        // (who computes an expert depends on the CPU's time only where that is weighed against a copy)
        const bool alone = o.copy == 1 && bulk_cpu_share(whole, 1, false, second_from) != bulk_cpu_share(rest, 0, false, second_from);
        ever = !alone;
        std::string first;
        for (size_t c = 0; c < rest.size(); ++c)   // (always one chunk fewer)
            if ((at += whole[c + 1].rows) != (there += rest[c].rows) && !moved++) first = "behind it the border at row " + std::to_string(at) + " moves to " + std::to_string(there);
        if (moved) return first + (moved > 1 ? " (the first of " + std::to_string(moved) + " that move)" : "");
        return alone ? "no border moves, but the chunk behind it is dealt out as if the CPU pool were its own" : "";
    };
    const std::string no = why(n);
    if (no.empty()) return "";
    size_t fits = n;
    while (ever && !why(--fits).empty()) {}
    return std::to_string(n) + " rows in chunks of up to " + std::to_string(o.rows) + " tell nothing about a stop: " + no + (ever ? ". The first " + std::to_string(fits) + " would" : "");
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
inline BulkCost bulk_prices(const BulkOption& o, int rows, bool alone = false) {   // alone: BulkChunk's
    BulkCost c;
    if (rows <= o.cpu_rows) c.least_us = o.cpu_least, c.each_us = o.cpu_each, c.row_us = o.cpu_row;
    else if (alone && rows <= o.mid_rows) c.least_us = o.mid_least, c.each_us = o.mid_each, c.row_us = o.mid_row;
    return c;
}
// FNX_DS41_BULK_UNPACK: matrices of so many fp16 values each into the free ends of two arrays, each into the first one that still has the room: {array, place in it},
// {-1, 0} for one that fits into neither. Places are whole pages of 128 values, as the engine's own arrays have them.
inline std::vector<std::pair<int, size_t>> bulk_places(std::array<size_t, 2> room, const std::vector<size_t>& values) {
    std::array<size_t, 2> used{};
    std::vector<std::pair<int, size_t>> at;
    for (const size_t n : values) {
        const size_t whole = (n + 127) / 128 * 128;
        int a = 0;
        while (a < 2 && (room[size_t(a)] < used[size_t(a)] || room[size_t(a)] - used[size_t(a)] < whole)) ++a;
        if (a == 2 || !n) {
            at.push_back({-1, 0});
            continue;
        }
        at.push_back({a, used[size_t(a)]});
        used[size_t(a)] += whole;
    }
    return at;
}
inline bool bulk_unpack_option() {
    const auto v = env_int("FNX_DS41_BULK_UNPACK", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_DS41_BULK_UNPACK: 0 or 1");
    return v == 1;
}
struct BulkSplit {
    std::vector<int> copied, cpu;        // copied: the most rows first; cpu: ascending
    double copy_us = 0, cpu_us = 0;
};
// FNX_DS41_BULK_SPLIT_LOADS=1: how many of a layer's cold experts are copied is weighed for a pool that has all of its time for the read, 77% of it and 60%, as others' windows leave it: for these three whatever
// goes on at the moment, so that a read has the same split, and the same bits, whoever else is there. rows: of each cold expert, the most first. at: as many as bulk_split copies for an idle pool. The answer lies
// within six of that, is at most 1% later for an idle pool, and is another one only where the weighed end comes 2% sooner. In whole us: an expert costs the CPU 63 and 28 a row, 141 at least, and RAM 141 whoever
// reads it; a copy takes 930, behind 2,200 for the first. For a layer of so many rows and more that has the pool to itself, on four cards
constexpr int BULK_LOADS_FROM = 384;
inline size_t bulk_copies_for_loads(const std::vector<int>& rows, size_t at) {
    const long n = long(rows.size()), was = long(at);
    std::vector<long> rest(rows.size() + 1, 0);   // [k]: the CPU's, with k copied
    for (size_t i = rows.size(); i-- > 0;) rest[i] = rest[i + 1] + std::max(141, 63 + 28 * rows[i]);
    const auto end = [&](long k, long share) {
        const auto takes = [&](long us) { return (100 * us + share - 1) / share; };
        return std::max({k ? 2200 + 930 * k : 0, takes(rest[size_t(k)]), takes(141 * n)});
    };
    const auto weighed = [&](long k) { return 30 * end(k, 100) + 45 * end(k, 77) + 25 * end(k, 60); };
    long best = was;
    for (long k = std::max(0l, was - 6); k <= std::min(n, was + 6); ++k) {
        if (100 * end(k, 100) > 101 * end(was, 100)) continue;
        const long a = weighed(k), b = weighed(best), far = std::labs(k - was), near = std::labs(best - was);
        if (a < b || (a == b && (far < near || (far == near && k < best)))) best = k;
    }
    return size_t(100 * weighed(best) <= 98 * weighed(was) ? best : was);
}
// count[NEXP]: the rows that picked each expert. The experts with the most rows are copied, as many as bring the later of the two sides'
// ends down, and none beyond the time RAM needs for all of them, whoever reads them. By counts and constants alone, never by how fast
// anything ran: the two sides round differently, and a prompt read twice must leave the same bits.
template <class InVram>
BulkSplit bulk_split(const std::vector<int>& count, InVram in_vram, const BulkCost& c, int copy, bool loads = false) {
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
    if (copy == 1 && loads) {
        std::vector<int> rows;
        for (int e : cold) rows.push_back(count[size_t(e)]);
        best = bulk_copies_for_loads(rows, best);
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

// A launch's jobs put in the order of their kernels: more than 16 rows, 9 to 16, up to 8, each as they came. A job names its rows' places, so nothing else of the launch changes.
// A kernel gets a launch of its own from so many jobs on; fewer go with the longer ones
struct BulkSizes {
    int longs = 0, middle = 0, shorts = 0;
};
constexpr int SHORT_JOBS_FROM = 4;
inline BulkSizes bulk_by_size(BulkLaunch& l) {
    int few = 0, some = 0;
    for (const auto& g : l.gu) few += g.n <= 8, some += g.n > 8 && g.n <= 16;
    if (few < SHORT_JOBS_FROM) some += few, few = 0;
    if (some < SHORT_JOBS_FROM) some = 0;
    const auto kind = [&](const BigJob& g) { return g.n <= 8 && few ? 2 : g.n <= 16 && some ? 1 : 0; };
    const auto before = [&](const BigJob& a, const BigJob& b) { return kind(a) < kind(b); };
    std::stable_sort(l.gu.begin(), l.gu.end(), before), std::stable_sort(l.dn.begin(), l.dn.end(), before);
    return {int(l.gu.size()) - few - some, some, few};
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

// FNX_DS41_BULK_ROW_LIST: what the CPU computed of a layer by the row that takes it: for each card the rows it keeps that have anything, and in which rows of the pool's output, piece after piece (piece i has the
// chunk's row r at i * C + r). Empty where it would not do: one piece, a chunk too long, more rows of output than 16 bits name.
constexpr int BULK_LISTED = 2048;   // rows of a chunk, at most
template <class Lo, class Own>
std::vector<std::vector<CpuRow>> bulk_cpu_rows(const std::vector<BulkCpu>& works, int C, int cards, Lo lo, Own own) {
    static_assert(TOPK <= int(std::size(CpuRow{}.at)));
    if (works.size() < 2 || C > BULK_LISTED || works.size() * size_t(C) > 65536) return {};
    std::vector<std::vector<CpuRow>> out(size_t(cards), std::vector<CpuRow>{});
    for (int c = 0; c < cards; ++c)
        for (int r = lo(c); r < lo(c) + own(c); ++r) {
            CpuRow x;
            x.row = uint16_t(r - lo(c));
            for (size_t i = 0; i < works.size(); ++i)
                if (works[i].on[size_t(r)]) {
                    if (x.count == TOPK) throw std::logic_error("ds41 bulk: a row with more pieces of the CPU's than it has picks");
                    x.at[x.count++] = uint16_t(i * size_t(C) + size_t(r));
                }
            if (x.count) out[size_t(c)].push_back(x);
        }
    return out;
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
