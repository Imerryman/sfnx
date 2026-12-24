// Pipeline stages (FNX_STAGES; ds41 WP5): one process runs its cards as stages of consecutive cards, each stage the
// consecutive layers [lo, hi) split over its own cards (a ring of peer sums inside the stage), and a window's rows cross
// from one stage to the next through page-locked host memory both stages' cards map (the box's two sockets share no
// peer access: node0's four V100s are one stage, node1's two the next). The first stage embeds the tokens; the last runs
// the head, and the draft layer beside it. Batched windows launch and finish apart (Engine::launch_rows, finish), so
// one lane group's window runs on a later stage while the next group's runs on the stage before.
//
//   FNX_STAGES=0-3:0-27,4-5:27-40   stage by stage, cards a-b (both included; or one card, a) : layers lo-hi (hi not
//                                   included). The stages take every card and every layer in order.
//
// Unset, or one stage of every card and layer, is the engine as it always was: every card one ring, every layer on every
// card, nothing below changes a window. Stages are an engine's to implement (Nano's; ds41's): the other models'
// engines run one stage and refuse the setting. The hand-off (pipe.cuh) carries a model-defined payload a row (Nano's:
// its three streams; ds41's: its four, the candidate and top-512 ids and the cross-stage K/V rows, WP8).
//
// Two processes (ds41 WP5b): Flash-Next's engine bakes its card count into its kernels (its K/V layout, rings, QSA
// exchange), so its 4+2 runs as two processes, each a build of its own card count running one stage of the table on all
// of its cards, the other stage remote:
//   FNX_LAYERS=lo,hi   this process's layers on every one of its cards; a remote stage runs [0, lo) before it (its rows
//                      come in through the link), or [hi, NL) after it (its rows go out, and that process runs the head
//                      and the draft layer)
//   FNX_PIPE_SHM=PATH  the file both processes map: the hand-off links and the command and result rings (pipe_chan.hpp)
// The first stage's process is the engine its caller drives (sfnx, fnx_run): every call that changes state is carried
// out on the last stage's process too (tools/sfnx_stage.cpp), and what only the last stage has (the head's tokens,
// logits and candidates, the draft layer's tokens) comes back. Each process's rings stay its own card count's, so
// nothing per card count changes: with FNX_LAYERS unset a build is the one it always was. The recorder (FNX_REC) stays:
// recordings made here still replay on branch nano-pipe's tools/fnx_pipe.cpp.
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "env.hpp"
#include "model.hpp"

namespace fnx {

// Prevent a wrapped row count from reaching row_segs or indexing a MAXT-sized input slot.
inline int checked_row_count(const std::vector<int>& counts, size_t tokens, const std::string& what) {
    int rows = 0;
    for (int k : counts) {
        if (k < 1) throw std::runtime_error(what + ": a lane with no rows");
        if (k > MAXT - rows) throw std::runtime_error(what + ": at most MAXT rows in all, a token each");
        rows += k;
    }
    if (!rows || tokens != size_t(rows)) throw std::runtime_error(what + ": at most MAXT rows in all, a token each");
    return rows;
}

// ---- the stage table
constexpr int PIPE_MAX_STAGES = 4;
// the engines that run stages; the others refuse FNX_STAGES (their layers and rings are one stage's)
#if FNX_NANO || FNX_DS41
constexpr bool STAGES_IMPLEMENTED = true;
#else
constexpr bool STAGES_IMPLEMENTED = false;
#endif
// ---- ds41 WP5b: the engines that run as one stage of two processes (FNX_LAYERS): Flash-Next's (fnx, 35b)
#if !FNX_NANO && !FNX_DS41 && !FNX_27B
constexpr bool PROCS_IMPLEMENTED = true;
#else
constexpr bool PROCS_IMPLEMENTED = false;
#endif
// ---- end ds41 WP5b

struct Stage {
    int c0 = 0, nc = 0;   // its cards [c0, c0 + nc)
    int lo = 0, hi = 0;   // its layers [lo, hi)
    bool remote = false;  // ds41 WP5b: another process's stage (no cards here; nc 0)
};

struct StageTable {
    int n = 1;                       // stages; 1: the engine as it always was
    Stage st[PIPE_MAX_STAGES];
    std::vector<int> of;             // card -> its stage
    int draft = 0;                   // the stage the draft layer runs on: the last (it reads the head's read)
    int local = 0;                   // ds41 WP5b: with a remote stage, the one stage this process's cards run
    bool on() const { return n > 1; }
    bool remote() const { return st[0].remote || st[n - 1].remote; }
    const Stage& of_card(int c) const { return st[of[(size_t) c]]; }
};

// one stage of every card and layer
inline StageTable one_stage(int ncard, int nl) {
    StageTable t;
    t.st[0] = {0, ncard, 0, nl};
    t.of.assign((size_t) ncard, 0);
    return t;
}

// FNX_STAGES's text for ncard cards and nl layers; throws one std::runtime_error naming what is wrong. Pure (the CPU
// test, tools/pipe_sched_test.cpp, holds it to the format)
inline StageTable parse_stages(const std::string& spec, int ncard, int nl) {
    const std::string at = "FNX_STAGES='" + spec + "': ";
    auto bad = [&](const std::string& m) {
        return std::runtime_error(at + m + " (cards a-b:layers lo-hi, stage by stage, e.g. 0-3:0-27,4-5:27-40)");
    };
    StageTable t;
    t.n = 0;
    size_t i = 0;
    auto num = [&](int& v) {
        if (i >= spec.size() || spec[i] < '0' || spec[i] > '9') return false;
        long x = 0;
        while (i < spec.size() && spec[i] >= '0' && spec[i] <= '9') {
            x = x * 10 + (spec[i++] - '0');
            if (x > 1000000) return false;
        }
        v = (int) x;
        return true;
    };
    for (;;) {
        const std::string sn = "stage " + std::to_string(t.n);
        if (t.n == PIPE_MAX_STAGES) throw bad("more than " + std::to_string(PIPE_MAX_STAGES) + " stages");
        int a = -1, b = -1, lo = -1, hi = -1;
        if (!num(a)) throw bad(sn + ": no first card");
        b = a;
        if (i < spec.size() && spec[i] == '-') {
            ++i;
            if (!num(b)) throw bad(sn + ": no last card after '-'");
        }
        if (i >= spec.size() || spec[i] != ':') throw bad(sn + ": no ':' after its cards");
        ++i;
        if (!num(lo) || i >= spec.size() || spec[i] != '-') throw bad(sn + ": its layers are not lo-hi");
        ++i;
        if (!num(hi)) throw bad(sn + ": its layers are not lo-hi");
        const int c0 = t.n ? t.st[t.n - 1].c0 + t.st[t.n - 1].nc : 0, l0 = t.n ? t.st[t.n - 1].hi : 0;
        if (a != c0) throw bad(sn + " starts at card " + std::to_string(a) + ", not " + std::to_string(c0));
        if (b < a) throw bad(sn + ": cards " + std::to_string(a) + "-" + std::to_string(b) + " run backwards");
        if (b >= ncard) throw bad(sn + ": card " + std::to_string(b) + " is past the build's " + std::to_string(ncard) + " cards");
        if (lo != l0) throw bad(sn + " starts at layer " + std::to_string(lo) + ", not " + std::to_string(l0));
        if (hi <= lo) throw bad(sn + ": no layers (" + std::to_string(lo) + "-" + std::to_string(hi) + ")");
        if (hi > nl) throw bad(sn + ": layer " + std::to_string(hi) + " is past the model's " + std::to_string(nl));
        t.st[t.n++] = {a, b - a + 1, lo, hi};
        if (i == spec.size()) break;
        if (spec[i] != ',') throw bad("'" + std::string(1, spec[i]) + "' where a ',' or the end belongs");
        ++i;
    }
    const Stage& e = t.st[t.n - 1];
    if (e.c0 + e.nc != ncard) throw bad("the stages take cards 0-" + std::to_string(e.c0 + e.nc - 1) + " of the build's " + std::to_string(ncard));
    if (e.hi != nl) throw bad("the stages run layers 0-" + std::to_string(e.hi) + " of the model's " + std::to_string(nl));
    t.of.assign((size_t) ncard, 0);
    for (int s = 0; s < t.n; ++s)
        for (int c = t.st[s].c0; c < t.st[s].c0 + t.st[s].nc; ++c) t.of[(size_t) c] = s;
    t.draft = t.n - 1;
    return t;
}

// ---- ds41 WP5b: FNX_LAYERS's table: this process's stage on every one of its cards, a remote stage before (lo > 0)
// and/or after (hi < nl). Two processes only: lo = 0 (the first, its rows go out) or hi = nl (the last, its rows come in)
inline StageTable parse_layers(const std::string& spec, int ncard, int nl) {
    const std::string at = "FNX_LAYERS='" + spec + "': ";
    int lo = -1, hi = -1;
    char tail = 0;
    if (std::sscanf(spec.c_str(), "%d,%d%c", &lo, &hi, &tail) != 2)
        throw std::runtime_error(at + "want lo,hi (this process's layers, e.g. 0,34 on the first stage's, 34,48 on the last's)");
    if (lo < 0 || hi > nl || hi <= lo) throw std::runtime_error(at + "the layers are 0.." + std::to_string(nl) + " and hi > lo");
    if (lo > 0 && hi < nl)
        throw std::runtime_error(at + "two processes: one runs layers from 0, the other to " + std::to_string(nl) + " (and the head)");
    StageTable t;
    t.n = 0;
    if (lo > 0) t.st[t.n++] = {0, 0, 0, lo, true};
    t.local = t.n;
    t.st[t.n++] = {0, ncard, lo, hi, false};
    if (hi < nl) t.st[t.n++] = {ncard, 0, hi, nl, true};
    t.of.assign((size_t) ncard, t.local);
    t.draft = t.n - 1;
    return t;
}
// ---- end ds41 WP5b

// a model's table when FNX_STAGES is unset (ds41 at six cards: its two sockets, ds41::stages_for); empty: one stage.
// Set it before stages() is first read (the model's loader, before the Engine)
inline std::string& stages_default() {
    static std::string spec;
    return spec;
}

// the build's table: FNX_STAGES read once (else stages_default(), else one stage); an engine that runs no stages refuses it
inline const StageTable& stages() {
    static const StageTable t = [] {
        // ---- ds41 WP5b: two processes (FNX_LAYERS, FNX_PIPE_SHM), Flash-Next's engine
        const char* layers = std::getenv("FNX_LAYERS");
        const char* shm = std::getenv("FNX_PIPE_SHM");
        if (layers || shm) {
            if (!PROCS_IMPLEMENTED)
                throw std::runtime_error("FNX_LAYERS / FNX_PIPE_SHM: this model's stages run in one process (FNX_STAGES, src/pipe.hpp)");
            if (std::getenv("FNX_STAGES")) throw std::runtime_error("FNX_LAYERS and FNX_STAGES: one or the other");
            if (!layers || !shm || !*shm) throw std::runtime_error("FNX_LAYERS and FNX_PIPE_SHM go together (src/pipe.hpp)");
            StageTable p = parse_layers(layers, NCARD, NL);
            if (!p.on()) throw std::runtime_error(std::string("FNX_LAYERS=") + layers + ": every layer, so no second process (unset it)");
            return p;
        }
        // ---- end ds41 WP5b
        const char* e = std::getenv("FNX_STAGES");
        const std::string s = e ? std::string(e) : stages_default();
        if (s.empty()) return one_stage(NCARD, NL);
        StageTable p = parse_stages(s, NCARD, NL);
        if (p.on() && !STAGES_IMPLEMENTED)
            throw std::runtime_error("FNX_STAGES: this model's engine runs one stage (pipeline stages are Nano's and ds41's)");
        return p;
    }();
    return t;
}

// card roles (one stage: every card holds every layer, embeds, and runs the head and the draft layer)
inline bool staged() { return stages().on(); }
inline int nstages() { return stages().n; }
inline const Stage& stage(int s) { return stages().st[s]; }
inline int stage_of(int c) { return stages().of[(size_t) c]; }
inline int stage_cards(int c) { return stages().of_card(c).nc; }      // the cards of its stage's ring
inline int stage_pos(int c) { return c - stages().of_card(c).c0; }    // its place in that ring
inline int stage_next(int c) {                                         // the card after it in that ring
    const Stage& s = stages().of_card(c);
    return s.c0 + (c - s.c0 + 1) % s.nc;
}
inline bool card_has(int c, int l) {                                   // layer l runs on card c
    const Stage& s = stages().of_card(c);
    return l >= s.lo && l < s.hi;
}
inline bool card_embeds(int c) { return stage_of(c) == 0; }
inline bool card_head(int c) { return stage_of(c) == stages().n - 1; }
inline bool card_drafts(int c) { return stage_of(c) == stages().draft; }
inline int layer_stage(int l) {
    for (int s = 0; s < stages().n; ++s)
        if (l < stages().st[s].hi) return s;
    return stages().n - 1;
}
// ---- ds41 WP5b: two processes. procs(): FNX_LAYERS's table; remote_next(): this process's rows go on to the next
// process's stage (the first stage's: it sends, and the head's tokens come back); remote_prev(): they come in from the
// process before (the last stage's)
inline bool procs() { return stages().remote(); }
inline bool remote_next() { return procs() && stages().local < stages().n - 1; }
inline bool remote_prev() { return procs() && stages().local > 0; }
inline const Stage& local_stage() { return stages().st[stages().local]; }
inline bool proc_has(int l) { return !procs() || (l >= local_stage().lo && l < local_stage().hi); }   // layer l is this process's
// ---- end ds41 WP5b

// ---- windows in flight
constexpr int PIPE_SLOTS = 4;          // batched windows launched and not yet committed, at most (lane groups)
constexpr unsigned PIPE_ERR = 128u;    // a window's error bit: the rows from the stage before did not come
constexpr int PIPE_WAIT_S = 20;        // how long a stage's cards wait for them

// FNX_STAGE_SLOTS: windows in flight at once, 1..PIPE_SLOTS; by default two with stages (two lane groups: one on each
// stage), one without. Each slot holds a window's outputs on the cards (its rows' snapshots for the commit, the head's
// logits and read for the sampler and the draft layer) until its commit, so a slot costs memory on every card
inline int stage_slots() {
    static const int n = [] {
        const char* s = std::getenv("FNX_STAGE_SLOTS");
        const int def = staged() && !remote_prev() ? 2 : 1;   // the last of two processes runs a window at a time
        if (!s) return def;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s || *end || v < 1 || v > PIPE_SLOTS)
            throw std::runtime_error(std::string("FNX_STAGE_SLOTS: 1..") + std::to_string(PIPE_SLOTS) + ", not '" + s + "'");
        if (v > 1 && !staged()) throw std::runtime_error("FNX_STAGE_SLOTS: windows in flight need pipeline stages (FNX_STAGES)");
        if (v > 1 && remote_prev()) throw std::runtime_error("FNX_STAGE_SLOTS: the last of two processes runs one window at a time");
        return (int) v;
    }();
    return n;
}

// FNX_AHEAD=1 (0, the default): the first of two processes runs guesses behind a lone lane's windows, a window slot each
// (Engine::ahead)
inline bool ahead_on() {
    const char* s = std::getenv("FNX_AHEAD");
    const std::string v = s ? s : "0";
    if (v != "0" && v != "1") throw std::runtime_error("FNX_AHEAD: 0 or 1, not '" + v + "'");
    return v == "1" && remote_next() && stage_slots() >= 2;
}
// FNX_ARENA_RESERVE_MIB's default: the VRAM held back for what comes after the arena, the window graphs above all. With
// windows ahead a lane's own are captured twice, once a slot: with 512, 4 + 2 V100s ended a load with 218 MiB left on the
// first stage's 16 GB cards, and four minutes of mixed traffic then took 170
inline int arena_reserve_mib() { return ahead_on() ? 768 : 512; }

// The windows that can be in flight at once in this process. Without stages nobody asks for FNX_STAGE_SLOTS: stage_slots() refuses more than one there, and a
// service that has stages may have left it in the environment of one that has none.
inline int windows_at_once() { return staged() ? stage_slots() : 1; }

// The window graphs kept for each size: FNX_GRAPH_SLOTS, or else one, and with stages one more than the windows in flight. The cache (graph_pick) and
// whoever counts what graphs take of a card ask here.
constexpr int GRAPH_PLACES = 4;        // of a size, at most (CardBuf::GSLOTS)
inline int graph_slots(bool staged, int windows) {
    const long long k = env_int("FNX_GRAPH_SLOTS", staged ? std::min(GRAPH_PLACES, windows + 1) : 1);
    if (k < 1 || k > GRAPH_PLACES) throw std::runtime_error("FNX_GRAPH_SLOTS: 1.." + std::to_string(GRAPH_PLACES) + ", got " + std::to_string(k));
    if (!STAGES_IMPLEMENTED && !PROCS_IMPLEMENTED && k != 1)
        throw std::runtime_error("FNX_GRAPH_SLOTS: more than one slot a size needs layers that read a slot's lane tables (Flash-Next's, Nano's, ds41's)");
    return (int) k;
}
inline int graph_slots() { return graph_slots(staged(), windows_at_once()); }   // this process's

// a link from a stage to the next, in page-locked host memory every card maps: `slots` slots of rows_max rows of
// row_bytes each, and per slot a flag word for each card of the sending stage (128 bytes apart). A window's rows go in
// its slot; each sending card stores its share of the rows and then its flag (the window's hand-off number), a release
// at system scope; the receiving cards wait for every flag (acquire) before reading. pipe.cuh holds the kernels
constexpr int PIPE_FLAG_WORDS = 32;
struct PipeLink {
    char* rows = nullptr;          // [slots][rows_max][row_bytes]
    unsigned* flags = nullptr;     // [slots][senders][PIPE_FLAG_WORDS]
    int slots = 0, rows_max = 0, row_bytes = 0, senders = 0;
    size_t slot_bytes() const { return (size_t) rows_max * (size_t) row_bytes; }
    char* slot_rows(int s) const { return rows + (size_t) s * slot_bytes(); }
    unsigned* slot_flags(int s) const { return flags + (size_t) s * (size_t) senders * PIPE_FLAG_WORDS; }
};

// FNX_REC=FILE: every engine call that changes its state, one a line with its arguments (and a window's greedy tokens),
// appended (engine_common.cu). rec_ints: a list as "n v1 .. vn"
bool rec_on();
std::string rec_ints(const std::vector<int>& v);
void rec_line(const std::string& s);

}  // namespace fnx
