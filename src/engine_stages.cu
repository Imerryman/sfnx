// The pipeline stages' windows (pipe.hpp, FNX_STAGES; ds41 WP5), for every model's build.
//
// The public launch_rows / finish / commit_rows(ticket) (engine.hpp): without stages one window at a time, verify_rows
// run whole. With stages every window goes through here, the single-window calls (verify, step, verify_rows) as a
// window launched and finished at once:
//   - launch: the rows embedded into the window's slot's page-locked inputs (the first stage reads them), the lanes'
//     positions and tags as verify, step and verify_rows set them, the window's graph found or captured on every card
//     (each card's holds only its stage's layers; the slot is part of the key, as its outputs and its link slot are
//     baked in), then stage 0's part enqueued: uploads, the graph, the downloads, on its cards;
//   - the later stages' parts are enqueued in ticket order when a window's results are wanted (finish) or every card
//     must go idle (a drain, before a ring clear): so what the host puts on a later stage between two windows (the draft
//     layer's calls for the window just finished, its commit's copies) runs there before the next window, while the
//     stage before already works on that next window (PipeSched, src/pipe_sched.hpp, holds the rules; its CPU test the
//     schedule);
//   - finish: every card's part done (the slot's events), the error words, each row's best token over the head stage's
//     cards; the slot's logits and head read then stay for top_tokens and draft until the next finish;
//   - commit: as commit / commit_rows, from the slot's snapshots, on each card for its stage's layers; then the lanes
//     and the slot are free.
// A model that runs stages (its header defines FNX_MODEL_STAGES: card_slot, CardBuf's slots and hand-off members,
// PIPE_ROW_BYTES) gets the code; the others' builds compile stubs, never reached (pipe.hpp refuses FNX_STAGES for them).
#include "engine_parts.hpp"
#include "modules.hpp"
#include "env.hpp"
#include "pipe.hpp"
#include "pipe_sched.hpp"
#if FNX_MODEL_STAGES
#include "pipe.cuh"
#include "pipe_remote.hpp"   // ds41 WP5b
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace fnx {

bool par_launch();   // engine_common.cu: FNX_PAR_LAUNCH
// engine_common.cu: a window graph's slot for key; busy: slots held by windows in flight, never taken for another
size_t graph_pick(std::vector<CardBuf::GraphSlot>& v, int T, const std::vector<int>& key, bool& hit, const std::vector<size_t>* busy);

// ---- the public calls, every build
Engine::Ticket Engine::launch_rows(const std::vector<int>& lanes, const std::vector<int>& counts, const std::vector<int>& tokens) {
    if (staged()) return stage_launch(SW_ROWS, lanes, counts, tokens).id;
    if (solo_t_) throw std::runtime_error("launch_rows: without pipeline stages a window at a time (finish and commit the one in flight)");
    solo_out_ = verify_rows(lanes, counts, tokens);
    solo_done_ = false;
    return solo_t_ = ++solo_n_;
}

std::vector<int> Engine::finish(Ticket t) {
    if (staged()) {
        StageWin& w = stage_win(t);
        if (w.kind != SW_ROWS || t == sync_rows_) throw std::runtime_error("finish: ticket " + std::to_string(t) + " is not launch_rows'");
        return stage_finish(w);
    }
    if (!t || t != solo_t_) throw std::runtime_error("finish: no window in flight has ticket " + std::to_string(t));
    if (solo_done_) throw std::runtime_error("finish: ticket " + std::to_string(t) + " is finished already");
    solo_done_ = true;
    return solo_out_;
}

void Engine::commit_rows(Ticket t, const std::vector<int>& keep) {
    if (staged()) {
        StageWin& w = stage_win(t);
        if (w.kind != SW_ROWS || t == sync_rows_) throw std::runtime_error("commit_rows: ticket " + std::to_string(t) + " is not launch_rows'");
        stage_commit(w, keep);
        return;
    }
    if (!t || t != solo_t_ || !solo_done_) throw std::runtime_error("commit_rows: ticket " + std::to_string(t) + " is not a finished window");
    commit_rows(keep);
    solo_t_ = 0;
}

int Engine::in_flight() const { return staged() ? (sched_ ? sched_->in_flight() : 0) : (solo_t_ ? 1 : 0); }

bool Engine::can_ahead() const {
    static const bool on = ahead_on();
    return on;
}

void Engine::verify_launch(const std::vector<int>& tokens) {
    if (staged()) {
        sync_verify_ = stage_launch(SW_VERIFY, {}, {}, tokens).id;
        return;
    }
    if (!launched_.empty()) throw std::runtime_error("verify_launch: a window is launched already");
    launched_ = tokens;
}

std::vector<int> Engine::verify_finish() {
    if (staged()) {
        if (!sync_verify_) throw std::runtime_error("verify_finish: no window launched");
        return stage_finish(stage_win(sync_verify_));
    }
    std::vector<int> tokens;
    tokens.swap(launched_);
    return verify(tokens);
}

bool Engine::ahead_fits(int T) const {
    if (!can_ahead() || !sync_verify_ || T < 1 || T > MAXT) return false;
    for (const StageWin& w : wins_)
        if (w.id == sync_verify_) {
            const int to = pos_ + (int) w.tokens.size() + T;
            return !w.finished && !sched_->behind(w.id) && sched_->in_flight() < sched_->slots() && to <= max_ctx_ &&
                   to / KVP_POS + 1 - (int) lanes_[(size_t) cur_].pages.size() <= (int) free_pages_.size();
        }
    return false;
}

bool Engine::ahead(const std::vector<int>& tokens) {
    if (!ahead_fits((int) tokens.size())) return false;
    (void) stage_launch(SW_VERIFY, {}, {}, tokens, &stage_win(sync_verify_));
    return true;
}

#if FNX_MODEL_STAGES

void Engine::stages_init() {
    if (!staged()) return;
    const int ns = stage_slots();
    sched_ = std::make_unique<PipeSched>(nstages(), ns);
    wins_.assign((size_t) ns, StageWin{});
    slot_host_.assign((size_t) ns, SlotHost{});
    for (SlotHost& h : slot_host_) {
        h.R0 = halloc<float>((size_t) MAXT * ROW_W);
        h.ple = halloc<float>((size_t) MAXT * N);
        h.ctl = halloc<int>(2);
        h.seq = halloc<int>(1);
        h.bv = halloc<float>((size_t) NCARD * MAXT);
        h.bi = halloc<int>((size_t) NCARD * MAXT);
        h.err = halloc<unsigned>(NCARD);
    }
    links_.clear();
    if (procs()) {   // ds41 WP5b: two processes: the links are the shared file's
        remote_open();
        if (can_ahead()) {
            const long long v = env_int("FNX_AHEAD_CUT", 2);
            if (v < 0 || v > NL) throw std::runtime_error("FNX_AHEAD_CUT: 0 to " + std::to_string(NL) + " layers, got " + std::to_string(v));
            cut_every_ = (int) v;
            remote_->chan.idle = [this] { stage_idle(); };
        }
        links_.push_back(remote_->win);
        pf_links_.assign(1, remote_->pf);
        return;
    }
    for (int s = 0; s + 1 < nstages(); ++s)
        links_.push_back(pipe_link_alloc(ns, MAXT, PIPE_ROW_BYTES, stage(s).nc, [](void* p) { own_pinned(p); }));
}

// ---- ds41 WP5b: two processes (pipe.hpp FNX_LAYERS). The first stage's process lays out the shared file with its first
// engine and keeps it (pipe_first_remote) for every engine after; the last's took it over before making its first
// engine (tools/sfnx_stage.cpp). Each process registers the whole file with CUDA once (page-locked, mapped at the same
// address on every card); the links are in it. Each engine the first makes waits until the last is through with the
// engine before, starts the links' flags and counters again (a flag left from the engine before could hold a number a
// window of this one has), and sends its settings (PK_ENGINE): the last makes its engine with them (PK_READY, waited for
// by remote_ready at the end of this engine's constructor)
// the process's end (or a library's unload: a function's static, not atexit) stops the last stage's process too
struct PipeFirst {
    std::shared_ptr<PipeRemote> r;
    ~PipeFirst() {
        if (r) try {
                r->post(PK_STOP, PipeMsg{});
            } catch (...) {
            }
    }
};
static std::shared_ptr<PipeRemote>& pipe_first_remote() {
    static PipeFirst f;
    return f.r;
}
void Engine::remote_open() {
    const char* path = std::getenv("FNX_PIPE_SHM");
    const char* idv = std::getenv("FNX_PIPE_ID");
    const uint64_t id = idv ? std::strtoull(idv, nullptr, 10) : 0;
    if (remote_next()) {
        std::shared_ptr<PipeRemote>& fr = pipe_first_remote();
        if (!fr) {
            PipeLayout L;
            L.d = D, L.maxt = MAXT, L.nl = NL, L.row_bytes = PIPE_ROW_BYTES;
            L.win_slots = PIPE_SLOTS, L.win_senders = NCARD;
            L.pf_slots = std::max(4, 2 * pf_pass());   // up to a pass of chunks ahead of the last stage
            L.pf_rows = pf_c_;
            L.cmd_bytes = (int64_t) 8 << 20;
            // the biggest result: last_logits of a window (MAXT rows of the vocabulary), twice over for the ring
            L.res_bytes = std::max<int64_t>((int64_t) 16 << 20, ((int64_t) MAXT * m_.vocab * 4 + 4096) * 2 / 8 * 8 + 8);
            fr = std::make_shared<PipeRemote>();
            fr->chan.create(path, L, id);
        }
        remote_ = fr;
    } else {
        remote_ = pipe_remote_handoff();
        if (!remote_) throw std::runtime_error("FNX_LAYERS: the last stage's engine is made by tools/sfnx_stage.cpp (it takes the shared file over first)");
    }
    PipeChan& ch = remote_->chan;
    PipeHdr* h = ch.hdr();
    const PipeLayout& L = h->lay;
    if (L.d != D || L.maxt != MAXT || L.nl != NL || L.row_bytes != PIPE_ROW_BYTES || L.win_slots != PIPE_SLOTS)
        throw std::runtime_error("FNX_PIPE_SHM: the other stage's build is another model's or version's (row " + std::to_string(L.d) + ", window " +
                                 std::to_string(L.maxt) + ", layers " + std::to_string(L.nl) + ")");
    if (L.pf_rows < pf_c_ && remote_next())
        throw std::runtime_error("FNX_PF_ROWS: this engine's prompt chunks are " + std::to_string(pf_c_) + " rows, the link's " + std::to_string(L.pf_rows) +
                                 " (one setting for every engine of the process)");
    if (L.pf_rows > pf_c_ && remote_prev())
        throw std::runtime_error("FNX_PF_ROWS: the first stage's prompt chunks are " + std::to_string(L.pf_rows) + " rows, this engine's " +
                                 std::to_string(pf_c_) + " (give both the same)");
    if (!remote_->registered) {
        const cudaError_t e = cudaHostRegister(ch.base(), ch.bytes(), cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (e != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error(std::string("FNX_PIPE_SHM: registering the shared file with CUDA (") + std::to_string(ch.bytes() >> 20) + " MiB): " +
                                     cudaGetErrorString(e));
        }
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, ch.base(), 0) != cudaSuccess || dp != (void*) ch.base()) {
            cudaGetLastError();
            throw std::runtime_error("FNX_PIPE_SHM: the shared file has another address on the cards (no UVA)");
        }
        remote_->registered = true;
        PipeLink& w = remote_->win;
        w.rows = ch.base() + h->win_rows_off, w.flags = (unsigned*) (ch.base() + h->win_flags_off);
        w.slots = L.win_slots, w.rows_max = L.maxt, w.row_bytes = L.row_bytes, w.senders = L.win_senders;
        PipeLink& f = remote_->pf;
        f.rows = ch.base() + h->pf_rows_off, f.flags = (unsigned*) (ch.base() + h->pf_flags_off);
        f.slots = L.pf_slots, f.rows_max = L.pf_rows, f.row_bytes = L.row_bytes, f.senders = L.win_senders;
    }
    remote_->pf_seq = 0;   // the last's worker does the same at PK_ENGINE
    if (remote_next()) {
        ch.wait([&] { return pipe_ld(&h->done) >= ch.posted(); }, "the last stage's process to finish the engine before", (double) env_int("FNX_PIPE_WAIT_S", 1800));
        std::memset((void*) remote_->win.flags, 0, (size_t) L.win_slots * L.win_senders * PIPE_FLAG_WORDS * sizeof(unsigned));
        std::memset((void*) remote_->pf.flags, 0, (size_t) L.pf_slots * L.win_senders * PIPE_FLAG_WORDS * sizeof(unsigned));
        pipe_st(&h->win_read, 0);
        pipe_st(&h->pf_read, 0);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        PipeMsg m;
        m.put(max_ctx_), m.put(lanes_param_), m.put(local_stage().hi), m.put(pf_c_);
        remote_->ready_cmd = remote_->post(PK_ENGINE, m);
    }
    std::fprintf(stderr, "fnx: pipeline stage %d of two processes: layers %d..%d%s%s, through %s (%.0f MiB)\n", stages().local, local_stage().lo,
                 local_stage().hi - 1, remote_next() ? ", embeds the tokens" : "", remote_prev() ? ", runs the head and the draft layer" : "", path,
                 ch.bytes() / 1048576.0);
}

// the first of two processes: the last's engine made (FNX_PIPE_WAIT_S, default 1800: at the first engine it loads its
// model meanwhile), and room in its pool for the lanes' pages at least this one's (cap: what they can take here, lent
// ones included; else this pool gives up the difference: both take a lane's pages alike, in the same order, so the last
// never runs short first). own: the pages before a lend. The last's engine: its numbers for the worker's PK_READY
void Engine::remote_ready(int cap, int own) {
    if (!procs()) return;
    if (remote_prev()) {
        ready_pages_ = cap;
        ready_own_ = own;
        return;
    }
    const long long wait_s = env_int("FNX_PIPE_WAIT_S", 1800);
    std::fprintf(stderr, "fnx: pipeline: waiting for the last stage's engine (FNX_PIPE_WAIT_S %lld)\n", wait_s);
    PipeMsg r = remote_->wait(remote_->ready_cmd, PK_READY, (double) wait_s);
    const int last_pages = r.get(), last_block = r.get(), last_pf = r.get();
    last_own_ = r.get();
    r.done();
    if (last_pf < pf_c_) throw std::runtime_error("FNX_PF_ROWS: the last stage's prompt chunks are " + std::to_string(last_pf) + " rows, this engine's " + std::to_string(pf_c_));
    if (last_pages < cap) {
        const int cut = cap - last_pages, lend = std::min(cut, arena_cap_ - arena_w_);
        arena_cap_ -= lend;   // the pages it would lend last, then its own
        const int kept = std::min((int) free_pages_.size(), cut - lend);
        free_pages_.erase(free_pages_.begin(), free_pages_.begin() + kept);   // the highest: low pages go first
        std::fprintf(stderr, "fnx: pipeline: the last stage's pool has room for %d context pages, this one %d: %d given up here\n", last_pages, cap,
                     lend + kept);
    }
    std::fprintf(stderr, "fnx: pipeline: the last stage's engine is ready (process %d; a lane's block %d pages there, %d here; %d context pages before it lends)\n",
                 remote_->chan.hdr()->pid[1], last_block, lane_block_pages(), last_own_);
}

void Engine::remote_post(uint32_t kind, const std::vector<int>& words) {
    PipeMsg m;
    m.w.assign(words.begin(), words.end());
    remote_->post(kind, m);
}
// ---- end ds41 WP5b

void Engine::stage_select(int slot) {
    for (CardBuf* b : cb_) card_slot(*b, slot);
}

Engine::StageWin& Engine::stage_win(Ticket t) {
    for (StageWin& w : wins_)
        if (t && w.id == t) return w;
    throw std::runtime_error("pipe: no window in flight has ticket " + std::to_string(t));
}

void Engine::stage_inputs(int slot) {
    const SlotHost& H = slot_host_[(size_t) slot];
    h_.R0 = H.R0, h_.ple = H.ple;
    if (H.late) h_.ngram_late = H.late, h_.ngram_flag = H.late_flag;
}

int Engine::stage_token(const StageWin& w, int q) const {
    const size_t i = (size_t) q, h = history_.size(), b = w.before.size();
    return i < h ? history_[i] : i < h + b ? w.before[i - h] : w.tokens[i - h - b];
}

// a guess runs on from the lane's own states: what window w leaves there goes first into w's slot as its last row's
// snapshot (the window itself keeps those of the rows before), so a commit finds every row's there
void Engine::stage_seal(const StageWin& w) {
    constexpr int CJ = 2 * NL + HIST_JOBS;
    SlotHost& H = slot_host_[(size_t) w.slot];
    if (!H.seal_jobs) {
        H.seal_jobs = halloc<CopyJob>((size_t) NCARD * CJ);
        for (CardBuf* b : cb_) {
            ck(cudaSetDevice(b->dev), "set");
            H.seal_dev.push_back(dalloc<CopyJob>(CJ));
            cudaEvent_t e;
            ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
            own_event(e);
            H.seal_ev.push_back(e);
        }
    }
    const size_t at = w.tokens.size() - 1;
    const unsigned wrote = ((unsigned) w.ctl[1] & 1u) ^ 1u;   // the history half the window wrote (commit)
    on_cards([&](int c) {
        CardBuf& b = *cb_[c];
        const CardW& cw = m_.cards[c];
        card_slot(b, w.slot);
        const size_t sfloats = state_floats(cw), hfloats = (size_t) 3 * cw.conv_ch();
        ck(cudaEventSynchronize(H.seal_ev[(size_t) c]), "seal table");
        CopyJob* jobs = static_cast<CopyJob*>(H.seal_jobs) + (size_t) c * CJ;
        int k = 0;
        for (int l = 0; l < NL; ++l) {
            if (is_attn(l) || !card_has(c, l)) continue;
            jobs[k++] = {b.S[l], b.snap[l] + at * sfloats, sfloats * 4};
            jobs[k++] = {b.chist[l] + wrote * hfloats, b.hsnap[l] + at * hfloats, hfloats * 4};
        }
        k += hist_jobs(jobs + k, b, nullptr, at);
        for (int i = 0; i < k; ++i) {   // a commit's copies, the other way
            void* to = const_cast<void*>(jobs[i].src);
            jobs[i].src = jobs[i].dst, jobs[i].dst = to;
            if (((uintptr_t) jobs[i].dst | (uintptr_t) jobs[i].src | jobs[i].bytes) & 15u) throw std::runtime_error("ahead: a copy not 16-byte aligned");
        }
        CopyJob* dev = static_cast<CopyJob*>(H.seal_dev[(size_t) c]);
        ck(cudaMemcpyAsync(dev, jobs, (size_t) k * sizeof(CopyJob), cudaMemcpyHostToDevice, b.st), "seal jobs");
        ck(cudaEventRecord(H.seal_ev[(size_t) c], b.st), "seal jobs event");
        copy_many(dev, k, b.st);
        card_slot(b, out_slot_);
    });
}

void Engine::stage_let_go(int slot) {
    SlotHost& H = slot_host_[(size_t) slot];
    if (!H.dropped) return;
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaEventSynchronize(b->slots[(size_t) slot].ev1), "a dropped window");
    }
    H.dropped = false;
}

Engine::StageWin& Engine::stage_launch(StageKind kind, const std::vector<int>& lanes_in, const std::vector<int>& counts_in,
                                       const std::vector<int>& tokens, StageWin* on) {
    const std::string what = kind == SW_VERIFY ? "verify" : kind == SW_STEP ? "step" : "launch_rows";
    const std::vector<int> lanes = kind == SW_VERIFY ? std::vector<int>{cur_} : lanes_in;
    const int nl = (int) lanes.size();
    // the checks verify, step and verify_rows make, before anything changes
    if (on ? kind != SW_VERIFY : !pending_.empty() || sync_rows_ || sync_verify_) throw std::runtime_error(what + ": the last window is not committed");
    const int base = pos_ + (on ? (int) on->tokens.size() : 0);   // a verify's first position
    std::vector<int> counts;
    int T = 0;
    if (kind == SW_VERIFY) {
        T = (int) tokens.size();
        if (T < 1 || T > MAXT) throw std::runtime_error("window: 1..MAXT tokens");
        if (base + T > max_ctx_) throw std::runtime_error("window: context full");
        counts = {T};
    } else {
        if (kind == SW_STEP) {
            if (nl < 1 || nl > MAXT || (int) tokens.size() != nl) throw std::runtime_error("step: 1..MAXT lanes, a token each");
            counts.assign((size_t) nl, 1);
        } else {
            if (nl < 1 || (int) counts_in.size() != nl) throw std::runtime_error("verify_rows: one lane or more, a row count each");
            counts = counts_in;
        }
        for (int k : counts) {
            if (k < 1) throw std::runtime_error(what + ": a lane with no rows");
            T += k;
        }
        if (T > MAXT || (int) tokens.size() != T) throw std::runtime_error(what + ": at most MAXT rows in all, a token each");
        for (int i = 0; i < nl; ++i)
            if (lanes[i] < 0 || lanes[i] >= (int) lanes_.size()) throw std::runtime_error(what + ": no lane " + std::to_string(lanes[i]));
    }
    // a lane twice, a lane in flight, every slot taken: thrown here
    const int slot = on ? sched_->slot_behind(on->id) : sched_->next_slot(lanes);
    arena_churn();
    const auto t0 = std::chrono::steady_clock::now();
    SlotHost& H = slot_host_[(size_t) slot];
    stage_let_go(slot);   // done with the rows about to be written over
    stage_inputs(slot);   // the model's embed_into writes the rows here; stage 0's part uploads them
    StageWin w;
    w.kind = kind, w.slot = slot, w.lanes = lanes, w.counts = counts, w.tokens = tokens, w.t0 = t0;
    if (kind == SW_VERIFY) {
        ensure_pages(base + T);
        if (on) w.before = on->tokens;
        const std::function<int(int)> tok_at = [&](int q) { return stage_token(w, q); };
        if (remote_prev()) {   // ds41 WP5b: the rows come in from the first stage's process
        } else if (ngram_late()) embed_tokens_into(0, T, base, tok_at);   // the n-gram rows after the launch (stage_part)
        else embed_into(0, T, base, tok_at, nullptr);
        w.ctl[0] = base;
        w.ctl[1] = (int) take_tags(1);   // a ring clear drains the windows in flight first (the model's clear_rings)
    } else {
        // the current lane's scalars to its slot, so every lane reads from lanes_ (as step and verify_rows do)
        LaneHost& cur = lanes_[(size_t) cur_];
        cur.pos = pos_;
        cur.tag = tag_;
        cur.history = std::move(history_);
        const RowSegs sg = row_segs(counts);
        std::vector<unsigned> tags((size_t) nl);
        w.lane_ctl.assign((size_t) 2 * nl, 0);
        w.row_pos.assign((size_t) T, 0);
        try {
            for (int i = 0; i < nl; ++i) {
                const LaneHost& L = lanes_[(size_t) lanes[i]];
                const int k = counts[(size_t) i], r = sg.r0[(size_t) i];
                if (L.pos + k > max_ctx_) throw std::runtime_error(what + ": lane " + std::to_string(lanes[i]) + "'s context is full");
                ensure_pages_of(lanes[i], L.pos + k);
                const std::vector<int>& h = L.history;
                const int h0 = (int) h.size();
                if (!remote_prev())   // ds41 WP5b: the last of two processes takes its rows from the first's
                    embed_into(r, k, L.pos, [&](int q) -> int { return q < h0 ? h[(size_t) q] : tokens[(size_t) (r + q - h0)]; },
                               kind == SW_STEP ? "step" : "verify_rows");
                // the lane's recurrent history half flips, as a window of its own would
                tags[(size_t) i] = L.tag + 1u;
                w.lane_ctl[(size_t) 2 * i] = L.pos;
                w.lane_ctl[(size_t) 2 * i + 1] = (int) tags[(size_t) i];
                for (int j = 0; j < k; ++j) w.row_pos[(size_t) (r + j)] = L.pos + j;
            }
        } catch (...) {
            history_ = std::move(cur.history);
            throw;
        }
        for (int i = 0; i < nl; ++i) lanes_[(size_t) lanes[i]].tag = tags[(size_t) i];
        pos_ = cur.pos;
        tag_ = cur.tag;
        history_ = std::move(cur.history);
        cur.history.clear();
        w.ctl[0] = 0;
        w.ctl[1] = (int) ring_tag();   // a ring clear drains the windows in flight first
    }
    w.embed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // ---- ds41 WP5b: the last of two processes numbers the window as the first did (it runs every window the first
    // sends it, in order; a window the first dropped before sending leaves a gap)
    if (remote_prev() && expect_seq_) {
        if (expect_seq_ <= pipe_seq_)
            throw std::runtime_error(what + ": the first stage's window " + std::to_string(expect_seq_) + " after this one's " + std::to_string(pipe_seq_) +
                                     " (the two processes are out of step)");
        pipe_seq_ = expect_seq_ - 1;
        expect_seq_ = 0;
    }
    // ---- end ds41 WP5b
    w.seq = ++pipe_seq_;
    H.ctl[0] = w.ctl[0];
    H.ctl[1] = w.ctl[1];
    H.seq[0] = (int) w.seq;
    // the graph: the layout, then the slot (its outputs and link slot are baked in)
    std::vector<int> key = graph_key(lanes);
    if (kind == SW_ROWS) {
        key.push_back(-1);
        key.insert(key.end(), counts.begin(), counts.end());
    }
    key.push_back(-2);
    key.push_back(slot);
    const bool win = kind == SW_VERIFY;
    std::vector<size_t> busy;
    for (const StageWin& o : wins_)
        if (o.id && (o.kind == SW_VERIFY) == win) busy.push_back(o.gi);
    for (CardBuf* b : cb_)
        if (kind == SW_ROWS && !b->row_pos) {
            ck(cudaSetDevice(b->dev), "set");
            b->row_pos = dalloc<int>(MAXT);
        }
    bool hit = false;
    w.gi = graph_pick(win ? cb_[0]->win_graphs : cb_[0]->batch_graphs, T, key, hit, &busy);
    cap_slot_ = slot;
    cap_seq_ = 0;
    if (dump && win && procs()) throw std::runtime_error("FNX_DUMP: not with two processes (FNX_LAYERS): dump a one-process build");
    if (dump && win) {
        // dumping waits on the cards between layers: every stage's part at once, uncaptured
        stage_select(slot);
        for (int c = 0; c < NCARD; ++c) {
            CardBuf& b = *cb_[c];
            ck(cudaSetDevice(b.dev), "set");
            ck(cudaEventRecord(b.slots[(size_t) slot].ev0, b.st), "event");
            if (card_embeds(c)) rows_upload(b, T);
            ck(cudaMemcpyAsync(b.ctl, H.ctl, 2 * sizeof(int), cudaMemcpyHostToDevice, b.st), "ctl");
            ck(cudaMemcpyAsync(b.pipe_seq, H.seq, sizeof(int), cudaMemcpyHostToDevice, b.st), "pipe seq");
        }
        dump_dev("R0", -1, cb_[0]->R, T, ROW_W);
        enqueue(T, true);
        for (int c = 0; c < NCARD; ++c) {
            CardBuf& b = *cb_[c];
            ck(cudaSetDevice(b.dev), "set");
            if (card_head(c)) {
                ck(cudaMemcpyAsync(H.bv + (size_t) c * MAXT, b.best_v, (size_t) T * 4, cudaMemcpyDeviceToHost, b.st), "best v");
                ck(cudaMemcpyAsync(H.bi + (size_t) c * MAXT, b.best_i, (size_t) T * 4, cudaMemcpyDeviceToHost, b.st), "best i");
            }
            ck(cudaMemcpyAsync(H.err + c, err_word(b), 4, cudaMemcpyDeviceToHost, b.st), "window err");
            ck(cudaEventRecord(b.slots[(size_t) slot].ev1, b.st), "event");
        }
        stage_select(out_slot_);
        w.id = sched_->launch(lanes);
        (void) sched_->due(w.id);   // every part is in already
        wins_[(size_t) slot] = std::move(w);
        return wins_[(size_t) slot];
    }
    if (!hit) {   // capturing queues no work
        const auto tc = std::chrono::steady_clock::now();
        gtab_ = w.gi;
        const RowSegs sg = row_segs(counts);
        std::vector<std::vector<cudaGraph_t>> parts((size_t) NCARD);
        auto cut = [&](bool more) {
            for (int c = 0; c < NCARD; ++c) {
                if (!card_mine(c)) continue;
                ck(cudaSetDevice(cb_[c]->dev), "set");
                cudaGraph_t g;
                ck(cudaStreamEndCapture(cb_[c]->st, &g), "end capture");
                parts[(size_t) c].push_back(g);
                if (more) ck(cudaStreamBeginCapture(cb_[c]->st, cudaStreamCaptureModeRelaxed), "begin capture");
            }
        };
        if (kind == SW_VERIFY && cut_every_) capture_cut_ = [&] { cut(true); };
        capture([&] {
            for (int c = 0; c < NCARD; ++c) {
                if (!card_mine(c)) continue;
                CardBuf& b = *cb_[c];
                ck(cudaSetDevice(b.dev), "set");
                card_slot(b, slot);
                const size_t gi = w.gi;
                if (kind == SW_STEP) {   // step's lane tables (engine_common.cu step)
                    if (!b.lane_rows[gi]) b.lane_rows[gi] = dalloc<const int*>((size_t) LANE_ROW_COLS * MAXT);
                    std::vector<const int*> rows((size_t) LANE_ROW_COLS * MAXT, nullptr);
                    for (int r = 0; r < T; ++r) {
                        const LaneDev& LD = b.lanes[(size_t) lanes[(size_t) r]];
                        rows[(size_t) r] = LD.ctl;
                        rows[(size_t) (MAXT + r)] = LD.pt;
                        lane_row_extra(rows.data(), r, LD);
                    }
                    ck(cudaMemcpy(b.lane_rows[gi], rows.data(), rows.size() * sizeof(const int*), cudaMemcpyHostToDevice), "lane rows");
                    if (!b.lane_gdn[gi]) b.lane_gdn[gi] = dalloc<float*>((size_t) 2 * NL * MAXT);
                    std::vector<float*> gdn((size_t) 2 * NL * MAXT, nullptr);
                    for (int l = 0; l < NL; ++l)
                        for (int r = 0; r < T; ++r) {
                            gdn[(size_t) l * MAXT + r] = b.lanes[(size_t) lanes[(size_t) r]].S[(size_t) l];
                            gdn[(size_t) (NL + l) * MAXT + r] = b.lanes[(size_t) lanes[(size_t) r]].chist[(size_t) l];
                        }
                    ck(cudaMemcpy(b.lane_gdn[gi], gdn.data(), gdn.size() * sizeof(float*), cudaMemcpyHostToDevice), "lane recurrent rows");
                } else if (kind == SW_ROWS) {   // verify_rows' (engine_common.cu verify_rows)
                    if (!b.lane_rows[gi]) b.lane_rows[gi] = dalloc<const int*>((size_t) LANE_ROW_COLS * MAXT);
                    std::vector<const int*> rows((size_t) LANE_ROW_COLS * MAXT, nullptr);
                    for (int r = 0; r < T; ++r) {
                        const LaneDev& LD = b.lanes[(size_t) lanes[(size_t) sg.row_lane[(size_t) r]]];
                        rows[(size_t) r] = b.row_pos + r;
                        rows[(size_t) (MAXT + r)] = LD.pt;
                        lane_row_extra(rows.data(), r, LD);
                    }
                    ck(cudaMemcpy(b.lane_rows[gi], rows.data(), rows.size() * sizeof(const int*), cudaMemcpyHostToDevice), "lane rows");
                    if (!b.lane_gdn[gi]) b.lane_gdn[gi] = dalloc<float*>((size_t) 2 * NL * MAXT);
                    if (!b.seg_ctl[gi]) b.seg_ctl[gi] = dalloc<const int*>(MAXT);
                    if (!b.seg_row0[gi]) b.seg_row0[gi] = dalloc<int>(MAXT);
                    std::vector<float*> gdn((size_t) 2 * NL * MAXT, nullptr);
                    std::vector<const int*> sctl((size_t) MAXT, nullptr);
                    std::vector<int> srow0((size_t) MAXT, 0);
                    for (int s = 0; s < nl; ++s) {
                        const int i = sg.order[(size_t) s];
                        const LaneDev& LD = b.lanes[(size_t) lanes[(size_t) i]];
                        for (int l = 0; l < NL; ++l) {
                            gdn[(size_t) l * MAXT + s] = LD.S[(size_t) l];
                            gdn[(size_t) (NL + l) * MAXT + s] = LD.chist[(size_t) l];
                        }
                        sctl[(size_t) s] = LD.ctl;
                        srow0[(size_t) s] = sg.r0[(size_t) i];
                    }
                    ck(cudaMemcpy(b.lane_gdn[gi], gdn.data(), gdn.size() * sizeof(float*), cudaMemcpyHostToDevice), "lane recurrent rows");
                    ck(cudaMemcpy(b.seg_ctl[gi], sctl.data(), sctl.size() * sizeof(const int*), cudaMemcpyHostToDevice), "segment ctl");
                    ck(cudaMemcpy(b.seg_row0[gi], srow0.data(), srow0.size() * sizeof(int), cudaMemcpyHostToDevice), "segment rows");
                }
                if (kind != SW_VERIFY) ck(cudaStreamSynchronize(0), "lane tables");   // on the legacy stream, which b.st does not wait for
                ck(cudaStreamBeginCapture(b.st, cudaStreamCaptureModeRelaxed), "begin capture");
            }
            if (kind == SW_VERIFY) enqueue(T, false);
            else if (kind == SW_STEP) enqueue_batch(lanes);
            else enqueue_rows(lanes, counts);
            cut(false);
            for (int c = 0; c < NCARD; ++c) {
                if (!card_mine(c)) continue;
                ck(cudaSetDevice(cb_[c]->dev), "set");
                const std::vector<cudaGraph_t>& p = parts[(size_t) c];
                install_graph((win ? cb_[c]->win_graphs : cb_[c]->batch_graphs)[w.gi], p[0], key, std::vector<cudaGraph_t>(p.begin() + 1, p.end()));
            }
        });
        capture_cut_ = nullptr;
        w.capture_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
        (win ? captures_solo : captures_batched) += 1;
        captures_ms += w.capture_ms;
        stage_select(out_slot_);
    }
    w.pieces = 1 + (int) (win ? cb_[0]->win_graphs : cb_[0]->batch_graphs)[w.gi].rest.size();
    if (w.pieces > 1) ck(cudaSetDevice(cb_[0]->dev), "set");
    while (w.pieces > 1 && (int) H.piece_ev.size() < w.pieces) {
        cudaEvent_t e;
        ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
        own_event(e);
        H.piece_ev.push_back(e);
    }
    w.id = on ? sched_->launch_behind(on->id) : sched_->launch(lanes);
    wins_[(size_t) slot] = std::move(w);
    StageWin& W = wins_[(size_t) slot];
    // ds41 WP5b: the first of two processes writes the window's link slot (its number's) once the last has read the
    // window that used it before
    if (remote_next()) {
        const PipeHdr* hh = remote_->chan.hdr();
        const uint64_t need = W.seq > (unsigned) remote_->win.slots ? W.seq - (unsigned) remote_->win.slots : 0;
        remote_->chan.wait([&] { return pipe_ld(&hh->win_read) >= need; }, "a free window slot in the link");
    }
    const auto l0 = std::chrono::steady_clock::now();
    if (on) stage_seal(*on);
    stage_part(W, 0);
    W.launch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - l0).count();
    return W;
}

void Engine::stage_part(StageWin& w, int s) {
    const Stage& st = stage(s);
    // ---- ds41 WP5b: another process's stage. Before this one's: its rows come in through the link (the first stage's
    // process sent them). After it: the window goes to the last stage's process, numbered as here
    if (st.remote) {
        if (s < stages().local) return;
        // the last stage's process runs a window at a time: every window before this one committed first
        for (const StageWin& o : wins_)
            if (o.id && o.id < w.id && o.finished)
                throw std::runtime_error("pipe: window " + std::to_string(w.id) + " would go to the last stage's process before window " + std::to_string(o.id) +
                                         " is committed (with two processes, commit a window before finishing the next)");
        PipeMsg m = pipe_window((int) w.kind, w.seq, w.lanes, w.counts, w.tokens);
        w.cmd = remote_->post(PK_WINDOW, m);
        return;
    }
    // ---- end ds41 WP5b
    SlotHost& H = slot_host_[(size_t) w.slot];
    const int T = (int) w.tokens.size();
    stage_inputs(w.slot);
    // FNX_NGRAM=disk on a verify: the token rows up, the n-gram rows read after the launch (verify's late path)
    const bool late = s == 0 && w.kind == SW_VERIFY && ngram_late();
    const unsigned tag = (unsigned) w.ctl[1];
    if (late) {
        std::fill(H.err, H.err + NCARD, 0u);
        __atomic_store_n(h_.ngram_flag, ~tag, __ATOMIC_RELEASE);
    }
    const int first = sched_->get(w.id).on ? std::min(2, w.pieces) : w.pieces;   // a guess's: the rest by stage_push
    auto part = [&](int c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        card_slot(b, w.slot);
        ck(cudaEventRecord(b.slots[(size_t) w.slot].ev0, b.st), "event");
        if (s == 0) {
            if (late) rows_upload_tokens(b, T);
            else rows_upload(b, T);
        }
        ck(cudaMemcpyAsync(b.ctl, H.ctl, 2 * sizeof(int), cudaMemcpyHostToDevice, b.st), "ctl");
        ck(cudaMemcpyAsync(b.pipe_seq, H.seq, sizeof(int), cudaMemcpyHostToDevice, b.st), "pipe seq");
        if (w.kind != SW_VERIFY)
            for (size_t i = 0; i < w.lanes.size(); ++i)
                ck(cudaMemcpyAsync(b.lanes[(size_t) w.lanes[i]].ctl, &w.lane_ctl[2 * i], 2 * sizeof(int), cudaMemcpyHostToDevice, b.st), "lane ctl");
        if (w.kind == SW_ROWS) ck(cudaMemcpyAsync(b.row_pos, w.row_pos.data(), (size_t) T * sizeof(int), cudaMemcpyHostToDevice, b.st), "row positions");
        stage_pieces(w, c, 0, first);
        card_slot(b, out_slot_);   // between calls the outputs top_tokens and draft read: the window finished last
    };
    try {
        if (par_launch()) {
            on_cards([&](int c) {
                if (stage_of(c) == s) part(c);
            });
        } else {
            for (int c = st.c0; c < st.c0 + st.nc; ++c) part(c);
        }
        w.piece = first;
        if (late) ngram_rows_late(T, w.ctl[0], [&](int q) { return stage_token(w, q); }, tag);
    } catch (...) {
        if (!late) throw;
        // the cards' wait for the rows aborted (an error bit; they run to the window's end); rethrown at its finish
        w.late_err = std::current_exception();
        __atomic_store_n(h_.ngram_flag, tag ^ NGRAM_ABORT, __ATOMIC_RELEASE);
    }
}

void Engine::stage_pieces(StageWin& w, int c, int from, int to) {
    CardBuf& b = *cb_[c];
    SlotHost& H = slot_host_[(size_t) w.slot];
    const int T = (int) w.tokens.size();
    const CardBuf::GraphSlot& g = (w.kind == SW_VERIFY ? b.win_graphs : b.batch_graphs)[w.gi];
    for (int i = from; i < to; ++i) {
        ck(cudaGraphLaunch(i ? g.rest[(size_t) i - 1] : g.exec, b.st), "graph launch");
        if (c == 0 && w.pieces > 1) ck(cudaEventRecord(H.piece_ev[(size_t) i], b.st), "event");
    }
    if (to == w.pieces) {
        if (card_head(c)) {
            ck(cudaMemcpyAsync(H.bv + (size_t) c * MAXT, b.best_v, (size_t) T * 4, cudaMemcpyDeviceToHost, b.st), "best v");
            ck(cudaMemcpyAsync(H.bi + (size_t) c * MAXT, b.best_i, (size_t) T * 4, cudaMemcpyDeviceToHost, b.st), "best i");
        }
        ck(cudaMemcpyAsync(H.err + c, err_word(b), 4, cudaMemcpyDeviceToHost, b.st), "window err");
    }
    ck(cudaEventRecord(b.slots[(size_t) w.slot].ev1, b.st), "event");   // for a guess dropped half way too
}

void Engine::stage_push(StageWin& w, int to) {
    if (w.piece >= to) return;
    on_cards([&](int c) {
        if (stage_of(c) != 0) return;
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        card_slot(b, w.slot);
        stage_pieces(w, c, w.piece, to);
        card_slot(b, out_slot_);
    });
    w.piece = to;
}

void Engine::stage_idle() {
    for (StageWin& w : wins_) {
        if (!w.id || !w.piece || w.piece == w.pieces) continue;
        const std::vector<cudaEvent_t>& ev = slot_host_[(size_t) w.slot].piece_ev;
        while (w.passed < w.piece && cudaEventQuery(ev[(size_t) w.passed]) == cudaSuccess) ++w.passed;
        if (w.piece - w.passed < 2) stage_push(w, w.piece + 1);
    }
}

std::vector<int> Engine::stage_finish(StageWin& w) {
    if (w.finished) throw std::runtime_error("finish: ticket " + std::to_string(w.id) + " is finished already");
    for (const PipeSched::Part& p : sched_->due(w.id)) stage_part(stage_win(p.first), p.second);
    SlotHost& H = slot_host_[(size_t) w.slot];
    unsigned err = 0;
    float gpu_ms = 0.f;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        ck(cudaEventSynchronize(b.slots[(size_t) w.slot].ev1), "window sync");
        err |= H.err[c];
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, b.slots[(size_t) w.slot].ev0, b.slots[(size_t) w.slot].ev1), "event time");
        gpu_ms = std::max(gpu_ms, ms);
        last_card_ms[c] = ms;
    }
    sched_->finished(w.id);
    w.finished = true;
    out_slot_ = w.slot;
    stage_select(w.slot);
    const char* name = w.kind == SW_VERIFY ? "window" : w.kind == SW_STEP ? "step" : "verify_rows";
    if (w.late_err) {   // the host's n-gram rows failed after the launch: that failure, with what the cards said besides
        const std::exception_ptr le = w.late_err;
        w.late_err = nullptr;
        if (const char* e = window_error(err & ~64u, false)) {
            try {
                std::rethrow_exception(le);
            } catch (const std::exception& x) {
                throw std::runtime_error(std::string(x.what()) + "; and in the same window: " + e);
            }
        }
        std::rethrow_exception(le);
    }
    if (const char* e = window_error(err, false)) throw std::runtime_error(std::string(name) + ": " + e);
    const int T = (int) w.tokens.size();
    std::vector<int> out((size_t) T);
    if (remote_next()) {   // ds41 WP5b: the head is the last stage's process's: its tokens
        if (!w.cmd) throw std::logic_error("pipe: a finished window never went to the last stage");
        PipeMsg r = remote_->wait(w.cmd, PK_TOKENS);
        out = r.get_list();
        r.done();
        if ((int) out.size() != T) throw std::runtime_error(std::string(name) + ": the last stage gave " + std::to_string(out.size()) + " tokens for " + std::to_string(T) + " rows");
    } else {
        for (int t = 0; t < T; ++t) {
            int best = -1;
            for (int c = 0; c < NCARD; ++c)
                if (card_head(c) && (best < 0 || H.bv[(size_t) c * MAXT + t] > H.bv[(size_t) best * MAXT + t])) best = c;
            out[(size_t) t] = H.bi[(size_t) best * MAXT + t];
        }
    }
    // ds41 WP5b: the last of two processes has read the window's rows: the first may write its link slot again
    if (remote_prev()) remote_->chan.set_read(&remote_->chan.hdr()->win_read, w.seq);
    w.out = out;
    last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w.t0).count();
    last_embed_ms = w.embed_ms;
    last_gpu_ms = gpu_ms;
    last_launch_ms = w.launch_ms;
    if (w.kind == SW_VERIFY) {
        pending_ = w.tokens;
        sync_verify_ = w.id;
        if (rec_on()) rec_line("V " + rec_ints(w.tokens) + " " + rec_ints(out));
    } else if (w.kind == SW_STEP) {   // a step's rows are kept at once
        for (int r = 0; r < T; ++r) {
            const int lane = w.lanes[(size_t) r];
            (lane == cur_ ? history_ : lanes_[(size_t) lane].history).push_back(w.tokens[(size_t) r]);
            ++(lane == cur_ ? pos_ : lanes_[(size_t) lane].pos);
        }
        sched_->committed(w.id);
        w = StageWin{};
    } else {
        last_capture_ms = w.capture_ms;
        if (rec_on()) rec_line("R " + rec_ints(w.lanes) + " " + rec_ints(w.counts) + " " + rec_ints(w.tokens) + " " + rec_ints(out));
    }
    return out;
}

void Engine::stage_drain() {
    if (!sched_) return;
    for (const PipeSched::Part& p : sched_->drain()) stage_part(stage_win(p.first), p.second);
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaStreamSynchronize(b->st), "drain");
    }
}

// commit_rows (engine_common.cu) for a rows window of the stages: a lane cut back takes its kept row's states and
// histories from the window's slot's snapshots, on each card for its stage's recurrent layers; then the lanes and the
// slot are free
void Engine::stage_commit(StageWin& w, const std::vector<int>& keep) {
    if (w.kind != SW_ROWS || !w.finished) throw std::runtime_error("commit_rows: ticket " + std::to_string(w.id) + " is not a finished window");
    const int nl = (int) w.lanes.size();
    if ((int) keep.size() != nl) throw std::runtime_error("commit_rows: a kept count per lane");
    for (int i = 0; i < nl; ++i)
        if (keep[(size_t) i] < 1 || keep[(size_t) i] > w.counts[(size_t) i]) throw std::runtime_error("commit_rows: keep 1 .. its rows of each lane");
    const RowSegs sg = row_segs(w.counts);
    bool cut = false;
    for (int i = 0; i < nl; ++i) cut = cut || keep[(size_t) i] < w.counts[(size_t) i];
    if (cut) {
        constexpr int CJ = 2 * NL + HIST_JOBS;
        if (!h_.rows_commit_jobs) h_.rows_commit_jobs = halloc<CopyJob>((size_t) NCARD * MAXT * CJ);
        for (CardBuf* b : cb_)
            if (!b->rows_commit_jobs) {
                ck(cudaSetDevice(b->dev), "set");
                b->rows_commit_jobs = dalloc<CopyJob>((size_t) MAXT * CJ);
                ck(cudaEventCreateWithFlags(&b->rows_commit_ev, cudaEventDisableTiming), "commit_rows event");
                own_event(b->rows_commit_ev);
            }
        on_cards([&](int c) {
            CardBuf& b = *cb_[c];
            const CardW& cw = m_.cards[c];
            card_slot(b, w.slot);
            const size_t sfloats = state_floats(cw), hfloats = (size_t) 3 * cw.conv_ch();
            ck(cudaEventSynchronize(b.rows_commit_ev), "commit_rows table");
            CopyJob* jobs = static_cast<CopyJob*>(h_.rows_commit_jobs) + (size_t) c * MAXT * CJ;
            int k = 0;
            for (int i = 0; i < nl; ++i) {
                if (keep[(size_t) i] == w.counts[(size_t) i]) continue;
                const int lane = w.lanes[(size_t) i];
                const LaneDev& LD = b.lanes[(size_t) lane];
                const unsigned wrote = ((lane == cur_ ? tag_ : lanes_[(size_t) lane].tag) & 1u) ^ 1u;
                const size_t at = (size_t) (sg.r0[(size_t) i] + keep[(size_t) i] - 1);
                for (int l = 0; l < NL; ++l) {
                    if (is_attn(l) || !card_has(c, l)) continue;
                    jobs[k++] = {LD.S[(size_t) l], b.snap[l] + at * sfloats, sfloats * 4};
                    jobs[k++] = {LD.chist[(size_t) l] + wrote * hfloats, b.hsnap[l] + at * hfloats, hfloats * 4};
                }
                k += hist_jobs(jobs + k, b, &LD, at);
            }
            for (int i = 0; i < k; ++i)
                if (((uintptr_t) jobs[i].dst | (uintptr_t) jobs[i].src | jobs[i].bytes) & 15u) throw std::runtime_error("commit_rows: a copy not 16-byte aligned");
            if (k) {
                ck(cudaMemcpyAsync(b.rows_commit_jobs, jobs, (size_t) k * sizeof(CopyJob), cudaMemcpyHostToDevice, b.st), "commit_rows jobs");
                ck(cudaEventRecord(b.rows_commit_ev, b.st), "commit_rows event");
                copy_many(b.rows_commit_jobs, k, b.st);
            }
            card_slot(b, out_slot_);
        });
    }
    for (int i = 0; i < nl; ++i) {
        const int lane = w.lanes[(size_t) i];
        const auto from = w.tokens.begin() + sg.r0[(size_t) i];
        std::vector<int>& h = lane == cur_ ? history_ : lanes_[(size_t) lane].history;
        h.insert(h.end(), from, from + keep[(size_t) i]);
        (lane == cur_ ? pos_ : lanes_[(size_t) lane].pos) += keep[(size_t) i];
    }
    sched_->committed(w.id);
    if (sync_rows_ == w.id) sync_rows_ = 0;
    w = StageWin{};
    if (remote_next()) remote_->post(PK_COMMIT_ROWS, pipe_commit_rows(keep));   // ds41 WP5b: the last stage's process commits alike
    if (rec_on()) rec_line("K " + rec_ints(keep));
}

#else   // a model whose engine runs one stage: never reached (pipe.hpp refuses FNX_STAGES)

[[noreturn]] static void no_stages() { throw std::logic_error("pipeline stages: this model's engine runs one stage"); }
void Engine::stages_init() {}
void Engine::stage_select(int) {}
Engine::StageWin& Engine::stage_launch(StageKind, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&, StageWin*) { no_stages(); }
void Engine::stage_seal(const StageWin&) { no_stages(); }
void Engine::stage_let_go(int) { no_stages(); }
void Engine::stage_inputs(int) { no_stages(); }
void Engine::stage_push(StageWin&, int) { no_stages(); }
void Engine::stage_idle() {}
void Engine::stage_pieces(StageWin&, int, int, int) { no_stages(); }
int Engine::stage_token(const StageWin&, int) const { no_stages(); }
void Engine::stage_part(StageWin&, int) { no_stages(); }
std::vector<int> Engine::stage_finish(StageWin&) { no_stages(); }
void Engine::stage_drain() {}
void Engine::stage_commit(StageWin&, const std::vector<int>&) { no_stages(); }
Engine::StageWin& Engine::stage_win(Ticket) { no_stages(); }
void Engine::remote_open() { no_stages(); }
void Engine::remote_ready(int, int) {}
void Engine::remote_post(uint32_t, const std::vector<int>&) { no_stages(); }

#endif

}  // namespace fnx

FNX_CODE_MODULE
