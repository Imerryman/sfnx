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
#include "env.hpp"
#include "graph_capture.hpp"
#include "pipe.hpp"
#include "pipe_sched.hpp"
#if FNX_DS41
#include "ds41_verify_timing.hpp"
#include "ds41_prompt_pipeline.hpp"
#include "ds41_stage_queue.hpp"
#include "ds41_tier.hpp"
#endif
#if FNX_MODEL_STAGES
#include "pipe.cuh"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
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

#if FNX_MODEL_STAGES

void Engine::stages_init() {
    if (!staged()) return;
    const int ns = stage_slots();
    sched_ = std::make_unique<PipeSched>(nstages(), ns);
    wins_.assign((size_t) ns, StageWin{});
    slot_host_.assign((size_t) ns, SlotHost{});
    int capacity = MAXT;
#if FNX_DS41
    capacity = m_.ds41_rt->prompt_rows;
#endif
    for (SlotHost& h : slot_host_) {
        h.pitch = capacity;
        h.R0 = halloc<float>((size_t) capacity * ROW_W);
#if FNX_DS41
        h.ple = halloc<float>((size_t) capacity * 2 * 6144); // ds41 WP9d
        h.tables = halloc<const int*>((size_t) NCARD * LANE_ROW_COLS * MAXT);
        h.at = halloc<int>((size_t) 3 * MAXT);
#endif
        h.ctl = halloc<int>(2);
        h.seq = halloc<int>(1);
        h.bv = halloc<float>((size_t) NCARD * capacity);
        h.bi = halloc<int>((size_t) NCARD * capacity);
        h.err = halloc<unsigned>(NCARD);
    }
    links_.clear();
    for (int s = 0; s + 1 < nstages(); ++s)
        links_.push_back(pipe_link_alloc(ns, capacity, PIPE_ROW_BYTES, stage(s).nc, [](void* p) { own_pinned(p); }));
}

void Engine::stage_select(int slot) {
    for (CardBuf* b : cb_) card_slot(*b, slot);
}

Engine::StageWin& Engine::stage_win(Ticket t) {
    for (StageWin& w : wins_)
        if (t && w.id == t) return w;
    throw std::runtime_error("pipe: no window in flight has ticket " + std::to_string(t));
}

// The graph of T rows into its place gi on every card, for a window kind in slot `slot`, over these lanes and row counts, and the rows' lanes into its
// table. Capturing queues no work. Its ms. Throws NoGraphRoom, the table written and no card with a graph there, when one of them has no memory for it, or
// (room: false) to begin with.
double Engine::stage_capture(StageKind kind, size_t gi, const std::vector<int>& key, const std::vector<int>& lanes, const std::vector<int>& counts, int T, int slot, bool room) {
    const bool win = kind == SW_VERIFY;
    const int nl = (int) lanes.size();
    const auto tc = std::chrono::steady_clock::now();
#if FNX_DS41
    const auto first = stage_hold(0), second = stage_hold(1);   // (what anybody else launched on these streams now would be captured too)
#endif
    gtab_ = gi, cap_slot_ = slot, cap_seq_ = 0;
    const RowSegs sg = row_segs(counts);
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        card_slot(b, slot);
        if (kind == SW_ROWS && !b.row_pos) b.row_pos = dalloc<int>(MAXT);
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
        ck(cudaStreamSynchronize(0), "tables");   // staged is not arrived, and b.st does not wait for the default stream
    }
    const auto place = [&](CardBuf& b) -> CardBuf::GraphSlot& { return (win ? b.win_graphs : b.batch_graphs)[gi]; };
    try {
        if (!room) throw NoGraphRoom("not tried");
        int full = -1;
#if FNX_DS41
        // Past FNX_DS41_GRAPH_LIMIT a card has no room, another one each time and never the first: those before it have their graph by then, and those behind it
        // are still recording.
        if (graph_limit_ >= 0 && graphs_held() - !!place(*cb_[0]).exec >= graph_limit_) full = 1 + int(graphs_refused++ % (NCARD - 1));
#endif
        GraphCapture<NCARD> capture;
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            capture.begin(c, cb_[c]->dev, cb_[c]->st);
        }
        if (kind == SW_VERIFY) enqueue(T, false);
        else if (kind == SW_STEP) enqueue_batch(lanes);
        else enqueue_rows(lanes, counts);
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            capture.install(c, place(*cb_[c]).exec, c == full);
            place(*cb_[c]).key = key;
        }
    } catch (const NoGraphRoom&) {
        for (CardBuf* b : cb_) {
            ck(cudaSetDevice(b->dev), "set");
            ck(destroy_graph_exec(place(*b).exec), "graph exec destroy");
            place(*b).key.clear();
        }
        stage_select(out_slot_);
        throw;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
    (win ? captures_solo : captures_batched) += 1;
    captures_ms += ms;
    stage_select(out_slot_);
    return ms;
}

#if FNX_DS41
void Engine::window_errors(unsigned err, const char* what, const StageWin* w) {
    fault_check();
    const char* e = window_error(err, false);
    if (!e) return;
    fault_ = std::string(what) + ": " + e;
    if (w && cb_[0]->win.lab) {   // for the lab in which a card comes late (serve/ds41/window_check.py): a card that has flagged this window may not lose that to one behind it
        std::string then, after;
        stage_drain();
        for (int c = 0; c < NCARD; ++c) {
            unsigned now = 0;
            ck(cudaSetDevice(cb_[c]->dev), "set"), ck(cudaDeviceSynchronize(), "fault");
            ck(cudaMemcpy(&now, err_word(*cb_[c]), 4, cudaMemcpyDeviceToHost), "fault");
            then += " " + std::to_string(slot_host_[(size_t) w->slot].err[c]), after += " " + std::to_string(now);
        }
        const auto behind = std::count_if(wins_.begin(), wins_.end(), [&](const StageWin& o) { return o.id > w->id; });
        std::fprintf(stderr, "ds41 fault: window %u: the cards' error words%s; when the %ld behind it are through%s\n", w->id, then.c_str(), long(behind), after.c_str());
    }
    fault_check();
}
int Engine::graphs_held() const {
    int n = 0;
    for (const auto* v : {&cb_[0]->batch_graphs, &cb_[0]->win_graphs})
        for (const auto& g : *v) n += g.exec != nullptr;
    return n;
}
// FNX_DS41_GRAPH_BY_ROWS=1: every graph a window can ask for, one a row count and slot, before anybody waits for one (25 to 50 ms each), and the
// draft's: what they take of the cards is taken before the first request, and nothing after it.
void Engine::stage_capture_rows() {
    if (!graphs_by_rows_) return;
    const auto t0 = std::chrono::steady_clock::now();
    const auto free0 = free_vram_mib();
    try {
        for (int slot = 0; slot < stage_slots(); ++slot)
            for (int T = 1; T <= MAXT; ++T) {
                const std::vector<int> key = rows_key(slot);
                bool hit = false;
                const size_t gi = graph_pick(cb_[0]->batch_graphs, T, key, hit, nullptr);
                if (!hit) stage_capture(SW_ROWS, gi, key, {0}, {T}, T, slot, true);
            }
        if (block_source_) block_source_->record();
    } catch (const NoGraphRoom&) {
        if (graph_limit_ < 0) throw std::runtime_error("ds41: the cards have no room for the window graphs; FNX_DS41_HEADROOM_MIB leaves it");
    }
    std::string took;
    const auto free1 = free_vram_mib();
    for (size_t c = 0; c < free1.size(); ++c) took += (c ? " / " : "") + std::to_string(free0[c] - free1[c]);
    std::fprintf(stderr, "ds41 graphs: %d for windows of 1 to %d rows%s recorded in %.0f ms, %s MiB of the cards\n", graphs_held(), MAXT, block_source_ ? " and the draft's" : "",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), took.c_str());
}
// The window graph used longest ago goes, on every card, unless a window in flight is run by it. false: there is none to go.
bool Engine::drop_graph() {
    int of = -1;   // 0: batch_graphs, 1: win_graphs
    size_t at = 0;
    unsigned long long used = 0;
    const auto place = [](CardBuf& b, int which) -> std::vector<CardBuf::GraphSlot>& { return which ? b.win_graphs : b.batch_graphs; };
    for (int which = 0; which < 2; ++which) {
        const auto& v = place(*cb_[0], which);
        for (size_t i = 0; i < v.size(); ++i) {
            const bool busy = std::any_of(wins_.begin(), wins_.end(), [&](const StageWin& w) { return w.id && w.gi == i && which == (w.kind == SW_VERIFY && !w.by_rows); });
            if (v[i].exec && !busy && (of < 0 || v[i].used < used)) of = which, at = i, used = v[i].used;
        }
    }
    if (of < 0) return false;
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(destroy_graph_exec(place(*b, of)[at].exec), "graph exec destroy");
        place(*b, of)[at].key.clear();
    }
    ++graphs_dropped;
    return true;
}
#endif

Engine::StageWin& Engine::stage_launch(StageKind kind, const std::vector<int>& lanes_in, const std::vector<int>& counts_in,
                                       const std::vector<int>& tokens) {
#if FNX_DS41
    fault_check();   // (nothing more goes to cards one of which has flagged an error)
    const StageWin* previous = nullptr;
    bool wide = kind == SW_PROMPT32;
    if (kind == SW_PROMPT_NEXT) {
        const auto& rt = *m_.ds41_rt;
        if (!rt.prompt_pipeline || !admission_prefill_ || !rt.cpu_tier || dump ||
            on_prefill_submitted || on_prefill_chunk || !lanes_in.empty() || !counts_in.empty() ||
            sched_->in_flight() != 1 || cur_ < 0 || cur_ >= int(lanes_.size()) ||
            tokens.size() != size_t(rt.prompt_rows) || history_.size() != size_t(pos_))
            throw std::runtime_error("ds41: expected an adjacent full prompt window");
        previous = &stage_win(sched_->tickets().front().id);
        if (previous->finished || previous->kind != SW_VERIFY || previous->tokens.size() != tokens.size() ||
            previous->ctl[0] != pos_ || previous->lanes != std::vector<int>{cur_} ||
            max_ctx_ - pos_ < 2 * rt.prompt_rows)
            throw std::runtime_error("ds41: invalid previous prompt state");
        wide = rt.prompt_rows == ds41::WIDE_PROMPT;
        kind = SW_VERIFY;
    } else if (wide) {
        if (!admission_prefill_ || stage_busy() || dump || on_prefill_submitted ||
            !lanes_in.empty() || !counts_in.empty() || !m_.ds41_rt->cpu_tier)
            throw std::runtime_error("ds41: expected an idle staged solo prompt");
        kind = SW_VERIFY;
    }
    using Timing = ds41::VerifyTiming;
    const bool timed = verify_timing_ && kind == SW_ROWS;
    const auto submit_begin = timed ? Timing::Clock::now() : Timing::Clock::time_point{};
#endif
    const std::string what = kind == SW_VERIFY ? "verify" : kind == SW_STEP ? "step" : "launch_rows";
    const std::vector<int> lanes = kind == SW_VERIFY ? std::vector<int>{cur_} : lanes_in;
    const int nl = (int) lanes.size();
    // the checks verify, step and verify_rows make, before anything changes
    if (!pending_.empty() || sync_rows_) throw std::runtime_error(what + ": the last window is not committed");
#if FNX_DS41
    for (int lane : lanes)   // (the layers miss rows of a half-read lane that its next ones would read)
        if (lane >= 0 && lane < (int) lanes_.size()) refuse_window(lane, what.c_str());
#endif
    std::vector<int> counts;
    int T = 0, bucket = 0;
    if (kind == SW_VERIFY) {
        if (tokens.size() > 2 * MAXT) throw std::runtime_error("window: too many tokens");
        T = (int) tokens.size();
#if FNX_DS41
        bucket = ds41::prompt_bucket(T, wide, m_.ds41_rt->prompt_rows);
#else
        if (T < 1 || T > MAXT) throw std::runtime_error("window: 1..MAXT tokens");
        bucket = T;
#endif
        if (pos_ + T > max_ctx_) throw std::runtime_error("window: context full");
        if (ngram_late()) throw std::runtime_error("verify: the n-gram rows read after the launch have no stage path");
        counts = {T};
    } else {
        if (kind == SW_STEP) {
            if (nl < 1 || nl > MAXT || (int) tokens.size() != nl) throw std::runtime_error("step: 1..MAXT lanes, a token each");
            counts.assign((size_t) nl, 1);
        } else {
            if (lanes.empty() || counts_in.size() != lanes.size()) throw std::runtime_error("verify_rows: one lane or more, a row count each");
            if (lanes.size() > MAXT) throw std::runtime_error(what + ": at most MAXT rows in all, a token each");
            counts = counts_in;
        }
        T = checked_row_count(counts, tokens.size(), what);
        for (int i = 0; i < nl; ++i)
            if (lanes[i] < 0 || lanes[i] >= (int) lanes_.size()) throw std::runtime_error(what + ": no lane " + std::to_string(lanes[i]));
    }
    const int slot =
#if FNX_DS41
        previous ? sched_->prompt_slot(previous->id, cur_) :
#endif
        sched_->next_slot(lanes);
    arena_churn();
    const auto t0 = std::chrono::steady_clock::now();
    SlotHost& H = slot_host_[(size_t) slot];
#if FNX_DS41
    h_.ple = H.ple; // ds41 WP9d: select this ticket's Engram rows
#endif
    h_.R0 = H.R0;   // the model's embed_into writes the rows here; stage 0's part uploads them
    StageWin w;
    w.kind = kind, w.slot = slot, w.lanes = lanes, w.counts = counts, w.tokens = tokens, w.t0 = t0;
    if (kind == SW_VERIFY) {
        int begin = pos_;
#if FNX_DS41
        if (previous) begin += T;
        ensure_pages(begin + T);
        auto token = [&](int q) {
            return ds41::prompt_input(history_, previous ? &previous->tokens : nullptr, tokens, q);
        };
        ds41::prompt_tiles(T, [&](int r, int count) { embed_into(r, count, begin + r, token, nullptr); });
#else
        ensure_pages(pos_ + T);
        const int h0 = (int) history_.size();
        auto token = [&](int q) -> int { return q < h0 ? history_[(size_t) q] : tokens[(size_t) (q - h0)]; };
        embed_into(0, T, pos_, token, nullptr);
#endif
        w.ctl[0] = begin;
        w.ctl[1] = (int) take_tags(1);   // a ring clear drains the windows in flight first (the model's clear_rings)
#if FNX_DS41
        w.by_rows = graphs_by_rows_ && !wide && !dump;
        for (int r = 0; w.by_rows && r < T; ++r) w.row_pos.push_back(begin + r);
#endif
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
    w.seq = ++pipe_seq_;
    H.ctl[0] = w.ctl[0];
    H.ctl[1] = w.ctl[1];
    H.seq[0] = (int) w.seq;
    // the graph: the layout, then the slot (its outputs and link slot are baked in)
    std::vector<int> key = graph_key(lanes);
#if FNX_DS41
    if (kind != SW_VERIFY) w.by_rows = graphs_by_rows_;
#endif
    if (kind == SW_ROWS || w.by_rows) {
        key.push_back(-1);
        key.insert(key.end(), counts.begin(), counts.end());
    }
#if FNX_DS41
    // The kernels find a row's lane in the graph's table and nowhere else, and their grids depend on the rows alone: one graph a row
    // count, its table written again when the rows are split otherwise, for a lane alone too. A graph for every lane and split took 10 to 14% of two and
    // three streams' time to record, and in the end more of a card than it had.
    const std::vector<int> split = key;
    const bool by_rows = w.by_rows;
    if (by_rows) key = rows_key(slot);
    else
#endif
    key.push_back(-2), key.push_back(slot);
    const bool win = kind == SW_VERIFY && !w.by_rows;
    std::vector<size_t> busy;
    for (const StageWin& o : wins_)
        if (o.id && (o.kind == SW_VERIFY && !o.by_rows) == win) busy.push_back(o.gi);
    bool hit = false;
    w.gi = graph_pick(win ? cb_[0]->win_graphs : cb_[0]->batch_graphs, win ? bucket : T, key, hit, &busy);
    cap_slot_ = slot;
    cap_seq_ = 0;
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
                ck(cudaMemcpyAsync(H.bv + (size_t) c * H.pitch, b.best_v, (size_t) T * 4, cudaMemcpyDeviceToHost, b.st), "best v");
                ck(cudaMemcpyAsync(H.bi + (size_t) c * H.pitch, b.best_i, (size_t) T * 4, cudaMemcpyDeviceToHost, b.st), "best i");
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
    const auto capture = [&](bool room) { w.capture_ms = stage_capture(w.by_rows ? SW_ROWS : kind, w.gi, key, lanes, counts, T, slot, room); };
#if FNX_DS41
    // On a card without room for the graph the ones used longest ago make it. Where none is left to go the window runs without one, and the next 64 that
    // have none do not try: a try takes as long as a window.
    for (const bool room = !plain_windows_; !hit;) {
        try {
            capture(room);
            break;
        } catch (const NoGraphRoom& e) {
            if (room && drop_graph()) continue;
            w.plain = true;
            ++windows_plain;
            plain_windows_ = room ? 64 : plain_windows_ - 1;
            if (room) std::fprintf(stderr, "ds41: a card has no room for a window's graph (%s): the window runs without\n", e.what());
            break;
        }
    }
    if (by_rows) {
        table_split_.resize(cb_[0]->batch_graphs.size());
        auto& held = table_split_[w.gi];
        w.new_table = hit && held != split;   // (a capture has written its own)
        held = split;
    }
#else
    if (!hit) capture(true);
#endif
    w.id =
#if FNX_DS41
        previous ? sched_->prompt_successor(previous->id, cur_) :
#endif
        sched_->launch(lanes);
    wins_[(size_t) slot] = std::move(w);
    StageWin& W = wins_[(size_t) slot];
    const auto l0 = std::chrono::steady_clock::now();
#if FNX_DS41
    if (!queues_.empty()) stage_post(W);
    else stage_part(W, 0);
    if (W.plain && win)   // (its kernels are given the current lane, which by finish() may be another)
        for (const PipeSched::Part& p : sched_->due(W.id)) stage_part(stage_win(p.first), p.second);
#else
    stage_part(W, 0);
#endif
    const auto submitted = std::chrono::steady_clock::now();
    W.launch_ms = std::chrono::duration<double, std::milli>(submitted - l0).count();
#if FNX_DS41
    if (timed) {
        W.verify_submitted = submitted;
        W.verify_submit_us = Timing::us(submit_begin, submitted);
    }
    // Once this window runs, so that choosing the next swaps costs it nothing.
    unsigned oldest = W.id;
    for (const auto& t : sched_->tickets())
        if (!t.finished) oldest = std::min(oldest, t.id);
    // Beside a bulk read no expert starts to move: its launches would have to be waited for as a window's are.
    if (!bulk_reading()) {
        const bool pauses = ds41::adapt_in_pauses(*m_.ds41_rt);
        if (!queues_.empty() && !pauses) queues_[0]->launched(W.id);   // (what moves waits on the cards for this window's end there)
        ds41::adapt_decide(*m_.ds41_rt, W.id, oldest, W.slot, false);
        if (pauses) for (auto& q : queues_) q->wake();
    }
#endif
    return W;
}

// Stage s's part of a window on its cards, through each(card, f): what it reads, its graph, what it gives back. All of it by the window's own slot, and
// nothing of the engine's changes: with a stage queue this runs on the queue's thread.
template <class Each> void Engine::stage_send(const StageWin& w, int s, Each each) {
    SlotHost& H = slot_host_[(size_t) w.slot];
    const int T = (int) w.tokens.size();
#if FNX_DS41
    const bool placed = w.kind == SW_ROWS || w.by_rows;   // each row's position is uploaded, and where its lane is stands in the graph's table
    const int *lane_ctl = H.at, *row_pos = H.at + 2 * MAXT;   // (page-locked)
#else
    const bool placed = w.kind == SW_ROWS;
    const int *lane_ctl = w.lane_ctl.data(), *row_pos = w.row_pos.data();
#endif
    each([&](int c) {
        CardBuf& b = *cb_[c];
        const auto& o = b.slots[(size_t) w.slot];
#if FNX_DS41
        if (b.late == w.id) std::this_thread::sleep_for(std::chrono::seconds(12));   // FNX_DS41_LATE_CARD
#endif
        ck(cudaSetDevice(b.dev), "set");
        ck(cudaEventRecord(o.ev0, b.st), "event");
#if FNX_DS41
        ds41::Fetch small[ds41::FETCHES];   // FNX_DS41_FETCH=1: what goes in, for one kernel to fetch
        int n = 0;
        const auto upload = [&](void* dst, const void* host, size_t bytes, const char* what) {
            if (fetch_) small[n++] = {dst, host, bytes};
            else ck(cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, b.st), what);
        };
        if (s == 0) {
            upload(b.R, H.R0, (size_t) T * N * 4, "embeddings");
            upload(b.ple_rows, H.ple, (size_t) T * 2 * 6144 * 4, "Engram rows");
        }
#else
        const auto upload = [&](void* dst, const void* host, size_t bytes, const char* what) { ck(cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, b.st), what); };
        if (s == 0) rows_upload(b, T);
#endif
        upload(b.ctl, H.ctl, 2 * sizeof(int), "ctl");
        upload(b.pipe_seq, H.seq, sizeof(int), "pipe seq");
        if (w.kind != SW_VERIFY)
            for (size_t i = 0; i < w.lanes.size(); ++i) upload(b.lanes[(size_t) w.lanes[i]].ctl, lane_ctl + 2 * i, 2 * sizeof(int), "lane ctl");
        if (placed) upload(b.row_pos, row_pos, (size_t) T * sizeof(int), "row positions");
#if FNX_DS41
        if (w.new_table) {   // (the window before that read the old one is through: it had this slot)
            const int** t = H.tables + (size_t) c * LANE_ROW_COLS * MAXT;
            for (size_t i = 0, r = 0; i < w.lanes.size(); ++i)
                for (int j = 0; j < w.counts[i]; ++j, ++r) {
                    const LaneDev& lane = b.lanes[(size_t) w.lanes[i]];
                    t[r] = b.row_pos + r, t[MAXT + r] = lane.pt;
                    lane_row_extra(t, (int) r, lane);
                }
            upload(b.lane_rows[w.gi], t, (size_t) LANE_ROW_COLS * MAXT * sizeof(const int*), "lane rows");
        }
        if (n) ds41::fetch(small, n, b.st);
#endif
        if (w.plain) return;
        ck(cudaGraphLaunch((w.kind == SW_VERIFY && !w.by_rows ? b.win_graphs : b.batch_graphs)[w.gi].exec, b.st), "graph launch");
        stage_results(w, c);
    });
}
void Engine::stage_results(const StageWin& w, int c) {
    CardBuf& b = *cb_[c];
    SlotHost& H = slot_host_[(size_t) w.slot];
    const auto& o = b.slots[(size_t) w.slot];
    const size_t bytes = w.tokens.size() * 4;
    if (card_head(c)) {
        ck(cudaMemcpyAsync(H.bv + (size_t) c * H.pitch, o.best_v, bytes, cudaMemcpyDeviceToHost, b.st), "best v");
        ck(cudaMemcpyAsync(H.bi + (size_t) c * H.pitch, o.best_i, bytes, cudaMemcpyDeviceToHost, b.st), "best i");
    }
#if FNX_DS41
    ds41::adapt_heat(b, w.slot);
#endif
    ck(cudaMemcpyAsync(H.err + c, err_word(b), 4, cudaMemcpyDeviceToHost, b.st), "window err");
    ck(cudaEventRecord(o.ev1, b.st), "event");
}

// The host's part of launching a window, before its first stage's.
void Engine::stage_inputs(StageWin& w) {
#if FNX_DS41
    SlotHost& H = slot_host_[(size_t) w.slot];
    ds41::pool_window(*m_.ds41_rt, H.ctl, w.tokens, admission_prefill_);
    if (w.kind != SW_VERIFY) std::copy(w.lane_ctl.begin(), w.lane_ctl.end(), H.at);
    if (w.kind == SW_ROWS || w.by_rows) std::copy(w.row_pos.begin(), w.row_pos.end(), H.at + 2 * MAXT);
#else
    (void) w;
#endif
}

void Engine::stage_part(StageWin& w, int s) {
    const Stage& st = stage(s);
#if FNX_DS41
    const auto gate = bulk_gate(s);
    ds41::adapt_flip(*m_.ds41_rt, s, w.id);
#else
    h_.R0 = slot_host_[(size_t) w.slot].R0;   // (rows_upload's)
#endif
    if (s == 0) stage_inputs(w);
    stage_send(w, s, [&](auto part) {
        if (par_launch() && !w.plain)
            on_cards([&](int c) {
                if (stage_of(c) == s) part(c);
            });
        else
            for (int c = st.c0; c < st.c0 + st.nc; ++c) part(c);
    });
#if FNX_DS41
    if (!w.plain) return;
    std::vector<CardBuf*> cards(cb_.begin() + st.c0, cb_.begin() + st.c0 + st.nc);
    for (CardBuf* b : cards) card_slot(*b, w.slot);
    ds41_layers(cards, (int) w.tokens.size(), w.kind != SW_VERIFY || w.by_rows, w.gi, {}, &links_, w.slot);
    for (int c = st.c0; c < st.c0 + st.nc; ++c) {
        ck(cudaSetDevice(cb_[c]->dev), "set");
        stage_results(w, c);
        card_slot(*cb_[c], out_slot_);
    }
#endif
}

#if FNX_DS41
// FNX_DS41_STAGE_QUEUE=1: both parts of the window to their stages' queues, in the order of the launches. The second waits for the first's rows there,
// or in front of idle cards.
void Engine::stage_post(StageWin& w) {
    (void) sched_->due(w.id);
    if (w.plain) {   // (its kernels go by the engine's present selection: from this thread, once everything before it is launched)
        for (auto& q : queues_) q->drain();
        for (int s = 0; s < nstages(); ++s) {
            queues_[(size_t) s]->take();
            stage_part(w, s);
            ds41::adapt_beside(*m_.ds41_rt, s, w.id);
            queues_[(size_t) s]->done(stage_ended(w, s), w.id);
        }
        return;
    }
    stage_inputs(w);
    for (int s = 0; s < nstages(); ++s) {
        ds41::StageQueue::Part p;
        p.ticket = w.id;
        p.launch = [this, &w, s, id = w.id, swaps = ds41::adapt_due(*m_.ds41_rt, s, w.id)] {
            ds41::adapt_apply(*m_.ds41_rt, s, id, swaps);
            stage_send(w, s, [&](auto part) { on_stage(s, part); });
            ds41::adapt_beside(*m_.ds41_rt, s, id);
            return stage_ended(w, s);
        };
        if (s) {
            const auto* before = queues_[(size_t) s - 1].get();
            p.ready = [before, id = w.id] { return before->through(id); };
            p.coming = [before, id = w.id] { return before->sent(id); };
        }
        p.last = s + 1 == nstages() && w.kind == SW_ROWS;
        queues_[(size_t) s]->post(std::move(p));
    }
}
std::function<bool()> Engine::stage_ended(const StageWin& w, int s) const {
    std::vector<cudaEvent_t> ends;
    for (int c = stage(s).c0; c < stage(s).c0 + stage(s).nc; ++c) ends.push_back(cb_[(size_t) c]->slots[(size_t) w.slot].ev1);
    return [ends] {
        for (auto e : ends) {
            const auto state = cudaEventQuery(e);
            if (state == cudaErrorNotReady) return false;
            ck(state, "a stage's window");
        }
        return true;
    };
}
#endif

void Engine::start_next() {
#if FNX_DS41
    if (!queues_.empty()) return queues_.back()->followed(settled_);
    if (!next_first_ || !sched_) return;
    for (const PipeSched::Part& p : sched_->next()) stage_part(stage_win(p.first), p.second);
#endif
}

std::vector<int> Engine::stage_finish(StageWin& w) {
#if FNX_DS41
    fault_check();
    using Timing = ds41::VerifyTiming;
    const bool timed = verify_timing_ && w.kind == SW_ROWS;
    const auto settle_begin = timed ? Timing::Clock::now() : Timing::Clock::time_point{};
#endif
    if (w.finished) throw std::runtime_error("finish: ticket " + std::to_string(w.id) + " is finished already");
#if FNX_DS41
    const auto later_begin = timed ? Timing::Clock::now() : Timing::Clock::time_point{};
#endif
    for (const PipeSched::Part& p : sched_->due(w.id)) stage_part(stage_win(p.first), p.second);
#if FNX_DS41
    for (auto& q : queues_) q->launched(w.id);
    settled_ = w.id;
    const bool first_out = std::none_of(sched_->tickets().begin(), sched_->tickets().end(), [&](const PipeSched::Ticket& t) { return !t.finished && t.id < w.id; });
    if (first_out && !bulk_reading()) {
        ds41::adapt_decide(*m_.ds41_rt, sched_->last(), w.id, w.slot, true);
        if (ds41::adapt_in_pauses(*m_.ds41_rt)) for (auto& q : queues_) q->wake();
    }
    const auto completion_begin = timed ? Timing::Clock::now() : Timing::Clock::time_point{};
#endif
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
#if FNX_DS41
    const auto completion_end = timed ? Timing::Clock::now() : Timing::Clock::time_point{};
    if (busy_) {
        double from[2], to[2];
        for (int s = 0; s < 2; ++s) {
            const CardBuf& b = *cb_[(size_t) stage(s).c0];
            ck(cudaSetDevice(b.dev), "set");
            from[s] = busy_->when(s, b.slots[(size_t) w.slot].ev0), to[s] = busy_->when(s, b.slots[(size_t) w.slot].ev1);
        }
        busy_->log.stage[0].windows.push_back({from[0], to[0]});
        // (the second stage's graph may start at once, and waits inside for the first's rows)
        busy_->log.stage[1].windows.push_back({std::max(from[1], to[0]), to[1]});
    }
#endif
    const char* name = w.kind == SW_VERIFY ? "window" : w.kind == SW_STEP ? "step" : "verify_rows";
#if FNX_DS41
    window_errors(err, name, &w);   // (before this ticket counts as finished, and before its slot is the one that is read)
#endif
    sched_->finished(w.id);
    w.finished = true;
    out_slot_ = w.slot;
    stage_select(w.slot);
#if !FNX_DS41
    if (const char* e = window_error(err, false)) throw std::runtime_error(std::string(name) + ": " + e);
#endif
    const int T = (int) w.tokens.size();
    std::vector<int> out((size_t) T);
    for (int t = 0; t < T; ++t) {
        int best = -1;
        for (int c = 0; c < NCARD; ++c)
            if (card_head(c) && (best < 0 || H.bv[(size_t) c * H.pitch + t] > H.bv[(size_t) best * H.pitch + t])) best = c;
        out[(size_t) t] = H.bi[(size_t) best * H.pitch + t];
    }
    w.out = out;
    last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w.t0).count();
    last_embed_ms = w.embed_ms;
    last_gpu_ms = gpu_ms;
    last_launch_ms = w.launch_ms;
#if FNX_DS41
    ds41::pool_route_log(*m_.ds41_rt, T, admission_prefill_);
    ds41::adapt_settled(*m_.ds41_rt, w.slot);
#endif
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
#if FNX_DS41
        if (timed) {
            const auto settle_end = Timing::Clock::now();
            verify_timing_->add_staged(w.id == sync_rows_ ? Timing::Path::sync : Timing::Path::grouped, T,
                {w.verify_submit_us, Timing::us(w.verify_submitted, settle_begin),
                 Timing::us(settle_begin, settle_end), Timing::us(later_begin, completion_begin),
                 Timing::us(completion_begin, completion_end), w.capture_ms * 1000},
                last_card_ms, stages());
        }
#endif
    }
    return out;
}

#if FNX_DS41
void Engine::busy_start() {
    if (!busy_) return;
    auto& B = *busy_;
    const auto& plan = m_.ds41_rt->plan;
    B.log = {};
    if (plan.draft.enabled()) B.log.draft_stage = stage_of(plan.draft.owner);
    for (int s = 0; s < 2; ++s) {
        const CardBuf& b = *cb_[(size_t) stage(s).c0];
        ck(cudaSetDevice(b.dev), "set");
        ck(cudaEventRecord(B.mark[s], b.st), "busy mark");
        ck(cudaEventSynchronize(B.mark[s]), "busy mark");
        B.at[s] = B.now();
    }
    B.began = ds41::pool_busy(*m_.ds41_rt);
    B.from = B.now();
}
std::string Engine::busy_report() {
    if (!busy_) return {};
    auto& B = *busy_;
    const double to = B.now();
    const auto counts = ds41::pool_busy(*m_.ds41_rt);
    for (int s = 0; s < 2; ++s) B.log.stage[s].window_wait = double(counts.polled_ns[s] - B.began.polled_ns[s]) / 1e6;
    B.log.pool_ms = counts.pool_ms - B.began.pool_ms;
    return B.log.text(B.from, to);
}
#endif

void Engine::stage_drain() {
    if (!sched_) return;
#if FNX_DS41
    for (auto& q : queues_) q->drain();
#endif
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
#if FNX_DS41
    fault_check();
#endif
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
    if (rec_on()) rec_line("K " + rec_ints(keep));
}

#else   // a model whose engine runs one stage: never reached (pipe.hpp refuses FNX_STAGES)

[[noreturn]] static void no_stages() { throw std::logic_error("pipeline stages: this model's engine runs one stage"); }
void Engine::stages_init() {}
void Engine::stage_select(int) {}
Engine::StageWin& Engine::stage_launch(StageKind, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&) { no_stages(); }
void Engine::stage_part(StageWin&, int) { no_stages(); }
void Engine::start_next() {}
std::vector<int> Engine::stage_finish(StageWin&) { no_stages(); }
void Engine::stage_drain() {}
void Engine::stage_commit(StageWin&, const std::vector<int>&) { no_stages(); }
Engine::StageWin& Engine::stage_win(Ticket) { no_stages(); }

#endif

}  // namespace fnx
