// sFNX batched decoding with drafts (FNX_BATCH_DRAFTS): the decoding lanes share windows (Engine::verify_rows), each
// lane's rows its next token and its drafts (n-gram lookups from its context, the draft layer's chain), accepted and cut
// back lane by lane as Session::generate does alone; the rows shared out where they are expected to pay (batch_plan.hpp).
#pragma once

#include <chrono>
#include <functional>
#include <random>
#include <vector>

#include "batch_plan.hpp"
#include "draft_extra.hpp"
#include "lookup_choice.hpp"
#include "session.hpp"

namespace fnx {

// a lane decoding in batched windows
struct BatchLane {
    int lane = -1;
    Sampling s;
    std::mt19937_64 rng;
    std::vector<int> ctx;      // every token so far; the last is the next window's first row (not in the engine yet)
    std::vector<int> drafts;   // the next window's rows after its first
    std::vector<Dist> qs;      // per draft, the distribution it was drawn from; empty: a fixed draft (a lookup, an argmax)
    bool block = false;        // ds41 WP11b: a deterministic block proposal
    bool chain = false;        // the drafts are a draft-layer chain (else lookups)
    int chains = 0;            // chains drafted so far (every 4th explores one draft further where that is free)
    // with no drafts planned, the draft layer's first draft for the next window and its distribution, not verified but
    // scored against that window's first row (its chance to stand), so a lane at no drafts stays measured
    int shadow = -1;
    Dist shadow_q;
    // per draft position, decayed: how often a draft got there and how often it stood, for chains and for lookups
    std::vector<double> tried, stood, lk_tried, lk_stood;
    LookupIndex index;            // FNX_LOOKUP_AGREE, FNX_LOOKUP_SUPPORT: where its text has the same words
    LookupOdds odds;              // ... and what became of the lookups by how well they matched
    LookupOdds::Pick pick;        // ... and of which kind the drafts of its next window are
    ExtraOdds under;              // FNX_DRAFT_EXTRA: how its block's words under the cut turned out
    ExtraProbe probe;             // ... and the one that its next window tells of
    int extra = -1;               // ... and which of its drafts is one more than planned
    std::pair<ExtraStats::By, bool> extra_by{ExtraStats::left_out, false};   // ... what decided it, and whether late in the reply
    size_t begun = 0;             // so long was the text as the reply began
    long offered = 0, accepted = 0;   // drafts over its reply
    // a lab's (given_replies.hpp): the reply's words, given beforehand, the first of them at ctx[given_from]; null: the engine's own. Whoever starts the lane sets them
    const std::vector<int>* given = nullptr;
    size_t given_from = 0;
    // a reply from its next window on: ctx the conversation so far, the next row's token last; no drafts yet
    void start(int lane, const Sampling& s, const std::mt19937_64& rng, std::vector<int> ctx);
    int rows() const { return 1 + (int) drafts.size(); }
    void cut(int rows);   // its drafts cut to rows - 1 (at least its first row stays)
};

class BatchDecoder {
public:
    // K: the draft layer's chain length at most; lookup_k: lookup drafts at most (0: none); eos: tokens that end a reply
    BatchDecoder(Engine& e, int K, int lookup_k, std::vector<int> eos, BatchDrafts mode);
    // the lanes' drafts cut until the window holds at most MAXT rows, from the lane with the most
    static void fit(const std::vector<BatchLane*>& lanes);
    // With output clipping enabled, apply each active lane's remaining output before sharing the rows.
    // The caller leaves out lanes that have reached their budget, ended or been cancelled.
    void fit(const std::vector<BatchLane*>& lanes, const std::vector<int>& remaining) const;
    bool clips_output(const Sampling& s) const { return clip_output_ && s.temperature <= 0.f; }
    struct Emitted {
        int n = 0;          // tokens emitted
        bool eos = false;   // the last ended the reply
    };
    // one window over the lanes (distinct, each with its rows as they stand): each emits (emit(i, token)) its accepted
    // drafts' successors in order, up to limit[i] tokens or an end-of-reply; the engine keeps every emitted token but each
    // lane's last. Then each lane still going (neither at an end-of-reply nor at its limit) drafts for its next window.
    // The engine's current lane is left as it was
    std::vector<Emitted> window(const std::vector<BatchLane*>& lanes, const std::vector<int>& limit, const std::function<void(int, int)>& emit);
    // a lane just started whose first window its caller ran and committed (rows, all of the prompt, from position p0): the
    // draft layer reads those rows, its draft for the token after ctx's last going in the lane's first batched window
    void open(BatchLane& L, const std::vector<int>& rows, int p0);
    // the same rows of a reply that ended with `next`, its first token: no draft is wanted, but the lane's next turn goes on
    // from them, in the draft layer too
    void read(int lane, const std::vector<int>& rows, int p0, int next);
    // ---- pipeline stages (ds41 WP5): window() in two halves, a window launched (Engine::launch_rows) and later settled
    // (finish, then as window(): the tokens accepted and emitted, the commit, the drafts for the lanes' next window), so
    // lane groups interleave: launch(A), launch(B); settle(A), launch(A'); settle(B), launch(B'); ... With pipeline stages
    // (FNX_STAGES) one group's window runs on a later stage while the next group's runs on the stage before. A lane is in
    // one pending window at a time; the engine takes stage_slots() of them at once
    struct Pending {
        std::vector<BatchLane*> lanes;
        std::vector<int> ids, counts, rows, r0;
        Engine::Ticket t = 0;
        std::chrono::steady_clock::time_point t0;
    };
    // An empty remaining vector leaves the launch's output budget unknown until settle.
    Pending launch(const std::vector<BatchLane*>& lanes, const std::vector<int>& remaining = {});
    // beside: the other group's window that is on its way meanwhile, for FNX_DRAFT_EXTRA; left out where this one's lanes begin no other behind it, or a prompt waits
    std::vector<Emitted> settle(Pending& p, const std::vector<int>& limit, const std::function<void(int, int)>& emit, const Beside& beside = {});
    // ---- end pipeline stages
    // A lane whose prompt has been read joins: BatchLane::start. first: so many tokens are to come and none is made yet (FNX_DS41_DRAFT_FIRST); its first window
    // has drafts then as every other. A block source has the rows it drafts from, and the prompt's last token, the lane's next row, is known. (The draft layer's
    // chain starts from a window's residuals: nothing for it here.) 0: a window of its own has made the first token.
    void join(BatchLane& lane, int id, const Sampling& s, const std::mt19937_64& rng, std::vector<int> ctx, int first = 0);
    // the last window's wall time, its verify_rows' share and its drafting's (the draft layer's calls for the next window)
    double last_ms = 0.0, last_verify_ms = 0.0, last_draft_ms = 0.0;
    int last_rows = 0, last_calls = 0;
    ExtraStats extra;   // FNX_DRAFT_EXTRA: its rows so far

private:
    Engine& e_;
    int K_, LK_;
    std::vector<int> eos_;
    BatchDrafts mode_;
    bool pen_drafts_, samp_drafts_;   // FNX_DRAFT_PEN, FNX_DRAFT_SAMPLE as Session::generate reads them
    LookupRules rules_;
    bool extra_ = false;              // FNX_DRAFT_EXTRA
    Beside beside_;                   // settle()'s, while its lanes draft
    bool clip_output_ = false;
    RowCost cost_;
    double capture_ms_ = 10.0;   // a window graph's capture, decayed from the engine's last_capture_ms
    double horizon_ = 4.0;       // FNX_BATCH_HORIZON: the windows a new layout is expected to serve (its capture shared)
    int fixed_ = -1;   // FNX_BATCH_FIXED: drafts a lane, -1: the plan's
    bool trace_ = false;   // FNX_BATCH_TRACE: each window's offers and plan to stderr
    static constexpr int SWITCH_AFTER = 3;   // windows a capture-blocked plan must persist before it is taken
    std::vector<int> blocked_;               // the plan the capture's charge last blocked
    int blocked_streak_ = 0;
    bool is_eos(int t) const;
    void clip_to_output(const std::vector<BatchLane*>& lanes, const std::vector<int>& remaining) const;
    void prepare(const std::vector<BatchLane*>& lanes, const std::vector<int>* limit, Pending& p) const;
    std::vector<Emitted> settle_rows(const Pending& pw, const std::vector<int>& o, const std::vector<int>& limit,
                                     const std::function<void(int, int)>& emit, const std::function<void(const std::vector<int>&)>& commit);
    // the lanes' first drafts and chains, every lane still drafting in one call (Engine::draft_lanes): draft_next's last part
    void draft_together(const std::vector<BatchLane*>& lanes, const std::vector<int>& going, const std::vector<int>& r0, const std::vector<std::vector<int>>& got,
                        const std::vector<std::vector<int>>& look, const std::vector<int>& chain_room, const std::vector<int>& plan);
    // one draft from the draft layer for lane L's next token after pen_seq (the penalty window before it), q its
    // distribution when the draft is drawn from it
    int draft_one(BatchLane& L, int T, bool from_main, int src_row, const std::vector<int>& toks, int pos0, const std::vector<int>& pen_seq,
                  Dist& q);
    void draft_next(const std::vector<BatchLane*>& lanes, const std::vector<int>& going, const std::vector<int>& r0,
                    const std::vector<std::vector<int>>& got, const std::vector<int>& limit);
    // FNX_DRAFT_EXTRA (draft_extra.hpp): perhaps one draft more than planned, and each lane's word to watch. offers, use_block, plan: draft_next's
    void draft_extra(const std::vector<BatchLane*>& lanes, const std::vector<int>& going, const std::vector<BlockDraft>& blocks, const std::vector<int>& row_room, float cut, std::vector<RowOffer>& offers,
                     std::vector<bool>& use_block, std::vector<int>& plan);
    // what the window's rows b .. b + k - 1 say of the word that lane L watched; a: how many of its words were given out. pick: row j's own choice of a greedy lane, dist: row j's distribution of one that draws
    void settle_probe(BatchLane& L, const int* rows, int k, int a, const std::function<int(int)>& pick, const std::function<Dist(int)>& dist);
};

}  // namespace fnx
