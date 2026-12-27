// fnx engine: runs windows of up to MAXT token rows through the model on all the cards (NCARD) at once.
#pragma once
#include "batch_drafts.hpp"
#include "block_source.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels.hpp"
#include "model.hpp"
#include "pipe.hpp"
#include "pipe_sched.hpp"
#if FNX_DS41
#include "ds41_visits.hpp"
#endif

namespace fnx {

// the engine has no room for what a call asks (K/V pool pages, the context): thrown before the call changes anything,
// so the engine holds what it held before it (in a prompt read, the rows read so far) and can go on with other work.
// Every other exception from the engine leaves its state unknown
struct Refused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct CardBuf;
#if FNX_DS41
namespace ds41 {
struct PoolPhaseSnapshot;
struct RouteSnapshot;
struct VerifyTiming;
class Bulk;
struct BusyClock;
}
#endif
struct CardPool;
struct RowTable;    // row_table.hpp

BatchDrafts batch_drafts();   // FNX_BATCH_DRAFTS (batch_drafts.hpp), read once
#if FNX_NANO
void nano_stage_report();   // FNX_NANO_STAGES=1: the last window's time by stage (nano_engine.cu)
struct NanoTier;            // ds41 WP6: the CPU expert tier (src/nano_tier.hpp)
#endif
struct PipeRemote;          // ds41 WP5b: the channel between two processes' stages (pipe_remote.hpp)
class PassWatch;            // a prompt's read under watch (pass_watch.hpp)
struct PfChunk;             // a chunk of a prompt pass (prompt_passes.hpp)
// FNX_RING_F32: decode's sums between cards as fp32 (true) or fp16 pairs; fp16 pairs by default.
// Read at each call (an Engine reads it when it is made; the lab's identity records reads it too); not 0 or 1 throws
bool ring_f32();
// FNX_RING_DIRECT=1 (0, the default): a window's sums go straight to the cards that need them, not around the ring
// (sum_direct.hpp). Read at each call like ring_f32
bool ring_direct();
// FNX_HC_SHARE=R: windows of R rows or more share the first half of their hyper-connection reads between the cards
// (hc_share.hpp); 0, the default: every card makes the whole read. Read once
int hc_share_rows();
// FNX_ROPE_SCALE=S: YaRN over the trained length, so the context can reach trained x S; 0 when it is not set or 1.
// Read at each call like ring_f32 (the Engine and the lab's identity record); anything else not above 1 throws
double rope_scale();

class Engine {
public:
    // lanes: how many add_lane() blocks the K/V pool has room for on top of max_ctx positions
    explicit Engine(Model& m, int max_ctx = 4096, int lanes = 1);
    ~Engine();
    // tokens at positions pos()..pos()+T-1; returns the greedy next token after each row; advances pos()
    std::vector<int> window(const std::vector<int>& tokens);
    // the same without advancing: a speculative window (the last token, then drafts). commit(n) keeps its first n rows
    // (1 <= n <= T): the state is cut back to after row n - 1, pos() advances by n. Every verify needs its commit.
    std::vector<int> verify(const std::vector<int>& tokens);
    // the n-gram rows verify(tokens) will read, read ahead into the cache (FNX_NGRAM=disk: decode's next window as its
    // tokens become known, while the draft layer runs); nothing in RAM mode or for the 27B
    void ngram_prefetch(const std::vector<int>& tokens) const;
    bool ngram_reads_ahead() const;   // ngram_prefetch reads anything: PleRows::reads_ahead, Flash-Next
    void commit(int n);
    // verify in two halves, for a lane alone on two pipeline stages: verify_launch starts the window on the first stage,
    // verify_finish runs it through the later ones and returns what verify does. Between them the draft layer may run
    // (draft), and ahead(tokens) may start the lane's next window behind it, on a guess: that every row of the window
    // stands and tokens follow them. commit(n, true) then keeps that window, launched already (verify_finish is next for
    // it); it needs n to be every row. commit(n) drops it: the later stages never see it, and the lane goes back to after row
    // n - 1. ahead gives false, and launches nothing, when there is no room for it (a slot, the context, free pages).
    // can_ahead: this engine runs such windows (two stages and two slots); else verify_launch only keeps the tokens
    void verify_launch(const std::vector<int>& tokens);
    bool ahead(const std::vector<int>& tokens);
    bool ahead_fits(int T) const;   // room for ahead(T tokens) now, no page taken from the experts or another lane for it
    std::vector<int> verify_finish();
    void commit(int n, bool keep_ahead);
    bool can_ahead() const;
    // the last window's head logits, T rows of the whole vocabulary (the cards' slices put together)
    std::vector<float> last_logits(int T) const;
    // the sampler's penalties for top_tokens(): per row, each penalized token once with its count in the row's window
    struct Penalties {
        struct Row {
            float repeat = 1.f, freq = 0.f, present = 0.f;
            std::vector<std::pair<int, int>> counts;   // each penalized token once, with its count in the window
            bool operator==(const Row& o) const { return repeat == o.repeat && freq == o.freq && present == o.present && counts == o.counts; }
        };
        std::vector<Row> rows;   // empty: none
        bool operator==(const Penalties& o) const { return rows == o.rows; }
    };
    static constexpr int PEN_CAP = 4096;   // penalized tokens per row, at most
    // after a verify of T rows: each row's TOPK_N highest logits over the whole vocabulary with the row's penalties
    // applied, as (logit, token), logit descending and token ascending on ties. Changes the head's logits in place
    std::vector<std::vector<std::pair<float, int>>> top_tokens(int T, const Penalties& pen);
#if FNX_DS41
    // FNX_DS41_WIN_GLUE=1, right behind launch_rows: top_tokens(its rows, pen) is what will be asked once window t is finished. The last stage's cards make it behind the window, and finish(t)
    // waits for both. top_tokens then has it, for the very same question; another one is refused, as the penalties are in the logits already. false: not here, ask as ever
    bool top_ahead(unsigned t, const Penalties& pen);
#endif
    // prompt rows through the batched path (prefill.cu, chunks of PF_C): the state a run of windows over them leaves (no
    // logits); the caller puts the prompt's last token through a window for its next token. With the draft layer
    // attached it reads the rows too, each paired with the token after it (`after`: the one after the last row)
    void prefill(const std::vector<int>& tokens, int after = -1);
    std::function<void(int)> on_prefill_chunk;   // after a pass of prefill(), once for each of its chunks: the rows that the lane holds of what is read
    // whether the next on_prefill_chunk calls will run windows (other lanes decoding): with two processes the pass they
    // follow is then told to the last stage after them, so neither stage waits out the other's pass (null: they will not)
    std::function<bool()> prefill_windows;
    // images. Token ids at or above IMAGE_TOK are image cells: the caller gives each picture's cells ids made from its
    // hash, so a prefix match tells pictures apart. The PLE n-grams read them as the model's image token
    static constexpr int IMAGE_TOK = 1 << 30;
    struct Image {
        int cell = 0, n = 0, nx = 0, ny = 0;   // its first cell; its n = nx * ny cells, a row of the grid after another
        const float* rows = nullptr;           // the encoder's n rows of N floats, while a read needs them
    };
    // the current lane's sequence's images, in order: their cells' embedding rows for reading, and the rotary positions
    // of the whole context (text t = h = w = p; an image's cell (x, y) t = p, h = p + y, w = p + x; the text after it
    // from p + max(nx, ny)). Empty: a cell's position is the cell
    void set_images(const std::vector<Image>& images);
#if FNX_DS41
    bool lane_has_images(int i) const { return !lanes_.at(size_t(i)).images.empty(); }
#endif
    struct Pf;       // per-card buffers of the batched path
    struct PfRing;   // its chunk sums on the copy engines

    // the draft layer: its buffers and K/V on every card. Make the Mtp before this Engine: the Engine sizes its arena
    // from the VRAM left after the draft layer's weights are already on the cards
    void mtp_attach(const Mtp& mtp);
    // one draft-layer window: T rows of a source residual (from_main: rows src_row.. of the last verify window's final
    // residuals; else the draft layer's own row src_row from the window before), paired with tokens (the token after
    // each row), at cells pos0 .. pos0 + T - 1. Returns the draft for the token after the last row's: the draft head's
    // argmax, after pen's penalties when given (the sampler's for that token: the draft it will judge). With cands, also
    // the draft head's TOPK_N highest (penalized) logits for that token into last_draft_cands as top_tokens() gives them
    int draft(int T, bool from_main, int src_row, const std::vector<int>& tokens, int pos0, const Penalties::Row* pen = nullptr,
              bool cands = false);
    // ds41 WP11b: one block pass for several conversations; deterministic proposals.
    // next: start_next() as soon as the draft is queued, if the source can (BlockSource::behind); the caller's own start_next() behind it finds nothing left then.
    std::vector<BlockDraft> draft_block(const std::vector<int>& lanes, const std::vector<int>& anchors, bool next = false);
    // What such a draft starts from: each lane's last position and the token behind it, for lanes that have one and hold all of their prompt.
    std::vector<BlockRequest> block_requests(const std::vector<int>& lanes, const std::vector<int>& anchors) const {
        if (lanes.empty() || lanes.size() != anchors.size()) throw std::runtime_error("draft_block: lanes and anchors differ");
        std::vector<BlockRequest> out;
        for (size_t i = 0; i < lanes.size(); ++i) {
            if (lanes[i] < 0 || lanes[i] >= (int) lanes_.size()) throw std::runtime_error("draft_block: invalid lane");
#if FNX_DS41
            refuse_half_read(lanes[i], "draft_block");
#endif
            const int p = lane_pos(lanes[i]);
            if (p < 1) throw std::runtime_error("draft_block: lane has no seeded position");
            out.push_back({lanes[i], p - 1, anchors[i]});
        }
        return out;
    }
    std::vector<std::pair<float, int>> last_draft_cands;
    // the same for several lanes in one draft-layer window (FNX_DRAFT_LANES=1, Flash-Next's engine): each lane's rows as
    // draft()'s, src its first source row in the last batched window (from_main) or in the last call, whose rows are its
    // asks' one after another. A draft an ask, its candidates with cands: what draft() gives the lane alone
    struct DraftAsk {
        int lane = 0, src = 0, pos0 = 0;
        std::vector<int> tokens;
        bool pen = false;
        Penalties::Row row;
    };
    struct Drafted {
        int tok = 0;
        std::vector<std::pair<float, int>> cands;
    };
    std::vector<Drafted> draft_lanes(const std::vector<DraftAsk>& asks, bool from_main, bool cands);
    static bool drafts_lanes();
    double last_draft_ms = 0.0;       // wall time of the last draft()
    double last_draft_gpu_ms = 0.0;   // its graph's GPU time (the slowest card)
    // lanes: sequences held on the engine at once. Lane 0 exists from the start; add_lane() makes another, its
    // recurrent states, histories and rings taken from the K/V pool (~26 pages, ~5k positions of capacity). Every
    // single-sequence call (window, verify, commit, prefill, draft, the states, reset, pos, history) acts on the
    // current lane; use_lane() switches without copying
    int add_lane();
    int lane_block_pages() const;   // the pool pages add_lane() takes
    // every window graph captured now (windows of 1..MAXT rows, the draft layer's, batched windows over 1..lanes()),
    // the prompt path's buffers and every lane's rotary table:
    // their memory taken at start, not when a request first needs one. Every lane is left empty
    void warm_graphs();
    std::vector<long> free_vram_mib() const;   // per card
    // with FNX_ROUTE_COUNT=1: how often each expert was picked, [decode | prompt][NL][NEXP] (empty when off)
    std::vector<unsigned> route_counts() const;
    // FNX_PREFETCH_PROBE: distinct experts picked, guessed by the layer before's router, both, and layer-windows
    std::vector<unsigned long long> probe_counts() const;
    // with FNX_ROUTE_TRACE=M: decode's picks in order, layer << 16 | expert (a window's layers run 0 .. NL - 1)
    std::vector<unsigned> route_trace(size_t from = 0) const;   // the picks from index `from` on
#if FNX_NANO || FNX_DS41
    // ds41 WP6: with the CPU expert tier (FNX_CPU_POOL=1) its line: hit rate, calls to the pool, the CPU-exposed time a
    // window by block, admission's swaps, since the last call (since_last) or the engine's start; "" when the tier is off
    std::string tier_line(bool since_last = true);
#endif
#if FNX_DS41
    std::array<uint64_t, 3> experts_moved() const;   // ds41::adapt_moves
#endif
    // The current lane's prompt read was to go as far as this and was stopped on the way; 0: the lane is whole, as it always is for every model but
    // DeepSeek. A bulk read of its leaves out what the last tokens do not need of the early ones (FNX_DS41_BULK_SKIP): stopped short by bulk_go_on, the
    // lane is good for one thing, reading on to there or further. LANE_LOST: a bulk read of it failed half way (ds41_bulk_lane.hpp), and no read goes that
    // far: load_state() and reset() make it a lane again.
    static constexpr int LANE_LOST = std::numeric_limits<int>::max();
    int read_to() const {
        const int end = lanes_[(size_t) cur_].read_to;
        return pos_ < end ? end : 0;
    }
    bool lane_lost(int lane) const { return lanes_[(size_t) lane].read_to == LANE_LOST; }
    // `what` is for a lane whose next tokens are not on their way through the stages (FNX_DS41_READ_LINE): the cards write into this one's rows and pages meanwhile
    void refuse_in_line([[maybe_unused]] const char* what) const {
#if FNX_DS41
        for (const auto& [id, l] : in_line_)
            if (l.lane == cur_) throw std::logic_error(std::string(what) + ": lane " + std::to_string(cur_) + "'s prompt is on its way");
#endif
    }
#if FNX_DS41
    // DS41 paired server only. After the prompt's first stage has been queued,
    // optionally launch disjoint decoder rows. Drain them in on_prefill_chunk.
    std::function<void(int)> on_prefill_submitted;
    bool can_pair_prompt() const;   // two whole 32-row windows before the next progress callback
    // rows to read before it: that pair, or all that is left (FNX_DS41_BULK_ROWS); 0: neither
    int prompt_segment(size_t left) const;
    // read_to() for any lane. A half-read one may be read on or parked, mark and all; who would take it for whole (a window, a checkpoint, a copy to
    // go on from) asks here first.
    bool half_read(int lane) const { return lanes_[(size_t) lane].read_to > lane_pos(lane); }
    void refuse_half_read(int lane, const char* what) const {
        if (!half_read(lane)) return;
        const int to = lanes_[(size_t) lane].read_to;
        const std::string of = std::string(what) + ": lane " + std::to_string(lane);
        if (lane_lost(lane)) throw std::logic_error(of + " lost its state when a read of it failed; it has to go back to a checkpoint, or begin anew");
        throw std::logic_error(of + "'s prompt read was stopped at " + std::to_string(lane_pos(lane)) + " of " + std::to_string(to) +
                               " tokens; it is good for reading on and nothing else");
    }
    // The same for a window about to go over the lane. One is let through half read: the lane whose next prompt rows prefill() itself is launching just then. Not a
    // window of its callbacks, over whichever lane, and never one over a lane that is lost.
    void refuse_window(int lane, const char* what) const {
        if (in_dump_) throw std::logic_error(std::string(what) + ": from Engine::dump's hook, in the middle of another window's launch");
        if (lane != reading_ || lane_lost(lane)) refuse_half_read(lane, what);
    }
    // A bulk read asks this before each chunk after its first (null: always yes). At a no, prefill() returns with what was started
    // read and committed: pos() says how far.
    std::function<bool()> bulk_go_on;
    bool bulk_resume = false;   // use bulk for text spans of this stopped picture read, with its window callback still installed
    int bulk_most = 0;   // rows of a chunk at most in the bulk reads to come; 0: as FNX_DS41_BULK_ROWS says
    std::function<void(int)> bulk_through;   // ds41_bulk.hpp: how many rows of a bulk read are through, a chunk at a time; pos() stays where it was till the end
    std::function<bool()> bulk_beside;   // ds41_bulk.hpp: other lanes' windows while one reads; false: none just now. Null: nothing runs beside it
    bool bulk_reading() const;   // right now (asked by what runs beside the read)
    // FNX_DS41_READ_LINE (ds41_visits.hpp): prompts of several lanes, one behind the other on their way through the stages. line_post: the current lane's next tokens,
    // text in one piece of line_least() to line_most(). It takes their pages, all of them or none (Refused), and returns their number. From then on the lane is lost to
    // everybody (LANE_LOST), until line_book() has put the tokens into its history or line_drop() has taken the piece back, which it does for one that has not begun.
    // All of them, but line_poke(), on the engine's thread, and without a window in flight where a lane changes. Windows of other lanes may run in between, and other
    // lanes be loaded, saved and emptied.
    const ds41::ReadLine& read_line() const { return read_line_; }
    int line_least() const;
    int line_most() const;
    long line_post(const std::vector<int>& tokens, std::function<bool()> unwanted = {});   // unwanted: ds41::VisitLine::Piece
    bool line_drop(long id);
    void line_book(long id);   // it is through; its lane is the current one then
    ds41::LineLook line_look() const;            // how all of them stand, in one look
    void line_wait(uint64_t seen, double ms);    // until something is new since the look that said `seen`, ms at most
    void line_poke();                            // there is something else to look at: from any thread
    void line_hold(bool on);                     // while on, the prompts in line hold back: for a window that is due, which has the cards and the CPU to itself
    bool reads_in_bulk() const;
    int bulk_beside_from() const;   // FNX_DS41_BULK_BESIDE_FROM
    // For the lab. The FNX_DS41_BULK_* settings again, for the reads to come (not the rows and the chunks at once: they have their room); and
    // FNX_DS41_ADAPT's experts held where they are, so that reads made one after another find the same ones in VRAM.
    void bulk_settings();
    void hold_experts(bool on);
    // Reads the prompt twice on an empty current lane, in windows and in bulk, and says how far the lane's state is apart, layer by layer.
    // worst: the largest difference of all; that of rows that have nothing to do with each other is 1.4.
    std::string bulk_compare(const std::vector<int>& prompt, double* worst = nullptr);
    std::string park_compare(const std::vector<int>& prompt, bool* same);   // the prompt's lane parked and brought back against itself, bit for bit
    // All that a later row can see of the current lane, on every card and the drafter's too, as one number: two reads of a prompt that give the same number
    // left the same bits. No window in flight.
    uint64_t lane_bits() const;
    // FNX_DS41_BUSY=1: what the stages' cards and the CPU pool did since busy_start(), as a line (ds41_busy.hpp); without it, nothing. Both with
    // no window in flight and no prompt being read.
    void busy_start();
    std::string busy_report();
    // Lab callers sample only after all expert-counter writers have completed.
    ds41::PoolPhaseSnapshot pool_phase_snapshot() const;
    ds41::RouteSnapshot frozen_routes() const;
    void trace_verify(ds41::VerifyTiming* timing) { verify_timing_ = timing; }
#endif
    void use_lane(int i);
    // The same for somebody else than whoever had the lane last, or to take away what it holds. THE ONE PLACE WHERE THE SERVER'S SESSIONS HAND A LANE OVER: the last of two processes is through by then with all
    // that was read in it, however that read ended here. One that never gets through is an error, after FNX_PIPE_REPLY_S. (reset() and the rest ask nobody: a program that calls them itself, as fnx_run does, has
    // them carried out there in their order)
    void take_lane(int i);
    bool lane_through(int i) const;   // whether it is by now (in one process: always)
    int lane() const { return cur_; }
    int lanes() const { return (int) lanes_.size(); }
    // pages a lane can still take: the free ones, and with FNX_ARENA the ones the experts' slots can still lend
    int free_pages() const { return (int) free_pages_.size() + (arena_cap_ - arena_w_); }
    // when set: called when lane `lane` needs `pages` more pages than the pool has free (after any arena lend), before
    // the call is refused, to free them by parking other lanes (it may switch lanes, but must leave the current lane
    // current, its state untouched). Not called again from inside itself, nor while a window is uncommitted (lanes
    // cannot switch then)
    std::function<void(int lane, int pages)> on_pool_short;
    // FNX_ARENA: the K/V pool's top (pages [0, w) are K/V); slots go back to the experts once the pages at the top are
    // free and no lend came in the last hold_s seconds (the top falls to the highest page in use); the slots each card
    // lends now, then (two processes) 1 while the last stage's may be lending: arena_reclaim asks it too
    int arena_pages() const { return arena_w_; }
    void arena_reclaim(double hold_s = 30.0);
    void arena_churn();   // FNX_ARENA_CHURN=1: a lend and a give-back before every window (a test)
    std::vector<int> arena_lent() const;
    int lane_pos(int i) const { return i == cur_ ? pos_ : lanes_[(size_t) i].pos; }
    int lane_pages(int i) const { return (int) lanes_[(size_t) i].pages.size(); }   // its K/V pages (not its block)
    // one window over several lanes (distinct, at most MAXT, one token each): the greedy next token per row, and each
    // lane keeps its row. The rows' logits stay for top_tokens(). The draft layer does not read these rows (its cells
    // for them stay unwritten). Needs the current lane committed
    std::vector<int> step(const std::vector<int>& lanes, const std::vector<int>& tokens);
    // one window over several lanes with rows of their own: lanes[i] (distinct) puts counts[i] rows in, its next token
    // then its drafts, after the rows of lanes[0 .. i - 1]; tokens: every row's, in that order (at most MAXT in all).
    // Returns the greedy next token after each row; the rows' logits stay for top_tokens(). Each lane's states then stand
    // after all its rows, and commit_rows(keep) keeps lane i's first keep[i] (1 .. counts[i]) as commit() does; every
    // verify_rows needs its commit_rows. The draft layer reads none of the rows (draft() after the commit: from_main,
    // from the lane's first row). Needs the current lane committed
    std::vector<int> verify_rows(const std::vector<int>& lanes, const std::vector<int>& counts, const std::vector<int>& tokens);
    void commit_rows(const std::vector<int>& keep);
    // ---- pipeline stages (pipe.hpp, FNX_STAGES; ds41 WP5): a batched window launched and finished apart.
    // launch_rows puts its rows in as verify_rows does and starts it on the first stage; finish(t) runs it through the
    // later stages (after what the host put on them since: the draft layer's calls for the window finished before) and
    // returns each row's greedy token, the rows' logits and head read then staying for top_tokens() and draft() until
    // the next finish; commit_rows(t, keep) as commit_rows(keep). Windows of distinct lanes may be in flight together,
    // up to stage_slots() (FNX_STAGE_SLOTS), each finished and committed before its lanes go in another: one lane
    // group's window runs on a later stage while the next group's runs on the stage before. Without stages launch_rows
    // runs the whole window (verify_rows) and finish hands its tokens back: one at a time. While a window is in flight
    // the engine takes no verify, step, prefill, reset, saved state or warm_graphs; use_lane, top_tokens and draft (for
    // the window finished last, before its slot goes to another launch) are fine
    using Ticket = unsigned;
    Ticket launch_rows(const std::vector<int>& lanes, const std::vector<int>& counts, const std::vector<int>& tokens);
    std::vector<int> finish(Ticket t);
    void commit_rows(Ticket t, const std::vector<int>& keep);
    // FNX_DS41_NEXT_FIRST=1, after a window's commit and its lanes' drafts: the other group's window gets its part on the later stages now. Without, it
    // waits there until finish() asks for it, 3 to 4 ms on: the next window's launch and the choice of experts to move come in between.
    // held: the caller has the last stage's lock (bulk_gate), for that window's part too
    void start_next(bool held = false);
    int in_flight() const;   // windows launched and not yet committed
    // ---- ds41 WP5b: the last stage's process (tools/sfnx_stage.cpp) as it carries out the first's calls: the next
    // window's hand-off number (its window must be the one the first numbered so), and a prompt read in the first's
    // chunks (pass by pass, each chunk's rows) with each chunk's rows from the prompt link
    void pipe_expect(unsigned seq) { expect_seq_ = seq; }
    // the last of two processes, a prompt read over or stopped (PK_PAGES): the current lane keeps the pages up to its position's,
    // as in the first, where that is `pages`; another number here, and the two are out of step
    void pages_told(int pages);
    std::vector<int> pipe_ready() const { return {ready_pages_, lane_block_pages(), pf_c_, ready_own_}; }   // PK_READY's numbers
    void prefill_in(const std::vector<int>& tokens, int after, const std::vector<std::vector<int>>& passes);
    // ---- end ds41 WP5b
    // ---- end pipeline stages
    // the row counts of each verify_rows() graph held for these lanes in this order (one graph a row total): a window
    // with one of these layouts runs without a capture (last_capture_ms: the cost of one without)
    std::vector<std::vector<int>> held_layouts(const std::vector<int>& lanes) const;
    // FNX_GRAPH_BY_ROWS=1 (ds41: FNX_DS41_GRAPH_BY_ROWS): a window's graph serves every lane and every split of its rows between lanes: none costs a capture of its own
    bool graphs_by_rows() const { return graphs_by_rows_; }
    // and whether it serves a window of these lanes: Flash-Next's not with an image in one of them, whose rotary table is the lane's own and which no table of rows tells the graph
    bool graphs_by_rows(const std::vector<int>& lanes) const {
        bool words = true;
        for (const int i : lanes) words = words && lanes_[(size_t) i].images.empty();
        return graphs_by_rows_ && (FNX_DS41 || words);
    }
    const std::vector<int>& lane_history(int i) const { return i == cur_ ? history_ : lanes_[(size_t) i].history; }
    int pos() const { return pos_; }
    int max_ctx() const { return max_ctx_; }
    const std::vector<int>& history() const { return history_; }   // the tokens at positions 0 .. pos() - 1
    // back to an empty sequence: the recurrent states and histories zeroed (K/V, QSA keys and the draft layer's cells
    // are written again position by position before anything reads them)
    void reset();
    // a sequence's state in pageable host memory (copied through each card's page-locked stage halves: page-locked
    // memory costs every card VRAM): its tokens and, per card, the recurrent states, the conv and PLE
    // histories and the QSA raw-key rings (a checkpoint); with kv also its K/V rows, pooled QSA keys and the draft
    // layer's cells up to its length (a parked sequence)
    struct SeqState {
        std::vector<int> tokens;
        int read_to = 0;              // Engine::read_to() of the lane it was saved from
        std::vector<Image> images;    // its images (rows null)
        bool kv = false;
        std::vector<void*> host;      // per card
        std::vector<size_t> bytes;    // per card
        // ds41 WP5b: two processes (pipe.hpp FNX_LAYERS): the last stage's copy, kept there under this id until freed
        uint64_t remote_id = 0;
        size_t remote_bytes = 0;
        std::shared_ptr<PipeRemote> remote;
        size_t total() const;
        SeqState() = default;
        SeqState(const SeqState&) = delete;
        SeqState& operator=(const SeqState&) = delete;
        ~SeqState();
    };
    // later: with two processes, a checkpoint is back once this process has its half. The last stage saves its own in its turn, behind what it was told before and ahead
    // of what it is told next, so nothing on the lane can overtake it; a save that fails there ends the pair, as ever
    std::shared_ptr<SeqState> save_state(bool kv, bool later = false);
    void stop_remote();   // served process: acknowledge the last stage's stop before _Exit
    void check_pair() const;   // two processes: throws when their pair was stopped, or the last stage's is gone (for a caller with nothing to ask)
    void await_pair() const;   // ... and is back once the last stage's is through with everything it was told: an error if that takes longer than FNX_PIPE_REPLY_S
    // the engine at the state's end: a kv state replaces everything; a checkpoint needs the engine's own K/V to hold
    // the state's tokens already (its history must start with them)
    void load_state(const SeqState& s);
    // the pages load_state takes, ahead of it: for n_pos positions on the current lane. Refused where there are none, and the lane is as it was
    void take_pages(int n_pos) { ensure_pages(n_pos); }
    // and back, those past the lane's position, when that load does not come
    void give_pages_back() { trim_pages(); }
    // per-layer dumps, card 0's view (every copied value is the same on all cards):
    // name, layer, T rows of `n` floats. Called in the middle of a window's launch: a hook writes down what it gets, and launches nothing
    std::function<void(const std::string&, int, int, int, const std::vector<float>&)> dump;
    double last_ms = 0.0;        // wall time of the last window()
    double last_embed_ms = 0.0;  // its host embedding (token and PLE rows from the mapping)
    double last_gpu_ms = 0.0;    // its GPU time: the slowest card, from the inputs' upload to the results' download
    double last_card_ms[NCARD] = {};   // each card's (a card that starts first waits at the first ring sum for the others)
    double last_launch_ms = 0.0; // the host time of the last window's uploads and graph launches (verify, step, verify_rows)
    double last_capture_ms = 0.0;   // the last verify_rows()'s graph capture (0: its layout's graph was cached)
    // graph captures since the engine was made (a window or draft call whose size and lanes had no graph held): one
    // lane's windows (verify), batched windows (step, verify_rows), draft-layer windows, and their host time in all
    unsigned long long captures_solo = 0, captures_batched = 0, captures_draft = 0, graphs_dropped = 0;
#if FNX_DS41
    unsigned long long graphs_refused = 0, windows_plain = 0;   // recordings FNX_DS41_GRAPH_LIMIT let fail; windows run without a graph
    unsigned long long ring_restarts = 0;                       // how often the ring's tags began again (tags_room)
    struct VramLeft {
        std::vector<long> mib;          // free on each card
        unsigned long long taken = 0;   // buffers and graphs made so far, all cards together
    };
    VramLeft vram_left() const;         // (ds41_prefill_plan.hpp warm_then_measure)
#endif
    double captures_ms = 0.0;

private:
    int state_card(int c) const;
#if FNX_DS41
    bool admission_prefill_ = false;
    struct PromptPhase {   // prefill() is running
        Engine& e;
        const bool was = e.admission_prefill_;
        explicit PromptPhase(Engine& engine) : e(engine) { e.admission_prefill_ = true; }
        ~PromptPhase() { e.admission_prefill_ = was; }
    };
    int reading_ = -1;   // the lane whose prompt rows prefill() is launching, for as long as that takes
    struct PromptRows {
        Engine& e;
        explicit PromptRows(Engine& engine) : e(engine) { e.reading_ = e.cur_; }
        ~PromptRows() { e.reading_ = -1; }
    };
    ds41::VerifyTiming* verify_timing_ = nullptr;
#endif
    std::shared_ptr<BlockSource> block_source_; // ds41 WP11b; another family may attach its block source
    Model& m_;
    int max_ctx_, pos_ = 0;
    // the rotary's constants, YaRN's included when scaled, set at construction (before any graph capture: they ride
    // into the graphs as kernel arguments). rope_of hands a kernel them with that call's M-RoPE table
    Rope rope_;
    Rope rope_of(const int* tab) const { Rope r = rope_; r.tab = tab; return r; }
    unsigned tag_ = 1;            // the current lane's last window tag (its parity: the recurrent history half)
    unsigned tag_max_ = 1;        // the largest tag any window has used (tags rise across lanes: the ring sums tell
                                  // windows apart by them)
    // n tags for the current lane's next window(s): above every tag so far, the first with the parity after tag_
    unsigned take_tags(int n);
    // a tag for a window that leaves the lanes' parity alone (a batched step, a draft): above every tag so far
    unsigned ring_tag();
    // a ring word carries tag * 256 + call + 1 in 32 bits, so tags stay below TAG_END: the tag that would reach it
    // clears every ring buffer (all cards idle) and the tags start again from 1. FNX_RING_TAG_START presets tag_max_
    static constexpr unsigned TAG_END = 1u << 24;
    void tags_room(unsigned n);
    void clear_rings();
    void pf_clear_ring(int c);   // card c's prompt ring (prefill.cu), when it has buffers of its own
    // The copy-engine waits compare the signed difference from their sum's number (Pf::seq, the same on every card).
    // With every card idle, set these flags and the counters to `start`. Between reads, prefill() restarts them at zero
    // past PF_SEQ_RESET. FNX_PF_SEQ_START sets the first start for tests.
    static constexpr unsigned PF_SEQ_RESET = 1u << 31;
    void pf_seq_reset(unsigned start);
    struct LaneHost {
        int pos = 0;
        unsigned tag = 1;
        std::vector<int> history, pages;   // pages: logical -> physical
        int block0 = -1, block_n = 0;      // the pool pages holding its states (lanes after 0)
        int read_to = 0;
        std::vector<Image> images;         // set_images()
        uint64_t told = 0;                 // the first of two processes: how many commands the last one had had when a pass of this lane's prompt, or a save of it, went there last
    };
    std::vector<LaneHost> lanes_;
    int cur_ = 0;
    std::vector<int> free_pages_;
    bool in_pool_short_ = false;   // on_pool_short is running
    // FNX_ARENA: pages [0, arena_base_) are the K/V pool's own, [arena_base_, arena_w_) borrowed from the arena pool's
    // slots (the coldest first), up to arena_cap_ (the pool keeps 2 MAXT TOPK slots on every card); all 0 without one
    int arena_base_ = 0, arena_w_ = 0, arena_cap_ = 0;
    std::chrono::steady_clock::time_point arena_last_lend_{};
    void arena_fill(int c, cudaStream_t st);   // card c's arena pool slots from the experts' host copies, the tables (on st)
    size_t arena_slot_off(int c) const;     // where card c's arena pool slots start in its pool allocation
    void arena_set(int w);                  // the K/V pool's top to w pages: slots lent or given back on every card
    void arena_refill(int c, int from, int to);   // card c's slots [to, from), given back, filled again (hottest missing first)
    int arena_slots_for(int c, int w) const;   // the arena pool's slots card c lends for a top of w pages
    void ensure_pages(int n_pos);   // the current lane's pages cover positions 0 .. n_pos - 1
    void ensure_pages_of(int lane, int n_pos);
    void trim_pages();                   // the current lane's pages past its position back to the pool
    void release_pages();
    std::vector<CardBuf*> cb_;
    // f(c) for every card at once: cards after 0 on threads of their own (each with its device current), card 0 on the
    // caller's. A window's uploads and graph launch take the host ~1 ms a card: one after another, card 2 started
    // ~2.3 ms after card 0, which waited at its first ring sum
    std::shared_ptr<CardPool> pool_;
    void on_cards(const std::function<void(int)>& f);
    // record captures a window's graph on every card, one after another; with FNX_PAR_CAPTURE=1 (Flash-Next's engine) it runs
    // on a thread a card, its loops over the cards and the enqueue functions' keeping to that thread's own (card_mine)
    void capture(const std::function<void()>& record);
    static thread_local int capture_card_;   // -1: every card
    static bool card_mine(int c) { return capture_card_ < 0 || c == capture_card_; }
    std::vector<int> history_;   // every token so far (the PLE n-grams read the two before)
    std::vector<int> pending_;   // the last verify's tokens, until its commit
    struct Pinned {              // per-window host copies, page-locked
        float* R0;
        float* mtp_emb;
        int* mtp_ctl;
        float* ple;
        float* ngram_late;     // FNX_NGRAM=disk, verify: the window's n-gram rows, mapped (the cards read them in place)
        unsigned* ngram_flag;  // mapped: the window's tag once ngram_late holds its rows, ~tag until then. verify sets
                               // it around its launch, the window graphs' only one: another launch site must too
        int* ctl;
        float* bv;
        int* bi;
        unsigned* err;
        int* mtp_pen;          // per card: penalize_row's pen (1 + 2 * PEN_CAP words)
        float* mtp_pen_par;    // repeat, freq, present
        float* mtp_tk_v;       // per card: the draft head's TOPK_N candidates (draft(cands))
        int* mtp_tk_i;
        unsigned* mtp_tk_err;
        void* commit_jobs;     // per card: commit()'s CopyJobs
        void* rows_commit_jobs;   // per card: commit_rows()'s, room for MAXT lanes
    } h_{};
    struct TopHost {             // top_tokens()'s page-locked copies
        int *pen_tok = nullptr, *pen_cnt = nullptr, *pen_n = nullptr;
        float* v = nullptr;
        int* i = nullptr;
        unsigned* err = nullptr;
        float* par = nullptr;   // per row: repeat, freq, present
        unsigned* none = nullptr;   // top_ahead's: the error word before the row's check, a zero
    } tk_;
    void top_rooms(TopHost& h);                                        // its page-locked arrays, and the cards' where they have none yet
    static int top_fill(TopHost& h, int T, const Penalties& pen);      // the rows' penalties into them -> the stride of their lists
    void top_launch(CardBuf& b, int c, const TopHost& h, int T, int stride);   // on a card of the head: the rows' best, and on their way to h
    std::vector<std::vector<std::pair<float, int>>> top_read(const TopHost& h, int T) const;   // once they are there
    // a window's rows r .. r + k - 1 in its page-locked inputs (h_.R0, and what else the model reads), for positions
    // p0 .. p0 + k - 1 (tok_at: the token at a position); batched: the caller's name when the rows are a batched
    // window's (null for one lane's), which a model refuses rows in by that name. rows_upload: a window's T rows to b
    void embed_into(int r, int k, int p0, const std::function<int(int)>& tok_at, const char* batched);
    void rows_upload(CardBuf& b, int T);
    // verify with the n-gram table on the disk (Flash-Next, FNX_NGRAM=disk; never the 27B): the window is launched with
    // its token rows only (embed_tokens_into, rows_upload_tokens) and layer 1 waits on the cards for ngram_rows_late,
    // which the host reads after the launch, behind layer 0
    bool ngram_late() const;
    void embed_tokens_into(int r, int k, int p0, const std::function<int(int)>& tok_at);
    void rows_upload_tokens(CardBuf& b, int T);
    void ngram_rows_late(int k, int p0, const std::function<int(int)>& tok_at, unsigned tag);
    // rows at positions p0 .. p0 + T - 1 (tok_at: the token at a position, for the row's and the PLE n-grams'): the
    // token embedding (one stream, rows of N) and the PLE rows (rows of N)
    void embed_rows(int p0, int T, const std::function<int(int)>& tok_at, float* emb, float* ple) const;
    void ple_dequant(int p0, int T, const std::function<int(int)>& tok_at, float* ple) const;   // Flash-Next: embed_rows' PLE half
    void embed_token(int tok, int cell, float* out) const;   // one token's embedding (N); an image cell's row
    std::vector<int> graph_key(const std::vector<int>& lanes) const;   // a window graph's: the lanes, their tables, cache_live()
    // the expert cache can miss: experts in RAM, or an arena lending (with nothing lent every expert is in a slot and
    // the windows skip the plan and copy)
    bool cache_live() const {   // any card's: with per-card residency card 0 can hold every expert while others miss
        for (const CardW& w : m_.cards) {
            const ExpertCache& ec = w.ec;
            int every = 0;   // the process's experts: a pipeline stage's layers alone have a pool
            for (int l = 0; l < NL; ++l) every += ec.pool_of[l] >= 0 ? NEXP : 0;
            if (ec.n_slots && (ec.n_slots != every || arena_w_ > arena_base_)) return true;
        }
        return false;
    }
    // card: the one to read p from (a pipeline stage's first card holds its layers' values; 0 without stages)
    void dump_dev(const std::string& name, int layer, const float* p, int T, int n, int card = 0);
    bool in_dump_ = false;   // dump's hook is running
    void dump_rows(const std::string& name, int layer, int T, int n, const std::vector<float>& rows) {
        struct Hook {
            bool& runs;
            ~Hook() { runs = false; }
        } hook{in_dump_};
        in_dump_ = true;
        dump(name, layer, T, n, rows);
    }
    void enqueue(int T, bool dumps);
    void enqueue_batch(const std::vector<int>& lanes);   // step()'s window: one row per lane
    void enqueue_rows(const std::vector<int>& lanes, const std::vector<int>& counts);   // verify_rows()'s
    size_t gtab_ = 0;   // the batch_graphs slot (and its lane tables) the batched window being captured uses
    struct RowsWindow {          // verify_rows()'s window until its commit_rows()
        std::vector<int> lanes, counts, tokens;
    } rows_pending_;
    // ---- pipeline stages (engine_stages.cu, pipe.hpp; ds41 WP5): with stages every window goes through these, the
    // single-window calls (verify, step, verify_rows) a window launched and finished at once
    enum StageKind { SW_VERIFY, SW_STEP, SW_ROWS
#if FNX_DS41
        , SW_PROMPT32   // private prefill entry, stored and settled as SW_VERIFY
        , SW_PROMPT_NEXT   // adjacent full window in a non-interruptible prompt segment
#endif
    };
    struct StageWin {                          // a window from its launch to its commit
        Ticket id = 0;                         // 0: the slot is free
        StageKind kind = SW_ROWS;
        int slot = 0;
        std::vector<int> lanes, counts, tokens;
        size_t gi = 0;                         // its graph's place (win_graphs for a verify not by_rows, batch_graphs else)
        bool by_rows = false;                  // run by the graph of its row count, its lanes in that graph's table (graphs_by_rows)
        bool plain = false;                    // no card has room for its graph: its kernels are launched one by one
#if FNX_DS41
        bool picture = false;                 // every row of this prompt window is a picture row
        bool top = false;                      // top_ahead: its rows' best words come with it, into its slot's SlotHost::top, for these penalties. Off again once they are taken
        int top_stride = 0;
        Penalties top_pen;
#endif
        int ctl[2] = {0, 0};                   // [0] its position (a verify's), [1] its ring tag
        std::vector<int> lane_ctl, row_pos;    // its uploads: each lane's position and tag, each row's position
        unsigned seq = 0;                      // its hand-off number
        uint64_t cmd = 0;                      // ds41 WP5b: its command to the last stage's process (0: not posted yet)
        std::exception_ptr late_err;           // a verify's n-gram rows failed after its launch: rethrown at its finish
        std::vector<int> before;               // ahead: the rows of the window it is a guess behind (not in the history yet)
        int pieces = 1, piece = 0, passed = 0; // its graph's pieces: in all, launched, and seen through by the host (stage_idle)
        bool finished = false;
        std::vector<int> out;                  // each row's greedy token, once finished
        std::chrono::steady_clock::time_point t0;
        double embed_ms = 0, capture_ms = 0, launch_ms = 0;
        bool new_table = false;                // its graph's table of rows and lanes holds another split (graphs_by_rows)
#if FNX_DS41
        std::chrono::steady_clock::time_point verify_submitted;
        double verify_submit_us = 0;
#endif
    };
    struct SlotHost {                          // a slot's page-locked inputs and results
        int pitch = MAXT;                      // capacity of this slot's input and per-card result arrays
        float* R0 = nullptr;                   // its rows' embeddings, pitch rows of ROW_W
        float* ple = nullptr;                  // and their PLE rows (Flash-Next's, ds41's Engram rows): the window before may not have uploaded its own yet
        float* late = nullptr;                 // FNX_NGRAM=disk: a verify's, read after its launch (Pinned::ngram_late, ngram_flag)
        unsigned* late_flag = nullptr;
        bool dropped = false;                  // its last window was a guess let go: the cards may still read these
        RowTable* row_tables = nullptr;        // [NCARD] FNX_GRAPH_BY_ROWS: the rows' lanes, on their way to a graph's table
#if FNX_DS41
        TopHost top;                           // StageWin::top's. Its own, as the window before may be read from another's meanwhile
        const int** tables = nullptr;          // the same of ds41's
        int* at = nullptr;                     // [2 * MAXT] the lanes' positions and tags, [MAXT] the rows' positions
#endif
        int* ctl = nullptr;                    // [2]
        int* seq = nullptr;                    // its hand-off number
        float* bv = nullptr;                   // [NCARD][pitch] each row's best logit and token on each card
        int* bi = nullptr;
        unsigned* err = nullptr;               // [NCARD] each card's error word
        std::vector<cudaEvent_t> piece_ev;     // the first card's, after each piece of a window's graph
        void* seal_jobs = nullptr;             // stage_seal's copies, a card after another
        std::vector<void*> seal_dev;           // [NCARD]: on the cards
        std::vector<cudaEvent_t> seal_ev;      // [NCARD]: read up there
    };
    std::unique_ptr<PipeSched> sched_;         // tickets, their lanes and slots (null without stages)
    std::vector<StageWin> wins_;               // [stage_slots()]: the window in each slot
    bool graphs_by_rows_ = false;
    std::vector<std::vector<int>> table_split_;   // [batched graph]: the lanes and row counts its cards' tables hold (graphs_by_rows)
    int row_lanes_ = 0;                        // > 0 while a graph by rows is recorded (enqueue_rows): the lanes it is to serve at most
#if FNX_DS41
    // Once a card has flagged an error in a window, nothing between the cards is right any more (ds41_words.cuh), whatever a caller makes of the exception. From then on this Engine gives
    // out no result and starts no new decode window: what takes or keeps a window's result, saves a lane or would launch a window asks fault_check first. What is on its way may run to its
    // end all the same, and nothing of it gets anywhere:
    //   - the second stage's part of younger windows (stage_drain): finish and commit refuse; picks count for moving experts only as their window settles, behind its error words
    //     (adapt_settled), and what lies in the cards' counters goes before the next Engine on this model counts (pool_failed);
    //   - the chunks of a long read beside them: its lane is lost from the first one on, and its history, position and picks come behind fault_check (bulk_on_lane, prompt_bulk). How far
    //     the read has come is still told. A prompt in line ends the same way (line_settle, line_book);
    //   - page tables for a prompt whose window is then refused: room that the lane has, with nothing in it.
    std::string fault_;
    std::shared_ptr<const void> tries_held_;   // (ds41_tries.hpp: no other Engine beside this one with other ones)
    void fault_check() const { if (!fault_.empty()) throw std::runtime_error(fault_); }
    void window_errors(unsigned err, const char* what, const StageWin* w = nullptr);   // the cards' error words behind a window, before anything of it is taken: throws, and from then on fault_check does
    bool fetch_ = false, next_first_ = false;
    int held_stage_ = -1;                      // start_next(held): whose lock stage_part has already
    std::vector<int> rows_key(int slot) const;   // of the graph for a row count in a slot, recorded ahead or when it first comes up (FNX_DS41_GRAPH_BY_ROWS)
    struct LaneCopy;
    std::vector<LaneCopy> lane_copy(size_t rows) const;
    unsigned tag_end_ = TAG_END;               // FNX_DS41_RING_TAGS: the rings are cleared after so many, to have it happen in a short run
    int graph_limit_ = -1;                     // FNX_DS41_GRAPH_LIMIT: as if the cards had room for so many window graphs, to try what happens then
    int plain_windows_ = 0;                    // so many more windows without a graph before the next try to record one
    int graphs_held() const;
    bool drop_graph();
#endif
    std::vector<SlotHost> slot_host_;          // [stage_slots()]
    std::vector<PipeLink> links_;              // [stage s to s + 1]: windows' rows
    std::vector<PipeLink> pf_links_;           // the same for prompt chunks (the model's prompt path fills it)
    unsigned pipe_seq_ = 0;                    // hand-off numbers, from 1 (a prompt chunk takes one too)
    int out_slot_ = 0;                         // the slot whose outputs top_tokens and draft read: the window finished last
    int cut_every_ = 0;                        // a verify's graph is captured in pieces of so many layers (0: whole):
    std::function<void()> capture_cut_;        // enqueue calls this between two of them, while one is captured
    int cap_slot_ = 0;                         // the slot of the window being enqueued: its outputs, its link slot
    unsigned cap_seq_ = 0;                     // a prompt chunk's hand-off number (by value); 0: a window's (the card's pipe_seq)
    Ticket sync_rows_ = 0;                     // verify_rows' window, until its commit_rows
    Ticket sync_verify_ = 0;                   // verify's window, until its commit
    std::vector<int> launched_;                // verify_launch's tokens, without stages
    Ticket solo_t_ = 0, solo_n_ = 0;           // without stages: launch_rows' window (verify_rows run whole), tickets made
    bool solo_done_ = false;
    std::vector<int> solo_out_;
    void stages_init();                        // the scheduler, links and slots' host buffers (the model's Engine ctor)
#if FNX_DS41
    std::unique_lock<std::mutex> bulk_gate(int stage) const;   // held around a window's launch on the stage's cards: a bulk read launches there too
#endif
    void stage_select(int slot);               // every card's window outputs pointed at slot's (the model's card_slot)
    // on: the window the new one is a guess behind (ahead)
    StageWin& stage_launch(StageKind kind, const std::vector<int>& lanes, const std::vector<int>& counts, const std::vector<int>& tokens,
                           StageWin* on = nullptr);
    void stage_seal(const StageWin& w);        // the lane's state as w leaves it into w's slot, as its last row's snapshot
    void stage_let_go(int slot);               // the guess dropped in the slot, if one was, seen through on every card: its last pieces run on
    void stage_inputs(int slot);               // the model's page-locked inputs (h_) are slot's
    int stage_token(const StageWin& w, int q) const;   // the token at position q as a verify's window w reads it
#if FNX_DS41
    double stage_capture(StageKind kind, size_t gi, const std::vector<int>& key, const std::vector<int>& lanes, const std::vector<int>& counts, int T, int slot, bool room);
    void stage_capture_rows();
#endif
    void stage_part(StageWin& w, int s);       // stage s's part of w on its cards: uploads, graph launch, downloads
    // a guess's graph goes to its cards piece by piece, one waiting behind the one that runs, so that little of it is left
    // to run once it is dropped: stage_push launches up to piece `to` (and, after the last, the downloads), stage_idle
    // the next ones as they come due while the host waits for the last stage, stage_pieces a card's
    void stage_push(StageWin& w, int to);
    void stage_idle();
    void stage_pieces(StageWin& w, int c, int from, int to);
    void stage_results(const StageWin& w, int c);   // its best tokens and error word on card c, sent to the slot
    std::vector<int> stage_finish(StageWin& w);   // its later stages' parts (and earlier windows' due), wait, its tokens
    void stage_drain();                        // every window's parts enqueued and done: every card idle (a ring clear)
    void stage_commit(StageWin& w, const std::vector<int>& keep);   // a rows window's commit (commit_rows' copies) and its release
    StageWin& stage_win(Ticket t);
    bool stage_busy() const { return sched_ && sched_->in_flight() > 0; }
    // ---- ds41 WP5b: two processes (pipe.hpp FNX_LAYERS, pipe_remote.hpp): the channel, the window number the last
    // stage's worker expects next, the first's calls carried to the last (remote_post)
    std::shared_ptr<PipeRemote> remote_;
    unsigned expect_seq_ = 0;
    void remote_open();                         // the file made (first) or taken over (last), the links, hello / ready
    void remote_ready(int cap, int own);        // the first waits for the last's engine; the lanes' pages each can hold
    int lanes_param_ = 1;                       // the Engine's lanes argument (the last's engine is made with the same)
    int ready_pages_ = 0, ready_own_ = 0;       // the last's engine: the lanes' pages its pool can hold, and before it lends (PK_READY)
    int last_own_ = 0;                          // the first: the last's ready_own_
    bool last_lent_ = false;                    // and whether it may have experts lent (last_lends), since when at the latest
    std::chrono::steady_clock::time_point last_lend_{};
    bool last_lends(bool grew);
    int pf_pass() const;                        // the prompt path's chunks a pass, at most (prefill.cu; its link's size)
    void remote_post(uint32_t kind, const std::vector<int>& words = {});
    // A prompt's read stands still or has broken off among its launches, and a card's stream may never come to its end. Every other way out waits for that card (~Engine), so the process ends at once, and the other
    // one hears why first
    [[noreturn]] void stuck(const std::string& why) const;
    PassWatch* pass_watch_ = nullptr;           // while a prompt is read (PfWatch): what is no part of it rests there
    bool mtp_here() const { return mtp_ && !remote_next(); }   // the draft layer's cards and state are this process's
    // ---- end ds41 WP5b
#if FNX_DS41
    std::shared_ptr<ds41::BusyClock> busy_;
    size_t prefill_span(const std::vector<int>& tokens, bool picture, size_t offset);
    int prompt_bulk(const std::vector<int>& tokens, int offset = 0, bool picture = false);   // 0: too short for bulk
    template <class Read> int bulk_on_lane(const std::vector<int>& tokens, bool whole, const std::function<bool()>& theirs, Read read);   // ds41_bulk_lane.hpp
    std::shared_ptr<ds41::Bulk> bulk_;
    ds41::ReadLine read_line_;
    struct LineLane {   // whose tokens are on their way: the lane, what they are, how it was marked and how it will be (read_to)
        int lane = 0;
        std::vector<int> tokens;
        int was = 0, then = 0;
    };
    std::map<long, LineLane> in_line_;           // by their number (ds41_bulk_lane.hpp)
    template <class Post> long line_lend(const std::vector<int>& tokens, bool whole, Post post);
    void line_settle(long id);
    void line_return(long id);
#endif
    // ---- end pipeline stages
    void mtp_enqueue(int T);
    void mtp_enqueue_lanes(int c, const std::vector<DraftAsk>& asks);   // one card's part of draft_lanes
    const Mtp* mtp_ = nullptr;
    std::vector<Pf*> pf_;
    // the prompt path's rows per chunk (FNX_PF_ROWS, a multiple of MAXT up to 8192, default 4096: prompts over 1k tokens
    // read ~20% faster than at 1024 for ~1.1 GiB more a card; Q4 at 262k makes room with FNX_EXPERT_RAM_GIB) and its jobs
    int pf_c_ = 4096, pf_jobs_ = 0;
    void prefill_alloc();
    // the prompt path's two stages for the experts in RAM: their size follows where the experts are, so they are
    // allocated once that is final (Engine::Engine, after the arena's sizing has placed any more of them in RAM)
    size_t pf_stage_bytes(int c) const;
    void prefill_stages();
    // a pass: up to PF_PASS chunks, each layer over all of them before the next layer (with an ExpertCache the layer's
    // experts not in a slot are copied into VRAM once per pass); a chunk's rows are embedded in its pinned set already.
    // `between` runs on the host while the cards work
    static constexpr int PF_PASS = 8, PF_SETS = 2 * PF_PASS;
    struct PfWatch;                    // a prompt's read under watch (prefill.cu)
    void prefill_pass(const std::vector<PfChunk>& chunks, bool staging, const std::function<void()>& between, PfWatch& pw);
    static constexpr int PF_MARK_WORDS = 16;
    unsigned* pf_marks_ = nullptr;     // pinned, a cache line a card: a number that its stream writes as it gets on with a prompt
    unsigned pf_mark_ = 0;             // the last one given out
    float* pf_emb_[PF_SETS] = {};   // pinned, a set per chunk of two passes: its token embeddings and PLE rows (PF_C rows of N), (position, tag)s
    float* pf_ple_[PF_SETS] = {};
    int* pf_ctl_[PF_SETS] = {};
    float* pf_after_[PF_SETS] = {};   // pinned: the embedding of the token after a chunk's last row (the draft layer's)
    void prefill_draft(int C, int set);
    bool prefill_tell_late() const;   // two processes: this pass goes to the last after its progress calls
    // draft(), from per-card source rows (T rows of D on each card)
    int draft_rows(const std::vector<const float*>& src, int T, const std::vector<int>& tokens, int pos0,
                   const Penalties::Row* pen = nullptr, bool cands = false);
    std::vector<int> draft_index_;   // token -> its index in the draft vocabulary, -1 if not in it (mtp_attach)
    // pieces of a layer, for the main layers and the draft layer
    // xf: the f32 rows xq was quantized from, which an F16 matrix reads (null where only Q8_0 is loaded)
    void dense(const DW& W, const float* xf, const void* xq, float* out, CardBuf& b, int T);
    void ple_dense(const CardW& w, CardBuf& b, int T);
    void attention(int T, CardBuf& b, const CardW& w, const LayerW& L, uint16_t* kc, uint16_t* vc, const int* ctl,
                   uint16_t* qsa_ring, uint16_t* qsa_pooled, int call);
    void ffn_half(int T, int call, CardBuf& b, const CardW& w, const LayerW& L, float* R, const int* ctl);
#if FNX_27B || FNX_NANO
    // the 27B's window (s27_engine.cu) and Nano's (nano_engine.cu): the layers and head over T rows, one sequence's or a
    // batched window's (lanes), with the recurrent core each kind runs
    using GdnFn = std::function<void(CardBuf&, const CardW&, const LayerW&, int)>;
    void enqueue_layers(int T, bool lanes, const GdnFn& gdn, bool dumps);
#endif
#if FNX_NANO
    // TA rows on cb_ (a window, or a prompt chunk); with TB, a second prompt chunk of TB rows on the twins (cbh_).
    // Pipeline stages (pipe.hpp): the parts of stages [s_from, s_to) only (a prompt chunk's stage by stage)
    void nano_layers(int TA, int TB, bool lanes, const GdnFn& gdn, bool dumps, bool head, int s_from = 0, int s_to = PIPE_MAX_STAGES);
    // nano_prefill.cu: a prompt pass at pos_, committed: one chunk of up to NANO_PFR rows, or two (b non-empty) whose
    // sums cross the cards while the other computes
    void nano_prompt_pass(const std::vector<int>& a, const std::vector<int>& b);
    // nano_prefill.cu, with pipeline stages: the prompt in chunks of NANO_PFR rows, each stage on its own chunk
    void nano_prompt_staged(const std::vector<int>& tokens, int after);
    std::vector<CardBuf*> cbh_;   // each card's twin buffers for a pass's second chunk
    // ---- ds41 WP6: the CPU expert tier (src/nano_tier.cu): set when the model's cold experts are in its arena
    std::shared_ptr<NanoTier> tier_;
    void tier_prefill(const std::vector<int>& tokens, int after);   // a prompt through windows (the tier has no prompt path)
    // ---- end ds41 WP6
#endif
};

}  // namespace fnx
