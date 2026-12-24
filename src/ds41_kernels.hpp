// DeepSeek-V4.1-Flash's kernels, part one (make FNX_MODEL=ds41; ds41_kernels.cu): the hyper-connections (mHC: the
// pending write folded in, the 24 mixing numbers with Sinkhorn's doubly stochastic comb, the lagged read), the Engram
// gate, the router and its request to the CPU expert pool, the routed experts (MXFP4) and the shared expert (Q8_0) as
// job-grouped launches over a card's FF slice, their sum, the head's collapse of the four streams, and q8_1 row
// helpers. The math is the official inference code's (deepseek-ai/DeepSeek-V4.1-Flash-1214, inference/model.py) as
// SPEC-DS41 sections 3, 6, 8 and 9 state it; tools/ds41_kern_test holds every launcher to src/ds41_ref.hpp.
//
// sfnx's conventions, kept:
//   - rows: a window's rows side by side (lanes x drafts, up to MAXT; the launchers take up to TMAX, a prompt
//     sub-chunk's), each row's results independent of the other rows and of T: the same bits at any window size;
//   - one job per distinct expert over every row that picked it. By default weights are read once per job.
//     Optional target MXFP4 tiling can read them again for subsequent subsets of the same job;
//   - CUDA-graph safe: no host sync, allocation or data-dependent launch shape inside a layer (job counts are device
//     values; grids are sized for the most a window can need and spare blocks return at once);
//   - a card's share of the split: the experts' and shared expert's FF blocks [fb0, fb1) of ds41::plan's CardPlan
//     (ffs = 32 (fb1 - fb0) values); everything here but the experts runs whole on every card of a stage;
//   - q8_1 rows as llama.cpp's quantize_q8_1 makes them (d = amax / 127, values rounded, the block's sum), with the
//     split twin (kernels.hpp, q8_twin) filled when the caller passes one.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "cpu_mailbox.hpp"
#include "ds41_turns.hpp"
#include "kernels.hpp"   // Job, q8_1_bytes; model.hpp: MAXT, Q8S
#include "model.hpp"

namespace fnx::ds41 {

constexpr int TMAX = 64;                  // rows a launch takes at most (a window has MAXT)
constexpr int JOB_ROWS = MAXT;            // rows a job holds (Job::y): an expert picked by more rows takes several jobs
constexpr int MIX_PRE = 0, MIX_POST = 4, MIX_COMB = 8;   // a row's mixing numbers: pre[4], post[4], comb[4][4] (source j, destination k at 8 + 4 j + k)
static_assert(HC_MIX == 24 && HC == 4, "the mix state's layout");
constexpr size_t Q8_ROW = q8_1_bytes(N);  // a q8_1 row of N (5760 bytes)

// ---------------------------------------------------------------- the hyper-connections (SPEC 3)
// A window's residual R is [T][HC][N] f32 (stream-major within a row) and its mix state mix [T][HC_MIX] f32: what the
// last boundary computed (pre for the next read, post and comb for the next write). A sublayer boundary, in order:
//   write: the previous sublayer's output y folded in, X'[k] = post[k] y + sum_j comb[j][k] X[j] (y null: none);
//   tap:   mean_k X'[k] into tap (DSpark's input at layers 37-39; null: none);
//   mix:   this sublayer's pre / post / comb from X' (fn null: none), m = fn . X' / rms(X'), Sinkhorn (20 rounds);
//   read:  x = rmsnorm(sum_k pre_prev[k] X'[k]) * norm with the pre the boundary before computed (the lag: attention
//          reads with the previous FFN's pre, the FFN with this layer's attention pre), into x (f32) and xq (q8_1)
//          and its twin (tq, td); norm null: no read.
// One launch of up to HC_SHARES blocks (one a share of 64 columns of each stream) with a grid barrier between the
// column sums and what needs them (mix or read; a write alone needs none): the barrier needs every block resident, so
// the grid is the card's SMs, at most HC_SHARES, and nothing else may run on the card beside it (fork side streams
// after it). A card with fewer SMs walks the shares, the same sums in the same order: the same bits. A barrier that
// waits too long sets bit 4 of err (Ring::err's bit for an hc barrier). scratch: hc_scratch_floats(T) floats a card's
// stream, hc_prepare'd once before its first boundary (its first word is the barrier's counter, kept between launches).
// Prepared with HC_APART it is two launches, cut where the barrier is: no block waits for another, so anything may run beside
// it, for the price of a launch. The same sums in the same order.
constexpr int HC_SHARES = 80, HC_COLS = N / HC_SHARES;
static_assert(N % HC_SHARES == 0 && HC_COLS == 64, "a share: two q8_1 blocks of each stream's columns");
struct HcWrite {
    const float* y = nullptr;   // [T] rows at stride ys: the sublayer's output summed across the cards
    int ys = N;
};
struct HcMix {
    const float* fn = nullptr;      // [HC_MIX][D]: hc_{attn,ffn}_fn
    const float* scale = nullptr;   // [3]
    const float* base = nullptr;    // [HC_MIX]
    bool once = false;              // fn read as RouteW::once has the router
};
struct HcRead {
    const float* norm = nullptr;    // [N]: attn_norm, ffn_norm or output_norm
    float* x = nullptr;             // [T][N] or null
    void* xq = nullptr;             // q8_1 [T][N / 32] or null
    int8_t* tq = nullptr;           // its split twin, or null
    float* td = nullptr;
};
constexpr int HC_APART = -1;        // for hc_prepare's cap
size_t hc_scratch_floats(int T);
// sizes the boundary's grid to the current card and zeroes the barrier counter (before a capture: a host sync). cap > 0:
// at most cap blocks, as a card with that many SMs would run (the test of the walk)
void hc_prepare(float* scratch, int cap = 0);
// the window's start: every row's four streams its token's embedding (emb [T][N]), pre = (1, 0, 0, 0)
void hc_init(const float* emb, float* R, float* mix, int T, cudaStream_t st);
// small: the same steps in half the code (FNX_DS41_SMALL_CODE). An SM keeps 128 KB of code and a layer's kernels have 280 to 408, so a window fetches each kernel's again:
// the 20 rounds of the mixes laid out one after the other make a boundary 64 KB, a loop of them 34.
void hc_boundary(float* R, float* mix, const HcWrite& w, const HcMix& m, const HcRead& r, float* tap, float* scratch, unsigned* err,
                 int T, float eps, float hc_eps, cudaStream_t st, bool small = false);
// the head's input (SPEC 9): layer 39's FFN write folded in, then h = sum_k pre[k] X[k] with that FFN's pre, RMS-normed
// with output_norm into x / xq (and its twin); the boundary without mixes
void head_collapse(float* R, float* mix, const HcWrite& w, const HcRead& r, float* scratch, unsigned* err, int T, float eps, cudaStream_t st, bool small = false);

// ---------------------------------------------------------------- Engram (SPEC 8.3), before blocks 1 and 14
// The pending write folded in (w, as hc_boundary's), then each stream k gated by its normalized dot with key k:
// X[k] += sigmoid(signed_sqrt(dot_k)) value, dot_k = sum(X[k] * gw[k] * key[k]) / (rms(X[k]) rms(key[k]) sqrt(N)).
// kv: [T] rows at stride kvs of the engram_kv projection of the row's 24 table rows: key [HC][N] then value [N].
// gw: engram_gate [HC][N] (q_weight * k_weight). One block a row; a boundary without a write follows it.
void engram_gate(float* R, const float* mix, const HcWrite& w, const float* kv, int kvs, const float* gw, int T, float eps, cudaStream_t st);
// The projection is the same on every card of a stage, 157 MB of weights a card: 228 us, twice a window. FNX_DS41_ENGRAM_SHARE=1: each card makes
// its share of the row, values [card, card + 1) EG_WIDTH / count, ahead of time beside another layer's experts, and engram_send stores
// it on the others (it waits for nobody); the gate then takes theirs as it reads them (own: this card's share, [T][EG_WIDTH / count]). The
// same bits. A set of words serves one Engram layer, once a window: a card sends the next window's after its own window has ended,
// which had to wait, at this layer's attention sum, until every other card was past this gate and had cleared its words.
constexpr int EG_WIDTH = (HC + 1) * N;
struct EngramShare {
    int card = 0, count = 0;
    unsigned long long* in = nullptr;         // this card's words, engram_words(rows) of them, cleared once
    unsigned long long* peer[4] = {};         // every card's
    unsigned* err = nullptr;                  // StageRing::err
    Turns turns;
};
inline size_t engram_words(int rows) { return size_t(rows) * (EG_WIDTH / 2); }
void engram_send(const EngramShare& s, const float* own, int T, cudaStream_t st);
// One Engram layer's projection, as a stage's cards make it together
struct EngramTask {
    int layer = -1;                        // the layer that begins with its gate; the stage's first layer has nobody before it and is no task
    const float* rows = nullptr;           // the window's Engram rows for it, [T] at this stride
    int stride = 0, cols = 0;
    Q8S part;                              // this card's EG_WIDTH / count rows of the matrix
    int8_t* q = nullptr;                   // [T][cols], and [T][cols / 32]: the rows, rounded
    float *d = nullptr, *own = nullptr;    // [T][EG_WIDTH / count]: this card's share, the gate's too
    EngramShare share;
    cudaEvent_t done = nullptr;            // its gate waits for this
};
// its layer's gate: waits in the stream for this card's own part (done), and in the kernel for the others'
void engram_gate_shared(float* R, const float* mix, const HcWrite& w, const EngramTask& t, const float* gw, int T, float eps, cudaStream_t st);
// The layer beside whose experts it is made: two before its own, or the stage's first (lo)
inline int engram_maker(const EngramTask& t, int lo) { return t.layer - 2 > lo ? t.layer - 2 : lo; }
// Beside layer l of a window: what is due there, on the side stream, which has to wait for the window's stream to come to this layer
void engram_ahead(const EngramTask* tasks, int n, int lo, int l, int T, cudaStream_t side, bool halves = false);

// ---------------------------------------------------------------- the router (SPEC 6.1) and the CPU pool's request
// logits = W . x (f32, every card the whole router), s = sqrt(softplus(logits)), the top TOPK of s + bias (ties: the
// lower expert), weights s / (sum s + 1e-20) * scale. Then one job per distinct expert (JOB_ROWS rows each, numbered
// in the order of each one's first pick, its rows in pick order t * TOPK + k): the experts in VRAM (slot_of[e] >= 0,
// or every expert when slot_of is null) as jobs for experts_gu / experts_down, the others as the CPU pool's entries.
// gmask[t] bit k: pick k of row t ran on the cards (its part row is written); the CPU computes the rest.
// With pub (the stage's lead card only), the request of call seq = *tag * 64 + call (WP3's cpu_mailbox.hpp): the
// window's q8_1 rows of x (xq) copied into slot seq % slots by every block, and when the window has a cold expert the
// head (layer, nrows T, nent), the entries (expert, rows, weights), a system fence and a release store of req.seq.
// With none nothing is published: the wait and its self-answer are WP6's (ncpu says which). One launch: the logits by
// the grid, the routing by its last block; counter: one word, zeroed once, left at zero.
struct RouteW {
    const float* W = nullptr;       // [NEXP][N]: ffn_gate_inp
    const float* bias = nullptr;    // [NEXP]: exp_probs_b
    float scale = 1.5f;             // expert_weights_scale
    const int* slot_of = nullptr;   // [NEXP]: this layer's VRAM slots (ExpertCache::slot_of + layer * NEXP); null: all in VRAM
    const uint16_t* W16 = nullptr;  // W's values by their high halves, when that is all of them (narrow_router): read in W's place, the same bits
    bool once = false;              // with W16 and RouteOut::soft: loads that leave the L2 first (ds41_weights.cuh, FNX_DS41_WEIGHTS_ONCE; once below, too)
};
// W of n values as BF16 into to; adds to *lost the values that are none. V4.1 Flash's routers (7.9 MB each) are BF16 throughout
void narrow_router(const float* W, size_t n, uint16_t* to, unsigned* lost, cudaStream_t st);
struct RouteOut {
    float* logits = nullptr;   // [T][NEXP]
    int* topi = nullptr;       // [T][TOPK]
    float* topw = nullptr;     // [T][TOPK]
    Job* jobs = nullptr;       // [route_jobs_cap(T)]: y the rows of x, out the picks t * TOPK + k
    int* njobs = nullptr;      // [1]
    unsigned* gmask = nullptr; // [T]
    int* ncpu = nullptr;       // [1]: the CPU pool's entries this window (0: nothing published)
    unsigned* counter = nullptr;
    float* soft = nullptr;     // [T][NEXP], room of its own: the same picks from 20 KB less code, for the trunk's routers (FNX_DS41_SMALL_CODE)
};
// Page-locked host words to the card by a kernel's own loads. A card takes its copies from the host through one engine, in the order they
// come: a window's few hundred KB waited there behind megabytes of an expert on its way.
struct Fetch {
    void* dst;
    const void* host;
    size_t bytes;   // whole words
};
constexpr int FETCHES = 24;
void fetch(const Fetch* what, int n, cudaStream_t st);
// The picks alone, from the logits of T rows (any number): topi and topw as route() writes them.
void top_experts(const float* logits, const float* bias, float scale, int T, int* topi, float* topw, cudaStream_t st);
struct Publish {
    void* base = nullptr;            // the stage's mailbox, as the card maps it (cudaHostAlloc portable | mapped)
    cpu::MbLayout L;                 // k_in N, n_out N, max_ent >= the window's picks (TOPK T, at most NEXP)
    const void* xq = nullptr;        // the window's q8_1 rows of x
    const unsigned* tag = nullptr;   // the window's tag (ctl + 1)
    int call = 0;                    // 0 .. 63: this FFN's call in the window
    int layer = 0;
    const unsigned* err = nullptr;   // StageRing::err: a card that has flagged anything asks for nothing (null: nobody looks)
    // FNX_DS41_ONE_FENCE: only the request's number is released at system scope. Without it every thread that wrote some of the request fences there first, then the last block's, then its first thread: three
    // to four waits for the bus one after another. The writes are before their block's barrier, the barrier before one fence on the card and the blocks' counter, that before the last block's barrier, that
    // before the release: whoever acquires the number is behind all of them (PTX ISA 8.9.5, causality is transitive, over barriers and scopes alike). It needs err: without a card's flag a slot could be
    // written again while the host is still at a request that the card has given up on
    bool one_fence = false;
};
inline int route_jobs_cap(int T, int topk = TOPK) { return T * topk; }
// ds41 WP11: nexp / topk 384 / 6 (the trunk's) or 128 / 3 (DSpark's, ds41::DS_NEXP / DS_TOPK): the same kernels, templated;
// logits [T][nexp], topi / topw [T][topk], picks t * topk + k, route_jobs_cap(T, topk) jobs
void route(const RouteW& w, const float* x, const RouteOut& o, const Publish* pub, int T, cudaStream_t st, int nexp = NEXP,
           int topk = TOPK);

// ---------------------------------------------------------------- FNX_DS41_SHARE (ds41_share.cuh): a stage's cards share the hyper-connections and the
// router, the same bits. Between two sublayers a card holds the streams R of its own N / count columns only; share_streams puts every card's on all of
// them again, for whatever still wants them whole. Windows of up to MAXT rows, on two or four cards, with FNX_DS41_RING=3 (they use its words).
//   share_ffn        the attention's output, each card its part y, added up and folded in; the FFN's input on every card; the router and the request
//   share_sum        the FFN's output added up on its columns' cards; whoever adds the CPU's part does it on those columns alone (share_columns)
//   share_attention  that folded in, and the attention's input on every card, as split q8 rows alone
// The mixing numbers of a boundary are made by a later launch, which has to be before the next boundary: by share_sum, by dense_rows or by share_mixes.
constexpr int SHARE_DOTS = (2 + HC_MIX) / 2;   // words of a share's sums for the mixing numbers
struct ShareAt {                               // a row's words
    static constexpr int X = 0, Z = N / 2, DOT = Z + HC_SHARES, LOGIT = DOT + HC_SHARES * SHARE_DOTS, WORDS = LOGIT + NEXP;
};
struct StageShare {
    int card = 0, count = 0, rows = 0, in_rows = 0;                              // rows: the words' room; in_rows: StageRing::pitch
    unsigned long long *in = nullptr, *words = nullptr, *streams = nullptr;      // StageRing::in; share_words(rows) and share_stream_words(rows), cleared once
    unsigned long long *peer_in[4] = {}, *peer[4] = {}, *peer_streams[4] = {};   // every card's
    unsigned *err = nullptr, *bar = nullptr;                                     // StageRing::err; one word, cleared once
    Turns turns;                                                                 // with apart: [SHARE_WITNESSES][TURN_PEERS] words
    bool apart = false;                                                          // each launch's witness in a block of its own (FNX_DS41_WITNESS_APART)
    int use = 0;                                                                 // ... and what tells this layer's from the last one's
};
enum ShareWitness : int { WITNESS_ATTENTION = 0, WITNESS_FFN = 1, WITNESS_SUM = 2, WITNESS_STREAMS = 3, SHARE_WITNESSES = 4 };
// Rows of a window up to which it pays (ds41_share_test): what the cards tell each other grows with the rows, and four of them have two uplinks. Four cards, a layer's boundaries, sums
// and router: 96 -> 80 us at one row, 104 -> 90 at two, the same at four, 161 -> 184 at six. Two cards: 88 -> 76, 128 -> 117 at six, the same at twelve
constexpr int share_rows(int count) { return count > 2 ? 2 : 8; }
inline size_t share_words(int rows) { return size_t(2) * rows * ShareAt::WORDS; }
inline size_t share_stream_words(int rows) { return size_t(rows) * (D / 2); }
struct ShareColumns { int first, count; };
inline ShareColumns share_columns(const StageShare& s) { return {s.card * (N / s.count), N / s.count}; }
struct ShareMixing {   // the mixing numbers still to be made of the last FFN boundary (set 0) or attention boundary (1); mix null: none
    float* mix = nullptr;
    HcMix m;
    int set = 0;
    float eps = 0, hc_eps = 0;
};
// w.y: this card's part of the output, not summed; rw: W16; o (with soft) and pub as route()'s. one: the program that makes a layer's other boundary too (FNX_DS41_SHARE_ONE)
void share_ffn(const StageShare& s, float* R, const float* mix, const HcWrite& w, const HcMix& m, const HcRead& r, const RouteW& rw, const RouteOut& o,
               const Publish* pub, int T, float eps, float hc_eps, cudaStream_t st, bool one = false);
// from: what moe_combine would put into y first (its rows, masks and the shared expert's), added up as the sum reads it: a launch less behind the experts
struct Combine {
    const float* part = nullptr;
    int ps = N;
    const unsigned* gmask = nullptr;
    const float* sh = nullptr;
    int shs = N;
};
void share_sum(const StageShare& s, float* y, int T, const ShareMixing& before, cudaStream_t st, const Combine* from = nullptr);
// w.y: summed on this card's columns (null: nothing pending); r: norm, tq, td
void share_attention(const StageShare& s, float* R, const float* mix, const HcWrite& w, const HcMix& m, const HcRead& r, int T, float eps, float hc_eps, cudaStream_t st, bool one = false);
void share_mixes(const StageShare& s, const ShareMixing& m, int T, cudaStream_t st);
void share_streams(const StageShare& s, float* R, int T, cudaStream_t st);

// A guess at the cold experts layer `layer` will ask for, made while the one before it runs: its router (next: its weights, bias
// and slots) over the rows x that layer routes by. The likeliest first, into page-locked memory the card maps; seq, tag x 64 +
// layer, is stored last, and the host may find a line half replaced by the next: it guides reading ahead and nothing else. ratio
// [N]: x's columns scaled first, by the next layer's norm over this one's. logits [T][NEXP], counter: its own (0 between calls).
struct Hint {
    static constexpr int MOST = 8;
    uint32_t seq;
    uint16_t layer, n, expert[MOST];
    uint32_t pad[10];
};
static_assert(sizeof(Hint) == 64, "Hint: one cache line");
void route_hint(const RouteW& next, const float* ratio, const float* x, float* logits, unsigned* counter, const unsigned* tag, Hint* out, int layer, int T,
                cudaStream_t st);

// ---------------------------------------------------------------- the routed experts (SPEC 6.2-6.3) on a card's FF slice
// MXFP4 rows as the GGUF holds them (17 bytes a 32-value block): gate|up stacked [2 ffs][N / 32] (gate rows, then up
// rows), down [N][ffs / 32]; expert e's matrix at ep[e] (ExpertCache's ep_gu / ep_dn row of the layer) or p + e * stride.
// experts_gu: for each job (njobs of them, njobs_cap at most), g and u of its rows into gu_f32 [pick][2 ffs], then
// h = silu(min(g, lim)) * clamp(u, -lim, lim) * w (w: topw of the pick: the routing weight applied before down, as the
// reference does) as q8_1 into hq [pick][ffs / 32] (two launches). experts_down: part [pick] rows (stride ps) =
// down . h for each job's picks, unsummed (moe_combine, or the ring, sums a row's picks). Picks: route_jobs_cap(T).
struct MxExperts {
    const void* p = nullptr;
    size_t stride = 0;
    const char* const* ep = nullptr;
};
void experts_gu(const MxExperts& gu, int ffs, const Job* jobs, const int* njobs, int njobs_cap, const void* xq, const float* topw,
                float lim, float* gu_f32, void* hq, int T, cudaStream_t st, int tile = 0);
void experts_down(const MxExperts& dn, int ffs, const Job* jobs, const int* njobs, int njobs_cap, const void* hq, float* part, int ps,
                  int T, cudaStream_t st, int tile = 0);
// The same three launches over experts held in two planes (ds41_mxs.cuh; FNX_DS41_MX_SPLIT), with the bits of the ones
// above. A matrix of `blocks` 17-byte blocks becomes its codes, 16 bytes a block, then its scales, a byte a block, in the
// same bytes: mx_split_planes rewrites one out of place, mx_join_planes turns it back. gu, dn: experts_gu's and
// experts_down's (16-byte aligned experts). xq, xd: x's split twin (HcRead::tq, td). picks: the picks gu_f32, hq and part have room for (hq:
// q8_1_bytes(ffs) a pick, 16-byte aligned, here its int8 rows and then its scales)
void mx_split_planes(const void* src, void* dst, size_t blocks, cudaStream_t st);
void mx_join_planes(const void* src, void* dst, size_t blocks, cudaStream_t st);
// `blocks` 32-value FF blocks of an expert as the CPU pool's packed arena holds them, gate's units, up's and down's, to the planes of gate|up
// and of down. gu or down null: that part is not MXFP4, and not in `packed`
void mx_unpack_planes(const void* packed, int blocks, void* gu, void* down, cudaStream_t st);
void experts_split(const MxExperts& gu, const MxExperts& dn, int ffs, const Job* jobs, const int* njobs, int njobs_cap, int picks,
                   const int8_t* xq, const float* xd, const float* topw, float lim, float* gu_f32, void* hq, float* part, int ps, int T,
                   cudaStream_t st, bool halves = false, bool once = false,   // halves: a warp's sums by halves, all at once in the same trees (FNX_DS41_SUM_HALVES; below too). once: RouteW's
                   bool inside = false);   // gate, up and h in one launch (ds41_guh.cuh; FNX_DS41_H_INSIDE): the same h, and gu_f32 stays as it was
// Its launches by themselves, for a layer whose matrices are of two kinds (ds41_iq.hpp): the same kernels on the same grids. at: whose ep is
// null for a cold expert
void experts_split_gu(const MxExperts& gu, int ffs, const Job* jobs, const int* njobs, int njobs_cap, const int8_t* xq, const float* xd, float* gu_f32, int T,
                      cudaStream_t st);
void experts_split_h(const MxExperts& at, int ffs, const Job* jobs, const int* njobs, int njobs_cap, int picks, const float* topw, float lim,
                     const float* gu_f32, void* hq, cudaStream_t st);
void experts_split_down(const MxExperts& dn, int ffs, const Job* jobs, const int* njobs, int njobs_cap, int picks, const void* hq, float* part, int ps, int T,
                        cudaStream_t st);
// out[t] = sh[t] + sum over row t's picks on the cards (gmask), in pick order (sh null: 0). Rows at their strides
void moe_combine(const float* part, int ps, const unsigned* gmask, const float* sh, int shs, float* out, int os, int T, cudaStream_t st,
                 int topk = TOPK);   // ds41 WP11: topk 6 (the trunk's) or 3 (DSpark's)

// ---------------------------------------------------------------- the shared expert (SPEC 6.2), Q8_0 in the split layout
// The card's FF slice of gate|up stacked (gu: 2 ffs rows of N) and down (dn: N rows of ffs), Q8S as the loader keeps
// dense Q8_0 matrices; every row of the window, weight 1, the same clamp. gu_f32 [T][2 ffs] and hq [T][ffs / 32]
// (q8_1) scratch; out [T] rows at stride os (the card's partial, summed across the cards in the FFN's ring). Three
// launches, the routed experts' kernels on the split layout (run it on the card's second stream beside the router:
// then its scratch is its own, not the routed experts' gu_f32 / hq)
void shared_expert(const Q8S& gu, const Q8S& dn, int ffs, const void* xq, float lim, float* gu_f32, void* hq, float* out, int os, int T,
                   cudaStream_t st, bool halves = false,
                   const int8_t* tq = nullptr, const float* td = nullptr, bool once = false);   // tq, td: x as split rows, which are read in its place (FNX_DS41_SHARED_PLANES); once: with them

// ---------------------------------------------------------------- ds41 WP11: dense Q8_0 projections
// y[t][g nout + o] = W[g nout + o] . x[t][g K .. (g + 1) K) for groups g (a block-diagonal matrix: the output LoRA's
// wo_a; groups 1: a plain projection): W's groups x nout rows of K in the split layout (Q8S, as the loader keeps dense
// Q8_0), x a window's q8_1 rows (row t's blocks at stride xs), y f32 rows at stride ys. Each weight row is read once
// for up to 32 rows (more: once a chunk of 32); a row's result does not depend on T. DSpark's projections and the
// trunk's head on its rows (src/ds41_dspark.cu)
void dense(const Q8S& w, int K, int nout, int groups, const void* xq, int xs, float* y, int ys, int T, cudaStream_t st, bool ahead = false, bool once = false);   // ahead: a step's loads before its sums, the same bits; once: ds41_weights.cuh
// a step of the drafter's chain as k_ds_markov has it (ds41_dspark.cu), four rows of the table at a time (DsScratch::ahead); best: [lanes][blocks]
void draft_step(const uint16_t* w1, const uint16_t* w2, float* logits, int v0, int nv, const int* tok, int L, int i, unsigned long long* best, int blocks, cudaStream_t st, bool once = false);

// ---------------------------------------------------------------- dense projections
// Rows [0, rows) of a Q8_0 matrix over split q8 rows (quantize_rows' twin: row t at xq + t * xs, its scales at
// xd + t * xs / 32), to y[t * ys + row].
struct DenseSeg {
    Q8S w;
    const int8_t* xq;
    const float* xd;
    float* y;
    int rows, cols, xs, ys;
};
constexpr int DENSE_SEGS = 6;
// up to DENSE_SEGS of them in one launch, per_warp (1, 2, 4; 0: by their size) rows a warp: q8s_gemv's bits for each
void dense_rows(const DenseSeg* s, int n, int T, cudaStream_t st, int per_warp = 0, bool halves = false, bool ahead = false, bool once = false);   // ahead: with halves (FNX_DS41_LOADS_FIRST); once: with ahead
// and in spare blocks of the same launch a boundary's mixing numbers (T <= MAXT)
void dense_rows_mixing(const DenseSeg* s, int n, int T, const StageShare& share, const ShareMixing& m, cudaStream_t st, bool halves = false, bool ahead = false, bool once = false);

// ---------------------------------------------------------------- q8_1 rows
// q8_1 rows of n (a multiple of 32) from f32 rows at stride xs (and the split twin when tq is not null; q null: it alone)
void quantize_rows(const float* x, int xs, int n, void* q, int8_t* tq, float* td, int T, cudaStream_t st);
// q8_1 rows of n to f16 (d * q), [T][n]: a prompt chunk's rows for the tensor cores
void q81_f16(const void* q, int n, int T, uint16_t* y, cudaStream_t st);

// ---------------------------------------------------------------- what a file holds
// of w, rows of K values: how long its longest row is (the root of its squares' sum), and its largest element without its sign; infinite where one is not finite. words: two on the card, any. Waits for it
struct MatrixMost { float row = 0, element = 0; };
MatrixMost matrix_most(const Q8S& w, int K, int rows, unsigned* words, cudaStream_t st);

}  // namespace fnx::ds41
