// DSpark, DeepSeek-V4.1-Flash's block drafter, on a card (make FNX_MODEL=ds41; ds41 WP11a). SPEC-DS41 section 10 and the
// official inference/model.py:1022-1159 (DSparkAttention, the Markov and confidence heads, DSparkBlock), 1210-1216 (its
// blocks run with the trunk's embedding and head) and 1277-1285 (forward_spec):
//
//   seed:  every main position p the trunk reads (prompt rows, verify rows): m = rmsnorm(fc [t37; t38; t39], main_norm)
//          from the stream means entering layers 37-39, then each block's ring row fp8(rope_p(kv_norm(wkv m)));
//   draft: from a lane's last position p and its anchor y (the trunk's token at p + 1), the block [y, noise x 4] at
//          positions p + 1 .. p + 5 through three window-only blocks (64 heads over the lane's ring, max(0, p - 127) .. p,
//          and all 5 block rows, unmasked; 128 experts top 3 + the shared one; the trunk's hyper-connections), then
//          h = hc_pre(X, the last FFN's pre), logits = the trunk's head on rmsnorm(h, mtp.2.norm), and token by token the
//          Markov bias W_m2 W_m1[o_i] before each argmax: drafts o_1 .. o_5 and confidence logits
//          conf_i = proj . [h_i; W_m1[o_i]] (sigmoid: the predicted acceptance of o_{i+1}).
//
// sfnx's way, not Maya's (IMPLEMENTERS.md): a draft pass takes several lanes at once, lanes x 5 rows side by side through
// the same kernels as the trunk's window (each weight read once for every lane's rows, each expert once for every row
// that picked it), so the drafts of several conversations cost about one's ("DFlash2 for multiple streams"). The rows
// are lane-major: lane l's block rows at 5 l .. 5 l + 4. Everything is graph-safe: positions, anchors and rings are
// device values; grids depend only on the lane count (a graph a lane count, as the engine's per-lane draft graphs); no
// host sync, allocation or data-dependent launch shape.
//
// Built from the trunk's kernels: hc_boundary / head_collapse (WP7) for the hyper-connections, route with DSpark's 128 /
// top 3 (WP7's router templated), experts_gu / experts_down / shared_expert / moe_combine (WP7), dense (WP7's gate|up
// structure for the projections, Q8_0 in the split layout as the trunk's dense weights), and WP8's rms, rope,
// window_store, attention_window (the window plus the block rows ahead) and output_input. DSpark's own: the embedding
// gather, the row descriptors, the confidence dot and the Markov chain.
//
// One card holds everything here (WP11a; ~9.4 GB with the trunk's head and embedding). The plug-in points for WP11b are
// named where they fall: the stage ring's sum after each sublayer's partial output (attention by output group, the FFN
// by FF slice), the argmax's exchange across the head's vocabulary slices, DSpark's experts in the tier (RouteW::slot_of
// and route's Publish, as the trunk's).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ds41_attn.hpp"
#include "ds41_draft_cards.hpp"
#include "ds41_kernels.hpp"

namespace fnx {
class Gguf;
}

namespace fnx::ds41 {

constexpr int DS_MK_BLOCKS = 160;              // the Markov argmax's blocks over the vocabulary (draft_card_buffers counts them, too)
static_assert(DS_SEED_ROWS <= TMAX && DS_ROWS <= 32, "a pass's rows in one chunk of the dense projections");

// one block's weights on the card
struct DsBlockW {
    const float *attn_norm = nullptr, *q_a_norm = nullptr, *kv_norm = nullptr, *sinks = nullptr, *ffn_norm = nullptr;
    HcMix hc_attn, hc_ffn;           // hc_{attn,ffn}_fn [24][20480], scale [3], base [24] (F32)
    Q8S q_a, q_b, kv, o_a, o_b;      // [1280][5120], [32768][1280], [512][5120], [8192][4096] (8 groups), [5120][8192]
    RouteW router;                   // ffn_gate_inp [128][5120] F32, exp_probs_b, scale 1.5; slot_of null: all in VRAM
    MxExperts gu, dn;                // routed experts: gate|up [2 ffs][160 blocks] an expert, down [5120][ffs / 32] (MXFP4)
    Q8S sh_gu, sh_dn;                // the shared expert: gate|up [2 ffs][5120], down [5120][ffs]
    float lim_exp = 10, lim_sh = 10; // SwiGLU clamps (Plan::ds_clamp_exp / ds_clamp_shexp)
};
struct DsparkW {
    DsBlockW blk[DS_BLOCKS];
    Q8S fc;                                           // main_proj [5120][15360]
    const float *enc_norm = nullptr, *out_norm = nullptr, *conf = nullptr;   // main_norm, mtp.2.norm, conf_proj [5376]
    const uint16_t *markov_w1 = nullptr, *markov_w2 = nullptr;              // BF16 [129280][256]: the embed and the head
    Q8S head;                                         // the trunk's output.weight rows [v0, v1)
    int v0 = 0, v1 = VOCAB;
    const void* embd = nullptr;   // the trunk's token_embd, Q8_0 rows as the GGUF holds them: device or mapped host memory
    int ffs = FF;                 // the experts' and shared expert's FF slice here (WP11a: all of it)
    bool mx_split = false;        // the routed experts in two planes (mx_split_planes): the FFN runs experts_split
    float eps = 1e-20f, hc_eps = 1e-6f;
};

// a lane's DSpark state: one ring of DS_RING window records a block (ds41_attn::Window, the trunk's format: FP8 codes
// and a power-of-two scale a 32 values); slot = position % DS_RING
struct DsLane {
    ds41_attn::Window* ring[DS_BLOCKS] = {};
};
// a draft request (device memory): the lane (index into the lanes table), its last main position (seeded) and anchor
struct DsReq {
    int lane = 0, pos = 0, anchor = 0;
};
// a seed row (device memory): the lane and the position whose taps the row carries
struct DsSeedRow {
    int lane = 0, pos = 0;
};

// The scratch of a card's draft passes (one stream's: every pass on it reuses it), carved from one allocation the
// engine accounts like its other buffers (dspark_scratch_bytes()); dspark_prepare once before the first pass (a host
// sync: outside a capture). After a pass: drafts / conf in the caller's buffers, and here h [DS_ROWS][N] (the rows' h
// before the norm), logits [DS_ROWS][v1 - v0] (biased by the Markov head), topi [DS_BLOCKS][DS_ROWS][DS_TOPK] (each
// block's picks) for tests and WP11b's candidates
struct DsScratch {
    float *hc = nullptr;                  // hc_boundary's scratch (hc_scratch_floats(TMAX))
    float *hc_solo = nullptr;             // another, for a pass with the card to itself: a grid keeps a counter of its own
    unsigned* err = nullptr;              // hc barrier timeouts (bit 4)
    float *R = nullptr, *mix = nullptr, *emb = nullptr, *x = nullptr, *y = nullptr;
    void* xq = nullptr;
    int8_t* xq8 = nullptr;                // xq's split twin (experts_split's input)
    float* xqd = nullptr;
    float *qr = nullptr, *q = nullptr, *o = nullptr, *kv = nullptr, *part = nullptr, *z = nullptr;
    void *qrq = nullptr, *oq = nullptr, *zq = nullptr;
    ds41_attn::Row *qrow = nullptr, *arow = nullptr, *srow = nullptr;   // [DS_BLOCKS][DS_ROWS] (srow: [DS_BLOCKS][DS_SEED_ROWS])
    // the router and experts
    float *rlogits = nullptr, *topw = nullptr;
    int *topi = nullptr, *njobs = nullptr, *ncpu = nullptr;
    Job* jobs = nullptr;
    unsigned *gmask = nullptr, *counter = nullptr;
    float *egu = nullptr, *epart = nullptr, *sgu = nullptr, *sh = nullptr;
    void *ehq = nullptr, *shq = nullptr;
    // the head and the Markov chain
    float *h = nullptr, *conf_h = nullptr, *logits = nullptr;
    unsigned long long* best = nullptr;   // [DS_LANES][DS_MK_BLOCKS]: (value, index) as an ordered key
    int* tok = nullptr;                   // [DS_LANES]: each lane's current token o_i
    // the seed
    void *tq = nullptr, *mq = nullptr;
    float *m = nullptr, *skv = nullptr;
    bool ahead = false;   // the matrices and the chain with a step's loads ahead of its sums (FNX_DS41_DRAFT_AHEAD): the same bits
    bool once = false;    // ... and their weights read once (ds41_weights.cuh)
    bool newer = false;   // the boundaries and the experts by the windows' newer kernels (FNX_DS41_DRAFT_FAST=3): the same bits. egu stays as it was then
};
size_t dspark_scratch_bytes(int nvocab = VOCAB);
DsScratch dspark_scratch(void* base, int nvocab = VOCAB);
// zeroes the router's counter and the error word, prepares the boundary's grid (hc_prepare) and WP8's tables (init)
void dspark_prepare(const DsScratch& s);

// Seed the rings: T rows (1..DS_SEED_ROWS) of taps [T][DS_TAP_W] (each row's three stream means side by side) at their
// lanes and positions. The engine seeds every row the trunk reads (prompt rows: the last 128 suffice; verify rows: all,
// rejected ones too, as a ring of 256 slots keeps a rejected row out of every later window until its position is read
// again)
void dspark_seed(const DsparkW& w, const DsLane* lanes, const DsSeedRow* rows, int T, const float* taps, const DsScratch& s, cudaStream_t st);
// Draft L lanes (1..DS_LANES) at once: drafts [L][5] (o_1 .. o_5), conf [L][5] (the confidence logits). Each lane's
// position must be seeded; its block rows are written to its rings at pos + 1 .. pos + 5 (positions a verify reads
// again, which reseeds them)
void dspark_draft(const DsparkW& w, const DsLane* lanes, const DsReq* reqs, int L, int* drafts, float* conf, const DsScratch& s,
                  cudaStream_t st);
// the draft's steps, for a split pass (WP11b) and tests: the rows and embeddings, one block, the head and the chain
void dspark_rows(const DsparkW& w, const DsLane* lanes, const DsReq* reqs, int L, const DsScratch& s, cudaStream_t st);
void dspark_block(const DsparkW& w, int b, int L, const DsScratch& s, cudaStream_t st);
// a block's halves: the attention boundary (the block before's FFN output folded in) and the attention, its output in
// the scratch's y; then the FFN boundary (y folded in), the router, the experts and the shared expert, their sum in y.
// Between them, a split pass (WP11b) sums y across the stage's cards
void dspark_attention(const DsparkW& w, int b, int L, const DsScratch& s, cudaStream_t st);
void dspark_ffn(const DsparkW& w, int b, int L, const DsScratch& s, cudaStream_t st);
void dspark_head(const DsparkW& w, int L, int* drafts, float* conf, const DsScratch& s, cudaStream_t st);
void dspark_score(const DsparkW& w, int L, int* drafts, float* conf, const DsScratch& s, cudaStream_t st);   // its second half: the head on the scratch's xq, and the chain
// the head's Markov chain alone, from the scratch's logits, conf_h and tok (each lane's anchor): 5 steps of the bias
// and argmax over the vocabulary slice, then the pick (and the confidence) a lane
void dspark_chain(const DsparkW& w, int L, int* drafts, float* conf, const DsScratch& s, cudaStream_t st);

// The same pass with its head and chain over the stage's cards (ds41_draft_cards.hpp). On the drafter's card: dspark_front, its blocks and what the confidences need, then dspark_share, the rows to score and the words before
// to every card; and on every card dspark_part, once all have come so far.
struct DsPart {
    Q8S head;                             // the trunk's output.weight rows [v0, v0 + nv)
    int v0 = 0, nv = 0;
    const uint16_t* w2 = nullptr;         // [nv][256]: those words' rows of the chain's second table
    void* xq = nullptr;                   // [DS_ROWS][Q8_ROW]: the rows to score
    float* logits = nullptr;              // [DS_ROWS][nv]
    unsigned long long* best = nullptr;   // [DS_LANES][DS_MK_BLOCKS]
    int* ids = nullptr;                   // [DS_LANES]: 0, 1, .. (a lane's row in meet.e, for the chain's step)
    unsigned* pass = nullptr;             // the pass's number, on this card
    DsMeet meet;
};
void dspark_end(const DsparkW& w, int L, const DsScratch& s, cudaStream_t st);   // dspark_front's last step: the rows to score and the confidences' h part
void dspark_front(const DsparkW& w, const DsLane* lanes, const DsReq* reqs, int L, const DsScratch& s, cudaStream_t st);
void dspark_share(const DsparkW& w, const DsPart* parts, int count, int L, const unsigned* pass, const DsScratch& s, cudaStream_t st);   // parts[0]: this card's
void dspark_part(const DsPart& p, int L, const float* conf, const float* conf_h, int* drafts, float* confo, cudaStream_t st);              // conf .. confo: null but on the drafter's card

void dspark_meets(const DsPart& p, int L, cudaStream_t st);   // the five comparisons and the draft's end alone, over whatever keys there are: for their time

// The attention by groups of heads. Its q_b, its score and its o_a go by whole groups of eight heads, no sum over them, so whoever runs a group makes the same bits of it: a share is some groups' rows of the weights, as they
// lie on its card, and room for what comes in between.
struct DsHeads {
    int g0 = 0, g1 = 0;                   // the groups [g0, g1) of NGRP
    struct { Q8S q_b, o_a, o_b; const float* sinks = nullptr; } blk[DS_BLOCKS];   // o_b: these groups' columns of it (dspark_attention_share alone reads it)
    float *q = nullptr, *o = nullptr, *part = nullptr;   // [T][its heads][512] twice, part_floats(T, its groups)
    void* oq = nullptr;
    bool once = false;
};
// `rows` rows of `bytes` from one place to another, on this card or a peer's (whole 16 bytes everywhere): 16 bytes a thread, neighbours side by side
void dspark_rows_over(void* to, size_t to_bytes, const void* from, size_t from_bytes, size_t bytes, int rows, cudaStream_t st);
DsHeads dspark_heads_of(const DsparkW& w, int g0, int g1, const DsScratch& s);   // of the card that has all of the weights, in the scratch's room
// block b's share: from the packed qr rows (qrq) and the descriptors to the groups' o_a rows, z [T][(g1 - g0) OLR] at stride zs
void dspark_heads(const DsHeads& h, int b, int T, const void* qrq, const ds41_attn::Row* qrow, const ds41_attn::Row* arow, float* z, int zs, cudaStream_t st);
// FNX_DS41_DRAFT_HEADS=2: another card of the stage takes the last four groups of each block of a draft for two or three lanes. What the drafter's card gives it: qrq, the descriptors, and the rows of each lane's ring that the
// block reads, into the same slots of a ring there. Nothing stays from one block to the next.
constexpr int HELP_ROWS = 3 * DS_BLOCK, HELP_G0 = NGRP / 2, HELP_WINDOW = 128 + DS_BLOCK;
struct DsHelp {
    DsHeads heads;                        // [HELP_G0, NGRP), on the other card
    void* qrq = nullptr;                  // [HELP_ROWS] packed rows of QLR
    ds41_attn::Window* rings = nullptr;   // [3][DS_RING]
    ds41_attn::Row *qrow = nullptr, *arow = nullptr;   // [HELP_ROWS]
    float* z = nullptr;                   // [HELP_ROWS][(NGRP - HELP_G0) OLR]
};
void dspark_attention_in(const DsparkW& w, int b, int L, const DsReq* reqs, const DsHelp& to, const DsScratch& s, cudaStream_t st);    // the drafter's card: up to the rings, and all that the other needs
void dspark_attention_help(const DsHelp& h, int b, int L, float* z, cudaStream_t st);                                                 // the other card: its groups, into z, the drafter's card's scratch
void dspark_attention_out(const DsparkW& w, int b, int L, const DsScratch& s, cudaStream_t st);                                       // the drafter's card, once both halves are there: o_b

// The blocks over the stage's cards (FNX_DS41_DRAFT_EXPERTS, ds41_draft_cards.hpp): each card runs these for itself, with sums over the cards in between (DsBlockSource::split_piece). dspark_ffn runs on a slice as it is: its y
// is the card's part.
constexpr size_t DS_EMBD_ROW = size_t(N) / 32 * 34;
void dspark_rows_given(const DsLane* lanes, const DsReq* reqs, int L, const void* rows, const DsScratch& s, cudaStream_t st);   // dspark_rows with the embedding's rows brought, [L + 1][DS_EMBD_ROW]: the anchors', the noise's
void dspark_attention_none(const DsparkW& w, int b, int L, const DsScratch& s, cudaStream_t st);                               // the boundary, and zeros in y: another card has the attention
void dspark_attention_share(const DsparkW& w, const DsHeads& h, int b, int L, const DsScratch& s, cudaStream_t st);             // FNX_DS41_DRAFT_HEADS=4: the boundary, and in y this card's groups' part of the attention
// What every card of such a draft starts from, handed out by the card that has the tables whole: where the requests are on that card alone, as it has counted a window's kept words itself (DsBlockSource::follow). By card of the
// stage, the first is this one: the rows of dspark_rows_given, the chain's first rows [L][DS_MARKOV], the requests [L] (null: it has them)
struct DsHandOut {
    void* rows[MEET_CARDS] = {};
    uint16_t* e[MEET_CARDS] = {};
    DsReq* reqs[MEET_CARDS] = {};
};
void dspark_hand_out(const DsparkW& w, const DsHandOut& to, int count, const DsReq* reqs, int L, cudaStream_t st);
void dspark_spread(const ds41_attn::Window* own, ds41_attn::Window* const* others, int count, const DsSeedRow* rows, int T, cudaStream_t st);   // what a seed has written, into the other cards' rings, too

// Host: f32 rows to Q8_0 as ggml quantizes them (d = amax / 127 rounded to f16, q = round(x / d)), the GGUF's blocks
void quantize_q8_0(const float* x, int64_t n, uint8_t* out);
// The DSpark weights uploaded whole to the current card (WP11a's test and WP11b's starting point): dense matrices as
// Q8_0 in the split layout (BF16 / F16 / F32 requantized, a Q8_0 file's taken as it is), F32 kept, the experts as the
// file holds them (gate|up stacked an expert), the Markov head BF16; and from the main GGUF the trunk's head
// (output.weight) and token_embd (a device copy); the SwiGLU clamps from the file's dflash.swiglu_clamp_* (the contract
// pins every key). keep_q8: the requantized matrices' Q8_0 rows also kept on the host (q8_host by tensor name), for a
// reference that computes with exactly the card's weights. mx_split: the experts turned to two planes on the card
// Of the experts, routed and shared, the 32-column blocks [b0, b1); rest: with the attention, the seed, the head and the tables, which one card has whole
struct DsCut {
    int b0 = 0, b1 = FFB;
    bool rest = true;
    bool whole() const { return b0 == 0 && b1 == FFB; }
};
struct DsparkDev {
    DsparkW w;
    size_t bytes = 0;
    std::map<std::string, std::vector<uint8_t>> q8_host;
    DsparkDev(const Gguf& dspark, const Gguf& main, bool keep_q8 = false, bool mx_split = false, const DsCut& cut = {});
    ~DsparkDev();
    DsparkDev(const DsparkDev&) = delete;
    DsparkDev& operator=(const DsparkDev&) = delete;

   private:
    int device_ = -1;
    std::vector<std::shared_ptr<void>> allocs_;
    void* dev(size_t bytes);
};

}  // namespace fnx::ds41
