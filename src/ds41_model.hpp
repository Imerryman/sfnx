// DeepSeek-V4.1-Flash-1214 (GGUF architecture "deepseek41", its draft "dflash"; make FNX_MODEL=ds41): its shapes, the
// attention layout of its blocks as the GGUF gives it, the tensors the engine is written for and the files they come
// from, and what each card holds. The model as the official code computes it (deepseek-ai/DeepSeek-V4.1-Flash-1214,
// inference/model.py and engram.py):
//
//   40 blocks on a residual of 4 streams of N (hyper-connections: each sublayer reads a mix of the streams from 24
//   numbers of the RMS-normed 20480-vector, their 4x4 part made doubly stochastic by 20 Sinkhorn rounds).
//   Attention: 64 query heads over one 512-wide row a token that is both K and V (its last 64 dims rotary), a q LoRA of
//   1280, a learned sink a head, the output through 8 groups of a rank-1024 LoRA (8 heads a group). Every block
//   attends to a raw window of 128; blocks 2-39 also to at most 512 compressed rows an indexer (32 heads x 128) picks:
//   2:1 pooled rows made at the K/V sources 2, 8 and 14 (read by 2-19), a row a token made at 20 (read by 20-39). The
//   index sources 2, 8, 14, 20, 24, 28, 32 and 36 pick for themselves and the blocks after them; 20 also keeps 2048
//   candidate blocks of 8 rows, within which 24-36 pick.
//   MoE: 384 MXFP4 experts, 6 a token by sqrt(softplus) scores plus a bias, their weights normalized and x1.5, SwiGLU
//   clamped at 10; one shared expert. Engram (the GGUF's ple.* keys) before blocks 1 and 14: 24 rows of 256 a token
//   from hashed 2- to 4-grams of compressed token ids, projected to 4 keys and a value, gated a stream.
//   DSpark (its own GGUF): 3 window-only blocks with 128 experts (3 a token) drafting blocks of 5, fed the stream means
//   entering layers 37-39; it runs with the trunk's embeddings and head.
//
// The CPU contract is checked by ds41_probe and ds41_contract_test. The stage loader below uploads the checked
// slices; ds41_load_test copies samples back against the mapped files and reports the allocation plan.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ds41_lanes.hpp"
#include "gguf.hpp"
#include "gguf_layout.hpp"
#include "numa_arena.hpp"

namespace fnx::ds41 {
struct Runtime;
class Fp8Engram;
struct Fp8EngramRow;

constexpr int N = 5120, HC = 4, D = N * HC, VOCAB = 129280, NL = 40;
constexpr int IMAGE_ID = 129264, IMAGE_CACHE_BIT = 1 << 30;
constexpr bool image_cell(int id) { return id >= IMAGE_CACHE_BIT; }
constexpr int NQH = 64, HD = 512, NROPE = 64, QLR = 1280;     // query heads over one K=V row of 512 (its last 64 rotary); q LoRA rank
constexpr int NGRP = 8, GRP_H = NQH / NGRP, OLR = 1024;       // the output LoRA's groups (8 heads each) and rank
constexpr int WIN = 128;                                      // the raw window
constexpr int NEXP = 384, TOPK = 6, FF = 2304, FFB = FF / 32;  // experts, picks a token, the experts' (and shared expert's) FF, its 32-value blocks
constexpr int IDX_H = 32, IDX_D = 128, IDX_TOP = 512;         // the indexer: heads, key width, rows picked
constexpr int CAND_TOP = 2048, CAND_BLOCK = 8;                // the candidate source's blocks kept, rows a block
constexpr int HC_MIX = (2 + HC) * HC, SINKHORN = 20;          // a sublayer's mixing numbers (pre 4, post 4, comb 16); Sinkhorn rounds
constexpr int EG_LAYERS = 2, EG_NGRAM = 4, EG_HEADS = 8;      // Engram: its layers, n-grams up to 4 (orders 2-4), heads an order
constexpr int EG_COLS = (EG_NGRAM - 1) * EG_HEADS, EG_DIM = 256;   // 24 rows of 256 a token a layer
constexpr int EG_IDS = 99092;                                 // compressed token ids (engram.token_map's range)
constexpr int64_t EG_PRIME_FROM = 16000000;                   // engram.vocab_size: the head sizes are the primes from here
constexpr int DS_BLOCKS = 3, DS_BLOCK = 5, DS_NEXP = 128, DS_TOPK = 3, DS_MARKOV = 256, DS_NOISE = 128799;
constexpr int DS_TARGET0 = 37, DS_TAPS = 3, DS_TAP_W = DS_TAPS * N;
constexpr int DS_ROWS = DS_LANES * DS_BLOCK, DS_RING = 256, DS_SEED_ROWS = 64;
constexpr size_t DS_WINDOW_BYTES = 544;
constexpr int NRATIO = NL + DS_BLOCKS;                        // compress_ratios: the trunk's and DSpark's blocks
constexpr int64_t EXPERT_BYTES = 3LL * N * FF / 32 * 17;      // one routed expert (gate, up, down) in MXFP4: 18.8 MB
static_assert(FF % 32 == 0 && NQH % NGRP == 0 && NQH * HD / NGRP == 4096, "the shapes the splits are written for");

// A block's attention, from the GGUF's compress_ratios and source layers: it reads the compressed rows (and index
// keys) of the latest K/V source at or below it and attends over the picks of the latest index source (the official
// SharedAttentionRuntime)
struct Block {
    int ratio = 0;           // 0: the raw window only (rope theta 10000); 2: plus 2:1 pooled rows; 1: plus a row a token (2 and 1: theta 160000 with YaRN)
    int kv_src = -1;         // the block whose compressed rows it reads
    int idx_src = -1;        // the block whose picks it attends over
    bool kv_own = false;     // kv_src is itself: it runs the compressor (gated when ratio 2) and makes the index keys
    bool idx_own = false;    // idx_src is itself: it scores its own picks
    bool cand_src = false;   // keeps the candidate blocks (layer 20)
    bool cand_use = false;   // picks only within the candidate source's blocks (24, 28, 32, 36)
    int engram = -1;         // the Engram table read before it: 0 layer 1's, 1 layer 14's; -1 none
};

// The files and what each brings. main: the GGUF, a split set of which some shards may be absent when their tensors
// come from another file (our Q4 set lacks shard 8, its Engram table). engram: the Engram table's file, a donor (a
// split set whose other shards hold another quant's weights, never read). dspark: the draft's GGUF (architecture
// dflash), its tensors its own (block names restart at 0)
enum class Role : uint8_t { MAIN, ENGRAM, DSPARK };
struct RoleInfo {
    Role role = Role::MAIN;
    std::vector<FileDesc> files;
    std::vector<int> absent;   // shard numbers (1-based, as file names count them) of the set not given
    int64_t missing = 0;       // the set's tensors not in the files given
    size_t tensors = 0, bytes = 0;
};

// The Engram table: Maya's two per-layer tables (blk.1 / blk.14.engram_embd, each layer's rows from 0; the Engram
// file) or Unsloth's one table of both layers' rows back to back (per_layer_token_embd, the GGUF's global head
// offsets; the main set's shard 8, or that shard as the Engram file). Rows are read from the disk and dequantized on
// the host (Q6_K: 210 bytes a row, Q8_0: 272)
struct EngramTable {
    Role from = Role::ENGRAM;
    bool per_layer = true;
    uint32_t type = 0;                  // both per-layer tables' (the contract refuses two formats)
    int64_t rows[EG_LAYERS] = {0, 0};   // each layer's rows (per_layer), or both in rows[0]
    size_t bytes = 0;
    bool fp8 = false;
};

// dev is the CUDA logical ordinal. The original four/six use the box map.
// Eight-card planning takes a separate, ordered inventory from the loader.
struct Card {
    int dev = 0, node = 0;
    size_t vram = 0;
};
std::vector<Card> box_cards();
std::vector<Card> example_eight_cards();  // CPU tools only, four 32 GiB then four 16 GiB

// A stage of the pipeline: its cards (the box's, in order) and its first layer; it runs to the next stage's first
// layer, the last to NL and the head
struct StageSpec {
    int cards = 0, lo = 0;
};
// Four cards run [0, l0), then the remaining two or four run [l0, NL) and the head.
// A single group of four runs the entire model.
std::vector<StageSpec> stages_for(int ncard, int l0);
constexpr int L0_DEFAULT = 27;   // the map's first split (the probe prints 25-30; the first window measures)

// What a card would keep beside the weights until the engine measures its own (the map's §6.6 estimates, GB): decode
// buffers 0.6, the prompt path 1.8 on a 32 GB card and 1.5 on a 16 GB one (1.9 on a later stage's: the head's buffers),
// the K/V pool 1.0 (0.6 on a later stage, which keeps only layer 20's compressed rows), the arena's reserve 0.5; of a
// card's memory 31.2 GiB (32 GB) / 15.2 GiB (16 GB) are usable past the CUDA context, cuBLAS and the graphs
size_t usable_vram(const Card& c);
size_t keep_estimate(const Card& c, bool later_stage);

// One card's share. Attention by output group (its query heads' q_b rows, its groups' o_a rows and o_b columns), the
// shared expert and every resident routed expert by 32-value FF block, the vocabulary on the last stage's cards; the
// rest of a layer (the K/V row, the compressor and indexer, the router, the norms and the mixes) copied to every card
// of the stage. The FF blocks follow each card's room for experts (choose_ff_split's rule (b), src/ff_split.hpp on the
// prod line: blocks in proportion to the memory past the fixed weights, as a stage's experts never all fit)
struct CardPlan {
    int dev = 0, node = 0, stage = 0;
    int g0 = 0, g1 = 0;       // output groups [g0, g1): query heads [GRP_H g0, GRP_H g1)
    int fb0 = 0, fb1 = 0;     // FF blocks [fb0, fb1)
    int v0 = 0, v1 = 0;       // output rows (0, 0 off the last stage)
    size_t vram = 0, usable = 0, keep = 0;
    size_t copied = 0;        // the stage's copied tensors (the Engram projections among them)
    size_t sliced = 0;        // its slices: attention groups and the shared expert's blocks
    size_t head = 0;          // the output rows and norm
    size_t expert = 0;        // one routed expert's slice here (the mean of its stage's layers, where the file's differ in size: expert_bytes())
    int64_t room = 0;         // routed experts whose slices fit beside the weights and keep
    size_t dense() const { return copied + sliced + head; }
};
struct StagePlan {
    int lo = 0, hi = 0, card0 = 0, ncard = 0;
    bool head = false;
    // what crosses with the rows from the stage before: the compressed rows and index keys of K/V sources before lo
    // that its blocks read, the picks of index sources before lo its blocks attend over, and the candidate blocks
    std::vector<int> rows_from, picks_from;
    bool candidates = false;
    int64_t experts = 0;      // its layers' routed experts
    int64_t resident = 0;     // those in VRAM: the fewest its cards have room for (an expert runs on the GPU only when every card holds its slice)
};

struct Plan {
    std::vector<Block> blocks;     // the trunk's
    std::vector<cpu::LayerKinds> kinds;   // its routed experts' types, by block: MXFP4, or the i-quants of src/iq_units.hpp
    std::vector<int> ratios;       // compress_ratios: the trunk's blocks, then DSpark's
    float eps = 0, hc_eps = 0;     // the RMS norms' (1e-20: statistics in f32), the hyper-connections' Sinkhorn
    float expert_scale = 0;
    std::vector<float> clamp_exp, clamp_shexp;   // SwiGLU clamps a block, routed and shared
    double rope_base = 0, crope_base = 0;        // window-only blocks' theta; compressed blocks' (with YaRN)
    double yarn_factor = 0, yarn_beta_fast = 0, yarn_beta_slow = 0;
    int yarn_orig = 0, ctx_train = 0;
    int vision_card = -1;     // re-apportion this card's stage after reserving room for the encoder
    // Engram: 4 multipliers a layer, 24 head sizes (primes) and offsets (into both tables back to back) a layer
    std::vector<int64_t> eg_mult, eg_vocab, eg_off;
    int eg_pad_token = 0;          // engram.pad_token_id (2, not the tokenizer's pad 1): its compressed id pads the n-grams
    EngramTable engram;
    std::vector<RoleInfo> roles;   // the files given, main first
    bool vtq_source = false;   // official-checkpoint stream encoder GGUF metadata and tensor names
    bool dspark = false;
    size_t dspark_dense = 0, dspark_experts = 0;   // its weights (placed by WP11)
    size_t dspark_device_weights = 0;             // bytes requested by cudaMalloc, after dense Q8 conversion
    std::vector<float> ds_clamp_exp, ds_clamp_shexp;   // ds41 WP11: DSpark's SwiGLU clamps a block, routed and shared
    std::vector<StagePlan> stages;
    std::vector<CardPlan> cards;
    cpu::LayerKinds kinds_of(int l) const { return kinds.empty() ? cpu::LayerKinds{} : kinds.at((size_t) l); }
    std::string pattern() const;   // a letter a block: . window only, K K/V and index source, C also the candidate source, I index source, r reads its sources'
    std::string ratio_row() const; // compress_ratios, a digit a block
};

// The plan for the files and stages; throws one std::runtime_error listing every way they differ from what the ds41
// engine is written for: a key it does not read or a value it is not written for, a tensor missing, of another type
// or shape, or one it does not know, a file set missing what no other file gives, an Engram table that is not the one
// the main GGUF's hash describes, a DSpark of another checkpoint, a card count or stage it cannot run
Plan plan(const Layout& main, const Layout* engram, const Layout* dspark, const std::vector<StageSpec>& stages,
          const std::vector<Card>& eight = {}, bool fp8_engram = false);
// Resolve the same hash parameters from the metadata shard alone for the CPU checker.
Plan engram_metadata_plan(const Layout& core);

// A routed expert of block l as the cards and the CPU's RAM keep it (iq::slot says where its pieces lie), whole and a card's slice of it.
size_t expert_bytes(const Plan&, int l);
size_t expert_bytes(const Plan&, int l, const CardPlan&);
size_t vtq_arena_extra_bytes(int parts);   // duplicated down blocks per expert across the pool parts
bool experts_mxfp4(const Plan&);   // all of them
bool stage_vtq(const Plan&, const StagePlan&);
bool experts_vtq(const Plan&);     // any VTQ layer

// Each stage has its own ring.
constexpr bool ncard_ok(int n) { return n == 4 || n == 6 || n == 8; }

}  // namespace fnx::ds41

namespace fnx::ds41 {
// WP6 supplies a total order of (layer, expert), hottest share per byte first.
// Empty uses expert-major, then layer order to spread slots across all layers.
struct ExpertId {
    int layer, expert;
};
struct Slice {
    std::string name;
    int layer = -1, expert = -1;
    int r0 = 0, rows = 0, c0 = 0, cols = 0;
    size_t bytes = 0;              // as it lies on a card, in this type:
    uint32_t type = 0;             // Q8_0 for every dense matrix, whatever the file has it in; else the file's
    bool stack_shared_up = false;  // a shared gate followed by its up slice
};
struct Memory {
    size_t weights = 0, experts = 0, pages = 0, rings = 0, staging = 0, scratch = 0, padding = 0;
    size_t total() const { return weights + experts + pages + rings + staging + scratch + padding; }
};
// One init-time policy for plan and upload. The target already reserves its own graph/mapping headroom.
constexpr size_t DS_GRAPH_MARGIN = size_t(448) << 20;
struct DraftPlacement {
    int owner = -1, tap_card = -1;
    size_t weights = 0, buffers = 0;
    size_t part = 0;   // FNX_DS41_DRAFT_CARDS=1: what each other card of the last stage keeps free for its part of the head and the chain
    bool enabled() const { return owner >= 0; }
    size_t reserve() const { return enabled() ? weights + buffers + DS_GRAPH_MARGIN : 0; }
};
int dspark_owner(const char* setting, bool enabled, int ncard, int head_lead);
size_t dspark_buffer_bytes(int lanes, size_t scratch_bytes);
DraftPlacement dspark_placement(const Plan&, int owner, int lanes, size_t scratch_bytes);
struct LoadPlan {
    Plan model;
    int context = 0, lanes = 0;
    int pool = 0;             // positions all lanes' pages hold together (pool_positions)
    DraftPlacement draft;
    std::vector<Memory> memory;
    std::vector<std::vector<Slice>> slices;
    std::vector<std::vector<char>> resident;  // [NL][NEXP], common to every card of a stage
};
int load_context();   // the context load_plan sizes for when it is given none (set_split_context)
// What the lanes' compressed rows and index keys have room for, in positions: every lane's whole context, or with
// FNX_DS41_POOL_POSITIONS=N as many as that for all of them, taken by a page as a lane grows. A position takes 890 bytes on a card
// of the first stage and 356 on one of the last: six lanes of 128K are 700 MB of each first-stage card in full, 117 for one's worth.
constexpr int PAGE_POSITIONS = 512;
int pool_positions(int context, int lanes);
LoadPlan load_plan(const Plan&, const Gguf&, int context = 0, int lanes = 0, const std::vector<ExpertId>& ranked = {});
enum class DeviceStaging { keep, omit_for_ordinary_pool };
// FNX_DS41_COMPACT=1 (the full CPU pool with ordinary prefill): what an Engine's windows take on a card, counted by the
// walk that hands the buffers out, in place of the fixed reservations below. Those keep room for 4,096-row prompt chunks,
// a copy cache and staging that this profile has no code for: 1.3-2.6 GB of scratch a card, of which it used 20-60 MB.
struct WindowBytes {
    size_t scratch = 0, ring = 0;
};
using WindowNeed = std::function<WindowBytes(const CardPlan&, const StagePlan&)>;
// An expert lies on all of a stage's cards, so the card that holds the fewest slices says how many the stage has. Its FF blocks were given out
// by each card's free VRAM, once and rounded; this moves one at a time from card to card for as long as that makes the tightest card's
// count larger. On the six cards: from 19, 28, 13, 12 blocks and 3,873 experts to 19, 29, 12, 12 and 3,975. holds: the experts a card
// has room for with so many blocks of each.
void ff_refine(std::vector<int>& blocks, const std::function<int64_t(int card, int blocks)>& holds);
DeviceStaging device_staging_plan(const char* setting, bool full_cpu_pool, const char* prefill);
LoadPlan load_plan(const Plan&, const Layout&, int context = 0, int lanes = 0, const std::vector<ExpertId>& ranked = {},
                   int draft_owner = -1, size_t draft_scratch = 0, DeviceStaging staging = DeviceStaging::keep, const WindowNeed& need = {});
// Diagnostic prefix on two physical cards. It retains the checked model contract,
// but recomputes every byte count for this split before the ordinary loader runs.
Plan prefix_plan(const Plan&, const Gguf&, int hi, int cut=0, bool one=false);
// Borrowed mappings: the Gguf objects must outlive this view. No table pages are faulted at construction.
struct EngramView {
    explicit EngramView(const Plan&, const Gguf& main, const Gguf* donor);
    EngramView(const Plan&, std::vector<int64_t> map, std::shared_ptr<const Fp8Engram>);
    const uint8_t* row(int layer, int head, int64_t index) const;
    Fp8EngramRow fp8_row(int layer, int head, int64_t index) const;
    int64_t row_index(int layer, int head, int64_t index) const;
    std::shared_ptr<const Fp8Engram> fp8;
    const Tensor* tables[EG_LAYERS] = {};
    int64_t offsets[EG_LAYERS * EG_COLS] = {}, sizes[EG_LAYERS * EG_COLS] = {};
    std::vector<int64_t> token_map;   // a compressed id for each token: a MiB, read from the file once

private:
    void set_rows(const Plan&, int layer, int64_t rows);
};
struct ColdRange {
    int layer, expert, matrix, shard;
    uint64_t offset;
    size_t bytes;
};
std::vector<ColdRange> cold_ranges(const LoadPlan&, const Gguf&, int stage);
}  // namespace fnx::ds41

#include <memory>
namespace fnx::ds41 {
// An expert whose matrix begins with 4 KB of zeros was never written: a copy with holes in it, or a stand-in for tests.
bool expert_empty(const Tensor&, int e);
int empty_experts(const Plan&, const Gguf&);   // of the plan's layers, by their gates
// Where expert e of a matrix begins. FNX_DS41_EMPTY_EXPERTS=1, for a stand-in: the next one of the layer that is there takes an empty one's place, so
// that kernels, moves and RAM have real weights to work on. What such a load says is not the model's.
const uint8_t* expert_at(const Tensor&, int e);
// A dense matrix's slice as Q8_0, which is what the projections multiply: the file's own blocks, or its values (Q6_K, BF16, F16, F32) rounded as
// ggml's quantize_row_q8_0 does. A block of 32 is rounded by itself: a slice has the blocks that the whole row would have.
std::vector<uint8_t> dense_slice(const Tensor&, const Slice&);
// An i-quant expert matrix's slice in the layout of src/iq_units.hpp: its FF blocks' units, down's D-blocks behind them.
std::vector<uint8_t> iq_slice(const Tensor&, const Slice&);
// A card's slice of an expert as the loader uploads it: gate, up and down one after another (iq::slot), an MXFP4 matrix in the file's blocks.
std::vector<uint8_t> expert_on_card(const Plan&, const Gguf&, const CardPlan&, int l, int e);
struct DeviceTensor {
    Slice slice;
    uint32_t type = 0;
    void* p = nullptr;  // F32, or an expert's; null for Q8_0
    void* q = nullptr;  // Nano's split Q8_0: codes, then separate f16 scales
    void* d = nullptr;
};
// The allocator reserves arena space and the uploader consumes host bytes before it returns.
// Both named views borrow the same pair of code/scale planes, with gate rows first.
std::array<DeviceTensor, 2> load_shared_q8(const Tensor& gate, const Slice& gs, const Tensor& up, const Slice& us,
                                          const std::function<void*(size_t)>& reserve,
                                          const std::function<void(void*, const void*, size_t)>& upload);
struct DeviceExpert {
    int layer, expert;
    void* gu;    // gate | up, contiguous MXFP4 rows (same slice width), or iq::slot's gate and up units
    void* down;  // MXFP4 column slice, row-major [N][local FF/32][17], or its down units and D-blocks
    cpu::LayerKinds kinds;   // its layer's; of a free slot, whose layers' experts it takes
};
struct LoadedCard {
    int logical = 0, device = 0;
    Memory memory;
    size_t free_before = 0, free_after = 0;
    void *pages = nullptr, *rings = nullptr, *staging = nullptr, *scratch = nullptr;
    std::vector<DeviceTensor> tensors;
    std::vector<DeviceExpert> experts;
    std::vector<int> slot_of;  // [NL*NEXP], -1 for cold or another stage
    void* arena = nullptr;
    size_t used = 0;
    std::vector<void*> allocations;
};
// Validate the combined view before ordinary window setup can capture it.
void require_shared_q8_stack(const LoadedCard&, const DeviceTensor& gate, const DeviceTensor& up, int layer, int row0, int rows);
class CardLoader {
   public:
    // ds41 WP9d: stage=-1 loads every stage in logical card order.
    CardLoader(const LoadPlan&, const Gguf&, int stage, const std::vector<int>& devices);
    ~CardLoader();
    CardLoader(const CardLoader&) = delete;
    CardLoader& operator=(const CardLoader&) = delete;
    void verify(const Gguf&) const;
    std::vector<LoadedCard> cards;

   private:
    bool vtq_source_;
    void release() noexcept;
};
std::unique_ptr<cpu::NumaArena> fill_cold(const LoadPlan&, const Gguf&, int stage, const std::vector<int>& nodes, bool pack8 = false,
                                          const std::vector<std::vector<int>>& also = {});   // also: residents of each layer that are in RAM too
}  // namespace fnx::ds41
