// DeepSeek attention, SPEC-DS41 sections 4 and 14. All pointers are device pointers.
#pragma once
#include "ds41_turns.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace fnx::ds41_attn {
constexpr int HD = 512, ID = 128, TOP = 512, CAND = 2048, PAGE = 256, SPLIT = 8;
constexpr int PARTS = 10;   // the splits a query's part of attention() has room for: SPLIT, or the fast kernels' 2 + 8
// E2M1 nibbles (adjacent even/odd values), followed by unsigned scale codes.
struct Compressed {
    uint8_t code[256], scale[32];
};
struct IndexKey {
    uint8_t code[64], scale[4];
};
// Window E4M3 codes plus signed base-2 exponents, one per 32 values.
struct Window {
    uint8_t code[512];
    int16_t scale[16];
};
static_assert(sizeof(Compressed) == 288 && sizeof(IndexKey) == 68 && sizeof(Window) == 544);
// A descriptor per query; descriptors of one lane share storage. Page table indices
// are compressed-row indices / PAGE, independent of the window position.
// ring_slots >= 128 + maximum simultaneous lane rows (256 for decode).
// Raw compressor rings preserve speculative half-groups without mutable state.
struct Row {
    int pos;
    Window* ring;
    float *raw_a, *raw_g; // [ring_slots][512], source layers only
    Compressed* const* compressed;
    IndexKey* const* keys;
};
enum class Grid { WindowFP8, CompressedFP4, IndexFP4 };
// Allocate everything and call init() on EACH device before graph capture.
void init();
// FNX_DS41_ATTN_FAST: round, output_input, the three stores, index_scores and both attentions launch the kernels of
// ds41_attn_fast.cuh from here on, the trunk's and DSpark's alike. Before any capture: a graph keeps the kernels it was
// captured with.
void set_fast(bool on);
bool fast();
void set_mma(bool on);   // FNX_DS41_ATTN_MMA, on top of FNX_DS41_ATTN_FAST: attention() by the tensor cores, its rows and the stored ones as fp16
bool mma();
void set_pick(bool on);   // FNX_DS41_TOP_FAST: top launches the kernels of ds41_pick.cuh, for the same answer
// F32 row-major weight interfaces: WP9 may instead use WP7's quantized GEMMs,
// then rms/rope/round below. b is the card's consecutive output groups.
void linear(const float* x, const float* w, float* y, int in, int out, int rows, cudaStream_t);
void rms(float* x, const float* norm, int width, int rows, float eps, cudaStream_t);
void rope(float* x, const Row* rows, int width, int heads, int T, bool yarn, bool inverse, cudaStream_t);
void round(float* x, int width, int rows, Grid, cudaStream_t);
void q_lora(const float* x, const float* a, const float* norm, const float* b, float* qr, float* q, const Row*, int in,
            int rank, int groups, int T, bool yarn, cudaStream_t);
// x is normalized unrotated K/V, modified to rotated/rounded values and stored.
void window_store(float* x, const Row*, int ring_slots, int T, bool yarn, cudaStream_t);
// a/g are projected F32 rows. First scatter all raw projections, then pool complete
// groups (ratio 1/2), normalize into latent [T][512], incomplete rows zero.
// Feed the unrotated latent to Wk; compressed_store rotates a private copy.
void compress(const float* a, const float* g, const float* norm, float* latent, const Row*, int ring_slots, int ratio,
              int T, cudaStream_t);
void compressed_store(const float* latent, const Row*, int ratio, int T, cudaStream_t);
// key [T][128] is normalized Wk @ unrotated latent; completed rows only.
void key_store(const float* key, const Row*, int ratio, int T, cudaStream_t);
// qi already rotated and IndexFP4 rounded, weights already divided by 64.
// Optional entries [T][stride] maps candidate-local columns to GLOBAL row ids;
// counts[T] bounds entries; null entries means score every visible row up to stride.
// Scores beyond visibility/count are -inf. Reuse the same entries for top().
void index_scores(const float* qi, const float* weights, const Row*, int ratio, const int* entries, const int* counts,
                  float* scores, int stride, int T, cudaStream_t, bool warp = false, bool grid = false);
// Top min(k,visible finite-or-positive-infinite scores), ties lower GLOBAL id;
// output [T][k] in global position order, padded -1. n[T] <= stride. scratch: PICK_SCRATCH bytes a query, or null; with set_pick
// and without ids, a list past 8,192 rows is thinned there first.
constexpr size_t PICK_SCRATCH = size_t(1) << 16;
void top(const float* scores, const int* ids, const int* n, int stride, int k, int* selected, int T, cudaStream_t, bool prefix = false, void* scratch = nullptr);
// Layer 20: block maxima, newest visible block forced +inf; scratch [T][blocks].
// need(): the caller sizes blocks >= ceil(max visible/8). pos is device-side, so nothing
// here can check it: a smaller list is clamped to blocks (nb[T] = blocks, the newest
// blocks drop out and the +inf pin is skipped), which drops candidates but never hands
// top() a row count past its stride. nblocks[T] <= blocks feeds top(k=2048).
void candidate_scores(const float* scores, const Row*, float* blockscores, int* nblocks, int stride, int blocks, int T,
                      cudaStream_t);
// Expand sorted top-2048 blocks to global entries [T][16384], counts[T].
// With trim, count ends after the last nonnegative entry. All holes and
// padding, including those outside that prefix, are still written as -1.
void candidate_expand(const int* blocks, const Row*, int* entries, int* counts, int T, cudaStream_t, bool trim = false);
constexpr size_t part_floats(int T, int groups) {
    return size_t(T) * groups * 8 * PARTS * (HD + 2);
}
// q/out [T][groups*8][512], sinks [groups*8], selected [T][512] padded -1.
// ratio=0 ignores compressed data. part holds part_floats(T,groups).
void attention(const float* q, const float* sinks, const Row*, int ring_slots, int ratio, const int* selected,
               float* part, float* out, int groups, int T, cudaStream_t, bool tree = false);
// The same for many rows at once (a prompt read in bulk), a block a query and 16 of its heads: no partial sums, and past some 80 rows
// eight times as fast. q and the stored rows as fp16.
void attention_many(const float* q, const float* sinks, const Row*, int slots, int ratio, const int* picks, float* out, int heads, int T, cudaStream_t, int chunk = 0);   // chunk: rows of the read's chunk that these belong to; 0: these
// ds41 WP11 (DSpark, SPEC 10.4): window-only attention where each row's pos is its lane's last main position and the
// ring also holds the lane's block rows at pos + 1 .. pos + ahead: every row attends to ring positions
// max(0, pos - 127) .. pos + ahead (the block's rows unmasked) and its head's sink. part as attention()'s.
void attention_window(const float* q, const float* sinks, const Row*, int ring_slots, int ahead, float* part, float* out,
                      int groups, int T, cudaStream_t);
// Inverse rope + explicit FP8 grid leaves contiguous [T][groups][4096] for Wo_a.
void output_input(float* out, const Row*, int groups, int T, bool yarn, cudaStream_t);

// ---- FNX_DS41_MERGE (ds41_small.cuh): a window's small kernels by the few, and inside the larger ones. What each writes has the bits of the calls it
// stands for; what only the next of those calls would have read is not written.
struct Norms {
    const float *qr = nullptr, *qr_norm = nullptr;   // [T][1280]: rms, then ds41::quantize_rows' split rows into qr_q, qr_d
    int8_t* qr_q = nullptr;
    float* qr_d = nullptr;
    const float *kv = nullptr, *kv_norm = nullptr;   // [T][512]: rms and window_store
    const Row* rows = nullptr;
    int ratio = 0;                                   // a source layer's (0: any other): compress, compressed_store, and the latent's split rows. A
    const float *ca = nullptr, *cg = nullptr, *latent_norm = nullptr;   // lane's rows lie side by side in the window, in the order of their positions
    int8_t* latent_q = nullptr;
    float* latent_d = nullptr;
};
void norms(const Norms&, int slots, int T, bool yarn, float eps, cudaStream_t);
// rms and key_store of the keys projected from those latents
void key_rows(const float* key, const float* norm, const Row*, int ratio, int T, float eps, cudaStream_t);
// index_scores of queries and weights as projected: rope, round and the weights' 1/64 included
void index_scores_raw(const float* qi, const float* weights, const Row*, int ratio, const int* entries, const int* counts, float* scores, int stride, int T, cudaStream_t, bool ready = false);
// FNX_DS41_QUERY_ONCE: those queries as the scoring blocks keep them, into room (INDEX_QUERY_BYTES a row, 16-byte aligned), which index_scores_raw and _share then take for qi with `ready`
constexpr size_t INDEX_QUERY_BYTES = 5120;
void index_query(const float* qi, const Row*, void* room, int T, cudaStream_t);
void candidate_expand_wide(const int* blocks, const Row*, int* entries, int* counts, int T, cudaStream_t);
// ---- FNX_DS41_SCORE_SHARE (ds41_pick_share.cuh): the scores and the picks of a window's rows by a stage's two or four cards together: each scores a run of
// a query's keys, sends the best of it to the others, and all have the same picks as from every key. For up to 262,144 keys and T <= rows. Scores outside a
// card's own run are not written. set (0, 1): two calls of top_share with no sum of the stage between them use one each. use: another number than the call before has.
constexpr int PICK_PEERS = 4, PICK_SHARE_MOST = 2048, PICK_SHARE_LOCAL = 4096;
struct PickShare {
    int card = 0, count = 1, rows = 0;
    unsigned long long *in = nullptr, *local = nullptr;   // pick_share_words(rows) and pick_share_local(rows), cleared once
    unsigned long long* peer[PICK_PEERS] = {};            // every card's in
    unsigned* err = nullptr;
    ds41::Turns turns;
};
inline size_t pick_share_words(int rows) { return size_t(2) * rows * PICK_PEERS * PICK_SHARE_MOST; }
inline size_t pick_share_local(int rows) { return size_t(2) * rows * PICK_SHARE_LOCAL; }
void index_scores_share(const float* q, const float* w, const Row*, int ratio, const int* ids, const int* n, float* scores, int stride, int T, const PickShare&, cudaStream_t, bool ready = false);   // index_scores_raw
void candidate_scores_share(const float* scores, const Row*, float* bs, int* n, int stride, int blocks, int T, const PickShare&, cudaStream_t);
void top_share(const float* scores, const int* ids, const int* n, int stride, int k, int* out, int T, const PickShare&, int set, int use, bool blocks, cudaStream_t);   // blocks: the list is of blocks of eight
// attention of queries as projected, by the tensor cores where a card has whole sixteens of heads, then output_input and the split rows of its output:
// rope, attention, output_input, ds41::quantize_rows. q may be turned in place
void attention_rows(float* q, const float* sinks, const Row*, int ring_slots, int ratio, const int* selected, float* part, int8_t* tq, float* td, int groups, int T, cudaStream_t, bool lean = false);   // lean: FNX_DS41_LEAN_ATTENTION
} // namespace fnx::ds41_attn
