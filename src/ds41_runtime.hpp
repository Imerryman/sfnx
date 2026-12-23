// The checked loader and the native copy cache shared by the Engine and prefix checker.
#pragma once
#include "ds41_model.hpp"
#include "model.hpp"
#include "ds41_adapt.hpp"
#include "ds41_prefill_plan.hpp"
#include "ds41_bulk_plan.hpp"
#include <memory>
#include <functional>
namespace fnx::ds41 {
// Where the copy cache's misses come from (FNX_DS41_BACKING):
//   ring (the default): a bounded pinned slab per card (FNX_DS41_SLAB_MIB in all, default 4096). After each layer's
//        plan, the stream hands the planned copy list to a host step (a host node in a captured window) that reads the
//        listed slices from the read-only mapping into the slab, then the copy runs as before. Graph-capturable.
//   full: WP9b's stable backing: every cold slice pinned before the load ((15360 - resident) x 18.8 MB on four cards).
//   sync: WP9b's prefix diagnostic: one window's slab refilled by host syncs. Uncaptured runs only (the checker).
enum class Backing { RING, FULL, SYNC };
struct CpuTier;
class EngramReaders;
struct ColdStager;   // ds41_engine_model.cu
struct Runtime {
    std::unique_ptr<Gguf> donor;
    std::unique_ptr<Gguf> draft_model;   // this validated mapping is also the one uploaded by Engine
    LoadPlan plan;
    std::unique_ptr<EngramView> engram;
    std::unique_ptr<EngramReaders> engram_readers;
    bool trace_engram = false;
    bool index_warp = false;
    bool index_prefix = false;
    bool score_grid = false;
    bool attn_tree = false;
    int prompt_rows = MAXT;
    bool prompt_pipeline = false;
    BulkOption bulk, bulk_now;   // FNX_DS41_BULK_ROWS: what the plan and the pool have room for; the present Engine's, as much or less
    int routed_tile = 0;   // captured with this Model's target graphs
    bool sum_first = false;  // FNX_DS41_SUM_FIRST: the cards' experts are summed before the CPU's answer; the present Engine's
    bool dense_fast = false; // FNX_DS41_DENSE_FAST: a layer's projections by dense_rows; the present Engine's
    bool merge = false;      // FNX_DS41_MERGE: the small kernels between them merged (ds41_small.cuh); the present Engine's
    bool score_share = false;   // FNX_DS41_SCORE_SHARE: a stage's cards share the indexer's scores and picks (ds41_pick_share.cuh); the present Engine's
    bool one_fence = false;  // FNX_DS41_ONE_FENCE: a request for the CPU without the fences before its last store (Publish); the present Engine's
    bool share = false;      // FNX_DS41_SHARE: a stage's cards share the hyper-connections and the router (ds41_share.cuh); the present Engine's
    bool engram_share = false;   // FNX_DS41_ENGRAM_SHARE: a stage's cards share the Engram projections of its windows; the present Engine's
    bool compact = false;    // FNX_DS41_COMPACT: the plan holds what the windows take and no copy cache
    AdaptOption adapt;       // FNX_DS41_ADAPT: experts move while windows run
    bool mx_split = false;   // FNX_DS41_MX_SPLIT: the experts in VRAM (DSpark's too) in two planes, for experts_split
    std::unique_ptr<CardLoader> loader;
    std::shared_ptr<CpuTier> cpu_tier; // ds41 WP6b
    Backing mode = Backing::RING;
    bool bounded = false;   // mode == SYNC: cache_backing refills `backing` from the host between layers
    // Native MXFP4 backing (full and sync). Sync reuses one window's slab; full keeps the complete cold set at stable
    // mapped addresses.
    std::vector<void*> backing;
    std::vector<std::vector<const char*>> host_gu, host_dn;
    std::unique_ptr<ColdStager> stager;   // ring
    ~Runtime();
};
std::shared_ptr<Runtime> make_runtime(const Gguf&, int prefix = 0);
// The scratch and ring bytes ds41_buffers takes on a card for windows of `rows` rows in the CPU pool's profile.
WindowBytes window_bytes(const CardPlan&, const StagePlan&, int rows, int context, bool taps, size_t bulk = 0);   // bulk: the bulk read's bytes
// FNX_DS41_ADAPT: every expert a swap has touched against the GGUF, on each card or in RAM; throws at the first difference.
// No window may be in flight. The line it returns says how many it compared; empty for a Model with a fixed placement.
std::string adapt_check(Runtime&, const Gguf&, int most);   // at most so many of them, evenly spread
void engram_rows(const Runtime&, const Gguf&, int p0, int T,
                 const std::function<int(int)>& tok, float* out);
// One table's rows of any number of tokens, at their places among both's. (Without FNX_DS41_ENGRAM_READERS the first table's call brings both.)
void engram_table(const Runtime&, const Gguf&, int table, int p0, int T, const std::function<int(int)>& tok, float* out);
void expert_slice(const Gguf&, const CardPlan&, int layer, int expert, char* gu, char* dn);
int prefix_run(const std::string& model, const std::vector<int>& tokens, const std::string& dump, int hi);
// ring: on `st` (card `card`'s stream), after cache_plan_topi wrote `list` (n, then n layer*NEXP+expert ids): fetch the
// list, stage the listed slices into the card's slab, and refresh the layer's rows of the device tables `host_gu` /
// `host_dn` before moe_cache reads them. Asynchronous and capturable; a no-op in the other modes.
void stage_misses(Runtime&, int card, int layer, const int* list, const char** host_gu, const char** host_dn, void* st);
struct StageStats {
    unsigned long long listed = 0;   // slices the copy cache copied to the card (its misses)
    unsigned long long staged = 0;   // of those, read from the mapping into the slab
    unsigned long long reused = 0;   // still in the slab from an earlier layer step
    unsigned long long dropped = 0;  // experts whose file pages were dropped (FNX_DS41_PAGECACHE_MIB)
};
StageStats stage_stats(const Runtime&, int card);
}
