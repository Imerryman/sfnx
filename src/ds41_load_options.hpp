// What a load decides from its settings, before it opens a file or asks a card. make_runtime() begins with it, and the contract test holds the profile that is
// served (serve/sfnx-ds41.json) to it: a profile that this refuses starts no engine.
#pragma once
#include "ds41_adapt.hpp"
#include "ds41_attn_tree.hpp"
#include "ds41_bulk_plan.hpp"
#include "ds41_cold_alloc.hpp"
#include "ds41_engram_readers.hpp"
#include "ds41_index_prefix.hpp"
#include "ds41_index_warp.hpp"
#include "ds41_pool_option.hpp"
#include "ds41_prefill_plan.hpp"
#include "ds41_prompt_pipeline.hpp"
#include "ds41_routed_tiles.hpp"
#include "ds41_score_grid.hpp"
#include "ds41_tier_admit.hpp"
#include <cstring>
#include <string>

namespace fnx::ds41 {
struct LoadOptions {
    bool cpu_pool = false, pipeline = false, pack8 = false, split = false, compact = false, drop_loaded = true;
    bool index_prefix = false, index_warp = false, attn_tree = false, score_grid = false;
    int prompt_rows = MAXT, tile = 0, cut = L0_DEFAULT, drafter = -1;   // drafter: DSpark's card
    long long headroom = 0, slab_mib = 0, pagecache_mib = 0, stage_threads = 0;
    const char* expert_widths = nullptr;
    std::string backing;
    AdaptOption adapt;
    BulkOption bulk;
    EngramOptions engram{};
    DeviceStaging staging{};
};
// prefix: the checker's, of so many layers on four cards. Settles stages() for the process.
inline LoadOptions load_options(int prefix) {
    const auto flag = [](const char* name, long long unset) {
        const auto v = env_int(name, unset);
        if (v != 0 && v != 1) throw std::runtime_error(std::string(name) + ": 0 or 1");
        return v == 1;
    };
    const char* path = std::getenv("FNX_DS41_PREFILL");
    const bool ordinary = !path || !std::strcmp(path, "simple");
    LoadOptions o;
    o.expert_widths = std::getenv("FNX_DS41_EXPERT_WIDTHS");
    if (o.expert_widths && !flag("FNX_DS41_WIDTHS_LAB", 0))
        throw std::runtime_error("FNX_DS41_EXPERT_WIDTHS requires FNX_DS41_WIDTHS_LAB=1");
    if (o.expert_widths && prefix) throw std::runtime_error("FNX_DS41_EXPERT_WIDTHS is for a full model load");
    o.cpu_pool = pool_enabled();
    const bool whole = o.cpu_pool && !prefix;                        // the whole Model with its cold experts on the CPU pool
    const bool staged_pool = staged_prompt_pool(o.cpu_pool, prefix);   // (also for callers that bring a Gguf of their own)
    o.prompt_rows = prompt_width_option(staged_pool);
    o.pipeline = prompt_pipeline_option(staged_pool);
    o.pack8 = pack8_option(whole, path);
    o.tile = routed_tile_from_env(whole);
    o.split = flag("FNX_DS41_MX_SPLIT", 0), o.compact = flag("FNX_DS41_COMPACT", 0);
    o.headroom = env_int("FNX_DS41_HEADROOM_MIB", 1024);
    if (o.headroom < 256 || o.headroom > 8192) throw std::runtime_error("FNX_DS41_HEADROOM_MIB: 256 to 8192");
    if (o.compact && (!whole || !ordinary)) throw std::runtime_error("FNX_DS41_COMPACT=1 needs the full CPU pool Model and ordinary prefill");
    // The older admission copies the GGUF's blocks into a slot the kernels would read as planes.
    if (o.split && (!whole || o.tile || tier_admit_option()))
        throw std::runtime_error("FNX_DS41_MX_SPLIT=1 needs the full CPU pool Model, FNX_DS41_ROUTED_TILE=0 and FNX_TIER_ADMIT=0");
    o.adapt = adapt_option(staged_pool, o.split, o.pack8);
    o.index_prefix = ds41_attn::index_prefix_option(), o.index_warp = ds41_attn::index_warp_option();
    o.attn_tree = ds41_attn::attn_tree_option(), o.score_grid = ds41_attn::score_grid_option(o.index_warp);
    o.staging = device_staging_plan(std::getenv("FNX_DS41_OMIT_DEVICE_STAGING"), whole, path);
    const char* cold = std::getenv("FNX_DS41_COLD");
    if (!o.cpu_pool && (!cold || std::strcmp(cold, "copy"))) throw std::runtime_error("ds41: set FNX_DS41_COLD=copy or FNX_CPU_POOL=1");
    if (const char* donor = std::getenv("FNX_DS41_ENGRAM"); !donor || !*donor) throw std::runtime_error("ds41: set FNX_DS41_ENGRAM=GGUF[,GGUF], the Engram tables' files");
    o.engram = engram_options();
    o.bulk = bulk_option(staged_pool, o.compact);
    const char* backing = std::getenv("FNX_DS41_BACKING");
    o.backing = backing ? backing : "ring";
    if (o.backing != "ring" && o.backing != "full" && o.backing != "sync") throw std::runtime_error("ds41: FNX_DS41_BACKING must be ring, full or sync");
    if (o.backing == "sync" && !prefix) throw std::runtime_error("ds41: FNX_DS41_BACKING=sync is the prefix checker's (host syncs cannot be captured)");
    if (o.backing == "full" && !prefix && !o.cpu_pool) throw std::runtime_error("ds41: FNX_DS41_BACKING=full with FNX_DS41_COLD=copy is the prefix checker's (nobody looks at the cards' copy lists there: ring)");
    o.slab_mib = env_int("FNX_DS41_SLAB_MIB", 4096), o.pagecache_mib = env_int("FNX_DS41_PAGECACHE_MIB", 16384), o.stage_threads = env_int("FNX_DS41_STAGE_THREADS", 4);
    if (o.slab_mib < 0 || o.pagecache_mib < 0 || o.stage_threads < 1 || o.stage_threads > 64)
        throw std::runtime_error("ds41: FNX_DS41_SLAB_MIB and FNX_DS41_PAGECACHE_MIB must be >= 0, FNX_DS41_STAGE_THREADS 1..64");
    o.drop_loaded = env_int("FNX_DS41_DROP_LOADED", 1) != 0;
    if (prefix && (std::getenv("FNX_DSPARK") || std::getenv("FNX_DSPARK_DEVICE"))) throw std::runtime_error("ds41: the prefix checker has no DSpark source");
    if (!prefix) o.drafter = dspark_owner(std::getenv("FNX_DSPARK_DEVICE"), std::getenv("FNX_DSPARK") != nullptr, NCARD, NCARD == 4 ? 0 : 4);
    if (!prefix) {   // the loader and the shared scheduler use exactly the same cut
        const auto& table = prompt_stage_table(o.pipeline);
        o.cut = prompt_stage_cut(table);
        // Fixed widths are checked against their actual move sizes once the model's types are known.
        require_graph_room(graph_room(table, windows_at_once()), (!o.expert_widths && o.adapt.swaps ? o.adapt.swaps + 2 : 0) * 10, o.headroom);
    }
    return o;
}
}  // namespace fnx::ds41
