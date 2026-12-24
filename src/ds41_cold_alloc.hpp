// DS41 loader only. Other arenas and inference workers keep their existing settings.
#pragma once

#include "ds41_tier_admit.hpp"
#include "env.hpp"
#include "numa_arena.hpp"

namespace fnx::ds41 {

// Only the DS41 Model path selects this CPU representation. The standalone loader,
// device-copy and moving tiers all need the ordinary GGUF block layout.
inline bool pack8_option(bool full_pool, const char* prefill) {
    const auto v = env_int("FNX_DS41_CPU_PACK8", 0);
    if (v == 0) return false;
    if (v != 1) throw std::runtime_error("FNX_DS41_CPU_PACK8: expected 0 or 1");
    if (!full_pool || tier_admit_option() || (prefill && std::strcmp(prefill, "simple") != 0))
        throw std::runtime_error("FNX_DS41_CPU_PACK8=1 requires full CPU pool, FNX_TIER_ADMIT=0 and ordinary prefill");
    return true;
}

inline cpu::AllocOpts cold_alloc_options() {
    const auto v = env_int("FNX_DS41_PACED_TOUCH", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_DS41_PACED_TOUCH: expected 0 or 1");
    const auto bind = env_int("FNX_DS41_ARENA_BIND", 0);
    if (bind != 0 && bind != 1) throw std::runtime_error("FNX_DS41_ARENA_BIND: expected 0 or 1");
    // R11: what a card copies of a cold expert lies in one run, and one copy takes it, where it gathers 54 pieces otherwise. For four cards a stage (Bulk) and FNX_DS41_CPU_PACK8=1 (NumaArena)
    const auto runs = env_int("FNX_DS41_ARENA_RUNS", 0);
    if (runs != 0 && runs != 1) throw std::runtime_error("FNX_DS41_ARENA_RUNS: expected 0 or 1");
    cpu::AllocOpts options;
    options.runs = runs == 1;
    options.paced_parts = v == 1;
    options.bind = bind == 1;
    return options;
}

}  // namespace fnx::ds41
