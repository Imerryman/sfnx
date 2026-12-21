// DS41 loader only. Other arenas and inference workers keep their existing settings.
#pragma once

#include "env.hpp"
#include "numa_arena.hpp"

namespace fnx::ds41 {

inline cpu::AllocOpts cold_alloc_options() {
    const auto v = env_int("FNX_DS41_PACED_TOUCH", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_DS41_PACED_TOUCH: expected 0 or 1");
    cpu::AllocOpts options;
    options.paced_parts = v == 1;
    return options;
}

}  // namespace fnx::ds41
