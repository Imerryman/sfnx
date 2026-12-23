// FNX_TIER_ADMIT=1: the older way for experts to change places, between windows, with everything standing still meanwhile. Off unless it is asked for: the
// experts in planes, the bulk reads and the way that replaced it (FNX_DS41_ADAPT) refuse to run beside it.
#pragma once
#include "env.hpp"

namespace fnx::ds41 {
inline bool tier_admit_option() {
    const auto on = env_int("FNX_TIER_ADMIT", 0);
    if (on != 0 && on != 1) throw std::runtime_error("FNX_TIER_ADMIT: 0 or 1");
    return on == 1;
}
}  // namespace fnx::ds41
