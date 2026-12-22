// The loader and the paired server must agree on the copy override.
#pragma once
#include "env.hpp"
namespace fnx::ds41 {
inline bool cold_rows_option(bool full_pool) {
    const auto on = env_int("FNX_DS41_TRACE_COLD_ROWS", 0);
    if (!on) return false;
    if (on != 1 || !full_pool || env_int("FNX_TIER_ADMIT", 1) != 0 || env_int("FNX_DS41_CPU_TRACE_CALLS", 0) < 1)
        throw std::runtime_error("FNX_DS41_TRACE_COLD_ROWS: 0 or 1, requires full frozen pool and CPU call tracing");
    return true;
}

inline bool pool_enabled() {
    const auto on=env_int("FNX_CPU_POOL",0);
    if(on!=0&&on!=1)throw std::runtime_error("FNX_CPU_POOL: 0 or 1");
    const char* mode=std::getenv("FNX_DS41_COLD");
    if(mode&&std::string(mode)!="copy"&&std::string(mode)!="pool")throw std::runtime_error("FNX_DS41_COLD: copy or pool");
    if(mode&&std::string(mode)=="pool"&&!on)throw std::runtime_error("FNX_DS41_COLD=pool needs FNX_CPU_POOL=1");
    return on && (!mode||std::string(mode)!="copy");
}
}  // namespace fnx::ds41
