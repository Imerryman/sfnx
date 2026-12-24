// The loader and the paired server must agree on the copy override.
// What the pool's service is asked for, read by whoever needs it: the load, a new Engine (ds41_tier.cu), and a lab that looks at all of its runs before it loads a model (tools/fnx_run.cpp).
#pragma once
#include "env.hpp"
#include <cstdlib>
#include <stdexcept>
#include <string>
namespace fnx::ds41 {
// As the Model is loaded: how many calls the service remembers, for the times by phase and the traces.
inline size_t trace_calls_option() {
    const auto n = env_int("FNX_DS41_CPU_TRACE_CALLS", 0);
    if (n < 0 || n > 4096) throw std::runtime_error("FNX_DS41_CPU_TRACE_CALLS: 0..4096");
    return size_t(n);
}
// As an Engine is made. nodes: the NUMA nodes that the pool computes on, each with a part of the answer
struct ServiceOption {
    int warm = 0;       // FNX_DS41_WARM: experts a layer read ahead
    int hint = 0;       // FNX_DS41_HINT
    bool sum = false;   // FNX_DS41_ANSWER_SUM: the pool adds the two parts up
    bool words = false; // FNX_DS41_ANSWER_QUADS: and writes the sum as rounded words
};
inline ServiceOption service_option(int nodes) {
    const auto warm = env_int("FNX_DS41_WARM", 0);
    if (warm < 0 || warm > 8) throw std::runtime_error("FNX_DS41_WARM: 0 to 8 experts a layer");
    const auto hint = env_int("FNX_DS41_HINT", 0);
    if (hint < 0 || hint > 2) throw std::runtime_error("FNX_DS41_HINT: 0, 1 or 2");
    const auto sum = env_int("FNX_DS41_ANSWER_SUM", 0);
    if (sum < 0 || sum > 1 || (sum && nodes != 2)) throw std::runtime_error("FNX_DS41_ANSWER_SUM: 0 or 1, for a pool on two NUMA nodes");
    const auto words = env_int("FNX_DS41_ANSWER_QUADS", 0);
    if (words < 0 || words > 1 || (words && !sum)) throw std::runtime_error("FNX_DS41_ANSWER_QUADS: 0, or 1 with FNX_DS41_ANSWER_SUM=1");
    return {int(warm), int(hint), sum != 0, words != 0};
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
