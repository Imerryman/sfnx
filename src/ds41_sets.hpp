// Settings that do nothing without another one, or have never run in this company: refused where an Engine is made, before anything is measured or served with them. What a setting needs of the cards or
// of the model is refused where it is read (ds41_window_option.hpp, ds41_model.cpp, ds41_tier.cu, ds41_prefill.cu); here is what would go by in silence. What is needed and has been turned off by its
// name (FNX_DS41_BULK_ROWS=0, for an arm of a lab) is off by intent: the setting waits then, and nothing is refused.
#pragma once
#include "ds41_tries.hpp"
#include "ds41_window_option.hpp"
#include "env.hpp"
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace fnx::ds41 {
struct Meets {
    const char *name, *least;      // the setting, and from which value on it is on
    const char *other, *value;     // the one it needs, with this value at least
    const char* why;
};
constexpr Meets MEETS[] = {
    {"FNX_DS41_GRID_CARRY", "1", "FNX_DS41_ATTN_FAST", "1", "it is the fast attention's scales that it takes otherwise"},
    {"FNX_DS41_SHORT_JOBS", "1", "FNX_DS41_BULK_ROWS", "512", "it is a bulk read's"},
    {"FNX_DS41_SHORT_JOBS", "1", "FNX_DS41_MX_SPLIT", "1", "its kernels read the experts in planes"},
    {"FNX_DS41_TILE_BY_KEY", "512", "FNX_DS41_BULK_ROWS", "512", "it is a bulk read's"},
    {"FNX_DS41_BULK_UNPACK", "1", "FNX_DS41_BULK_ROWS", "512", "it is a bulk read's"},
};
// A setting's number, or its first one ("4,1"); 0 where it is not set
inline double first_number(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::strtod(v, nullptr) : 0;
}
inline void settings_meet() {
    for (const auto& m : MEETS) {
        const char* there = std::getenv(m.other);
        const double has = first_number(m.other);
        if (first_number(m.name) < std::strtod(m.least, nullptr) || has >= std::strtod(m.value, nullptr) || (there && *there && !has)) continue;
        throw std::runtime_error(std::string(m.name) + "=" + std::getenv(m.name) + " needs " + m.other + "=" + m.value + " or more: " + m.why);
    }
    const double from = first_number("FNX_DS41_TILE_BY_KEY"), rows = first_number("FNX_DS41_BULK_ROWS");
    if (from && rows && from > rows) throw std::runtime_error("FNX_DS41_TILE_BY_KEY: from more rows on than a chunk has (FNX_DS41_BULK_ROWS), so in none");
}
// The two of ds41_tries.hpp that a window's launches have (a bulk read's others touch no window), beside the window's own settings: only what has run together, like WINDOW_TRIED
constexpr unsigned TRY_WINDOW = TRY_GRID_CARRY | TRY_QUERY_ONCE;
inline void tries_fit(unsigned tries, const WindowOption& o) {
    if ((tries & TRY_QUERY_ONCE) && !o.has(WIN_MERGE)) throw std::runtime_error("FNX_DS41_QUERY_ONCE=1 needs FNX_DS41_MERGE=1 (FNX_DS41_WINDOW_FAST=1 has it)");
    if (!o.lab && (tries & TRY_WINDOW) != (o.on == WIN_WHOLE ? TRY_WINDOW : 0))
        throw std::runtime_error("FNX_DS41_GRID_CARRY and FNX_DS41_QUERY_ONCE have run with " + window_names(WIN_WHOLE) + ", all of them, and that set only with both (FNX_DS41_WINDOW_FAST=2 takes others, for a lab)");
}
}  // namespace fnx::ds41
