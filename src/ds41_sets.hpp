// Settings that do nothing, or something else than was meant, without another one or beside it: refused where an Engine is made, before anything is measured with them. What a setting needs of the cards
// or of the model is refused where it is read (ds41_window_option.hpp, ds41_model.cpp, ds41_tier.cu, ds41_prefill.cu); here is what would go by in silence. What is needed and has been turned off by its
// name (FNX_DS41_ADAPT=0, for an arm of a lab with a fixed placement) is off by intent: the setting waits then, and nothing is refused.
#pragma once
#include "env.hpp"
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace fnx::ds41 {
struct Meets {
    const char *name, *least;      // the setting, and from which value on it is on
    const char *other, *value;     // the one it needs, with this value at least; or, `never`, may not have at that value or above
    bool never;
    const char* why;
};
constexpr Meets MEETS[] = {
    {"FNX_DS41_SHORT_JOBS", "1", "FNX_DS41_MX_SPLIT", "1", false, "its kernels read the experts in planes"},
    {"FNX_DS41_THREE_BLOCKS", "1", "FNX_DS41_BULK_ROWS", "512", false, "it is a bulk read's"},
    {"FNX_DS41_TILE_BY_KEY", "1", "FNX_DS41_BULK_ROWS", "512", false, "it is a bulk read's"},
    {"FNX_DS41_BULK_UNPACK", "1", "FNX_DS41_BULK_ROWS", "512", false, "it is a bulk read's"},
    {"FNX_DS41_BULK_ROWS_ONCE", "1", "FNX_DS41_BULK_ROWS", "512", false, "it is a bulk read's"},
    {"FNX_DS41_BULK_RAWS", "4", "FNX_DS41_BULK_ROWS", "512", false, "it is a bulk read's"},
    {"FNX_DS41_BULK_FETCH", "4", "FNX_DS41_BULK_ROWS", "512", false, "it is a bulk read's"},
    {"FNX_DS41_BULK_FETCH", "4", "FNX_DS41_PIN", "1", false, "the cards fetch the experts from RAM themselves"},
    {"FNX_DS41_BULK_FETCH", "4", "FNX_DS41_ADAPT", "1", false, "a read's first chunk guesses by what the exchange has counted"},
    {"FNX_DS41_ADAPT_PAUSE", "1", "FNX_DS41_BULK_ROWS", "512", false, "it is in a bulk read that a stage waits"},
    {"FNX_DS41_ADAPT_PAUSE", "1", "FNX_DS41_ADAPT", "1", false, "it is the exchange that moves experts"},
    {"FNX_DS41_ADAPT_PAUSE", "1", "FNX_DS41_PIN", "1", false, "the cards fetch the experts from RAM themselves"},
    {"FNX_DS41_ANSWER_HALVES", "1", "FNX_DS41_ANSWER_QUADS", "1", true, "the answer in words of four has no halves to add"},
    {"FNX_DS41_DRAFT_CARDS", "1", "FNX_DS41_DRAW", "1", true, "no card has a whole row of scores to draw from"},
};
// A setting's number, or its first one ("4,1"); 0 where it is not set
inline double first_number(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::strtod(v, nullptr) : 0;
}
inline void settings_meet() {
    for (const auto& m : MEETS) {
        if (first_number(m.name) < std::strtod(m.least, nullptr)) continue;
        const char* there = std::getenv(m.other);
        const bool has = first_number(m.other) >= std::strtod(m.value, nullptr);
        if (!m.never && there && *there && first_number(m.other) == 0) continue;
        if (has == m.never)
            throw std::runtime_error(std::string(m.name) + "=" + std::getenv(m.name) + (m.never ? ": not together with " : " needs ") + m.other + "=" + m.value + (m.never ? "" : " or more") + ": " + m.why);
    }
    if (std::getenv("FNX_DS41_BULK_FETCH") && first_number("FNX_DS41_BULK_FETCH") > 0 && env_int("FNX_DS41_BULK_COPY", 1) != 1)
        throw std::runtime_error("FNX_DS41_BULK_FETCH needs FNX_DS41_BULK_COPY=1: the cards fetch what they were given to compute");
    if (std::getenv("FNX_DS41_BULK_COPY_US")) {
        const char* us = std::getenv("FNX_DS41_BULK_CPU_US");
        const std::string s = us ? us : "";
        if (std::count(s.begin(), s.end(), ',') != 3)
            throw std::runtime_error("FNX_DS41_BULK_COPY_US needs FNX_DS41_BULK_CPU_US=LEAST,EACH,ROW,ROWS, all four: the prices were taken together");
    }
}
}  // namespace fnx::ds41
