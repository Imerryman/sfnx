// What goes to the last stage's cards behind a window without waiting for the host to see its end. Each has a switch of its own, 0 or 1, off by default, read as an Engine is made.
#pragma once
#include "env.hpp"
#include <stdexcept>
#include <string>
namespace fnx::ds41 {
struct BehindOption {
    // FNX_DS41_NEXT_BEHIND: the other group's window gets its part on the last stage right behind this one's draft, before the host has the draft's words. Needs FNX_DS41_NEXT_FIRST=1, and
    // FNX_DS41_DRAFT_CARDS=1 (a draft in two halves). And a commit does not wake the cards' threads for copies that this model does not have.
    bool next = false;
    // FNX_DS41_TOP_BEHIND: the 64 best words of a window's rows are looked for and fetched behind it, if its lanes sample without penalties, and before the experts' copies that wait for its end.
    bool top = false;
};
inline BehindOption behind_option() {
    const auto on = [](const char* name) {
        const auto v = env_int(name, 0);
        if (v != 0 && v != 1) throw std::runtime_error(std::string(name) + ": 0 or 1");
        return v == 1;
    };
    BehindOption o;
    o.next = on("FNX_DS41_NEXT_BEHIND"), o.top = on("FNX_DS41_TOP_BEHIND");
    if (o.next && (!on("FNX_DS41_NEXT_FIRST") || !on("FNX_DS41_DRAFT_CARDS"))) throw std::runtime_error("FNX_DS41_NEXT_BEHIND=1 needs FNX_DS41_NEXT_FIRST=1 and FNX_DS41_DRAFT_CARDS=1");
    return o;
}
}  // namespace fnx::ds41
