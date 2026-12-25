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
    // FNX_DS41_CARD_DRAFT=1 or 2: the last stage's first card counts a window's kept words itself, and their draft begins behind the window, before the host has seen its end (ds41_card_count.hpp). Needs what `next` needs.
    // The other group's window waits on that stage behind the draft: 1, from its launch on; 2, from the moment that the host sees the end of the window before it, while the draft still runs. Nothing stands still either way, but
    // with 1 the stage has two windows before it, and whoever waits for its cards to be through (a request that begins or ends) waits for both. A window whose words the card cannot count (penalties, a prompt being read)
    // goes its way as without this.
    int draft = 0;
    // FNX_DS41_CARD_DRAFT_WRONG=N, a lab's: every N-th of these windows the card counts wrong, by turns one row too few, one too many and another word, and the host has to see it: the same drafts behind it as if nothing had
    // been. -N: and what such a draft wrote into the lanes' rings is left there. That a lab's comparison has to see
    int wrong = 0;
};
inline BehindOption behind_option() {
    const auto on = [](const char* name) {
        const auto v = env_int(name, 0);
        if (v != 0 && v != 1) throw std::runtime_error(std::string(name) + ": 0 or 1");
        return v == 1;
    };
    BehindOption o;
    o.next = on("FNX_DS41_NEXT_BEHIND"), o.top = on("FNX_DS41_TOP_BEHIND");
    const bool halves = on("FNX_DS41_NEXT_FIRST") && on("FNX_DS41_DRAFT_CARDS");
    if (o.next && !halves) throw std::runtime_error("FNX_DS41_NEXT_BEHIND=1 needs FNX_DS41_NEXT_FIRST=1 and FNX_DS41_DRAFT_CARDS=1");
    const auto draft = env_int("FNX_DS41_CARD_DRAFT", 0);
    if (draft < 0 || draft > 2) throw std::runtime_error("FNX_DS41_CARD_DRAFT: 0, 1 or 2");
    o.draft = int(draft);
    if (o.draft && !halves) throw std::runtime_error("FNX_DS41_CARD_DRAFT=" + std::to_string(draft) + " needs FNX_DS41_NEXT_FIRST=1 and FNX_DS41_DRAFT_CARDS=1");
    const auto wrong = env_int("FNX_DS41_CARD_DRAFT_WRONG", 0);
    if (wrong < -1000000 || wrong > 1000000 || (wrong && !o.draft)) throw std::runtime_error("FNX_DS41_CARD_DRAFT_WRONG=N or -N: every N-th window, a lab's, and only with FNX_DS41_CARD_DRAFT");
    o.wrong = int(wrong);
    return o;
}
}  // namespace fnx::ds41
