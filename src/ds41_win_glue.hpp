// FNX_DS41_WIN_GLUE=1: two waits of the host on the last stage's cards go, between a window there and the next (docs/ds41-win-glue.md). No CUDA in here.
//   - The 64 best of every row, which a drawn word needs, are made right behind the window (Engine::top_ahead). Without it the host waits for the window, sends for them and waits again.
//   - The other group's window is queued on the last stage as soon as this group's draft is queued there (Engine::draft_block's `next`), and not once that draft is back.
// What runs on a stream, and in which order, stays as it is: the window, its best words, the draft, the next window.
#pragma once
#include "env.hpp"
#include <functional>
#include <stdexcept>
#include <string>

namespace fnx::ds41 {
// block: the lanes draft by the block source. The second wait is there only with a draft over the stage's cards and with the next window queued behind it at all
inline bool win_glue_option(bool block) {
    const auto v = env_int("FNX_DS41_WIN_GLUE", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_DS41_WIN_GLUE: 0 or 1, got " + std::to_string(v));
    if (v && (!block || env_int("FNX_DS41_DRAFT_CARDS", 0) != 1 || env_int("FNX_DS41_NEXT_FIRST", 0) != 1))
        throw std::runtime_error("FNX_DS41_WIN_GLUE=1 needs FNX_BATCH_DRAFTS=block, FNX_DS41_DRAFT_CARDS=1 and FNX_DS41_NEXT_FIRST=1: it queues the next window behind such a draft");
    return v == 1;
}
// The question that a window was launched with has to be the one that is asked once it is finished: its penalties are in its logits by then, so no second one can be answered from those
template <class Penalties> void same_question(unsigned window, int rows, const Penalties& told, int asked_rows, const Penalties& asked) {
    if (rows != asked_rows || !(told == asked))
        throw std::logic_error("top_tokens: window " + std::to_string(window) + " was launched for other rows or penalties than are asked for now, and those are in its logits already");
}
// A draft is queued on every card of its stage, and nobody has waited for it: what comes next. The draft's hold on the stage goes first, since that takes the stage itself (Engine::bulk_gate).
// All of the draft is on all of the cards by then, so whoever is first at the stage now, that window or a piece of a bulk read, comes behind all of it on every card
template <class Lock> void queue_behind(Lock& held, const std::function<void()>& next) {
    if (!next) return;
    if (held.owns_lock()) held.unlock();
    next();
}
}  // namespace fnx::ds41
