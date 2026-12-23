// Only adjacent full prompt windows, in a segment that cannot be interrupted.
// A successor always reads from the same lane. Its input IDs are known before
// inference and its predecessor can only be committed whole.
#pragma once
#include "ds41_tier_admit.hpp"
#include "ds41_prefill_plan.hpp"
#include "pipe.hpp"
#include <vector>

namespace fnx::ds41 {

// The card whose copy of a lane's saved state a card takes (Engine::state_card): its stage's first, for a stage's cards hold a lane alike. The
// draft's rows lie behind the rest: a card that has them (`draft`) where the first has none keeps its own. A draft split over the stage has the
// same rows on every card of it, so the first's do for all.
constexpr int state_holder(int card, int lead, bool draft, bool lead_draft) { return draft && !lead_draft ? card : lead; }
inline bool staged_prompt_pool(bool cpu_pool, int prefix) {
    const bool staged_pool = (NCARD == 6 || NCARD == 8) && cpu_pool && !prefix;
    if (NCARD == 8 && (!staged_pool || tier_admit_option()))
        throw std::runtime_error("ds41: 4+4 requires the full frozen CPU pool");
    return staged_pool;
}

inline bool prompt_pipeline_option(bool full_pool) {
    const auto mode = env_int("FNX_DS41_PROMPT_PIPELINE", 0);
    if (!mode) return false;
    const char* path = std::getenv("FNX_DS41_PREFILL");
    if (mode != 1 || !full_pool || tier_admit_option() ||
        env_int("FNX_DS41_ADMIT_OVERLAP", 0) || (path && std::strcmp(path, "simple")) ||
        env_int("FNX_GRAPH_SLOTS", 3) < 2)
        throw std::runtime_error("FNX_DS41_PROMPT_PIPELINE: need 1, staged frozen CPU, ordinary prefill, no overlap hook, >=2 graphs");
    return true;
}

// Loader only, before any scheduler lookup. Both stages() and stage_slots()
// cache their first result. An explicit FNX_STAGES still takes precedence.
inline const StageTable& prompt_stage_table(bool pipeline) {
    stages_default() = NCARD == 8 ? "0-3:0-27,4-7:27-40" : NCARD == 6 ? "0-3:0-27,4-5:27-40" : "";
    const auto& table = stages();
    if (pipeline && (table.n != 2 || stage_slots() < 2))
        throw std::runtime_error("ds41: prompt pipeline requires two stages and at least two slots");
    return table;
}

inline int prompt_stage_cut(const StageTable& t) {
    if (NCARD == 8) {
        if (t.n != 2 || t.st[0].nc != 4 || t.st[1].nc != 4 || t.st[0].hi < 20)
            throw std::runtime_error("ds41: eight cards need 4+4 stages with L0 in 20..39 (of the compressed rows only source 20's go to the second)");
    } else if (NCARD == 6) {
        if (t.n != 2 || t.st[0].nc != 4 || t.st[1].nc != 2 || t.st[0].hi < 20)
            throw std::runtime_error("ds41: six cards need 4+2 stages with L0 in 20..39 (of the compressed rows only source 20's go to the second)");
    } else if (NCARD != 4 || t.on()) {
        throw std::runtime_error("ds41: need four cards or two supported stages");
    }
    return t.on() ? t.st[0].hi : L0_DEFAULT;
}

// The server explicitly opts into one additional full window between
// interrupt checks. This is a row bound, never a bound on elapsed time.
constexpr int PROMPT_PAIR_ROWS = 2 * WIDE_PROMPT;
// Rows of a prompt's next `left` that are read before anybody is told (Engine::prompt_segment): all of them in bulk, `least` or more; a pair of windows;
// 0: neither. least 0: no bulk reads. A read that was stopped goes on to where it was going, in one.
inline int segment_rows(size_t left, int least, bool half_read) {
    if (half_read || (least && left >= size_t(least))) return int(std::min<size_t>(left, INT32_MAX));
    return left >= size_t(PROMPT_PAIR_ROWS) ? PROMPT_PAIR_ROWS : 0;
}

inline bool server_prompt_pairs_option(bool capable, bool overlap, int stride) {
    const auto mode = env_int("FNX_DS41_SERVER_PROMPT_PAIRS", 0);
    if (!mode) return false;
    if (mode != 1 || !capable || overlap || stride != 1)
        throw std::runtime_error("FNX_DS41_SERVER_PROMPT_PAIRS: need 1, 32-row prompt pipeline, no admission overlap, stride 1");
    return true;
}

// The server is the only writer of decoding/paused slot state during a
// read. Input can request STOP or YIELD, but cannot start another decoder.
template<class Slots>
bool idle_text_prompt(bool enabled, bool images, const Slots& slots) {
    if (!enabled || images) return false;
    for (const auto& slot : slots)
        if (slot.decoding || slot.paused) return false;
    return true;
}

inline int chained_windows(bool enabled, bool progress, bool submitted, bool dump, size_t n, int width) {
    if (!enabled || progress || submitted || dump) return 0;
    if (width != MAXT && width != WIDE_PROMPT) throw std::runtime_error("ds41: invalid pipeline shape");
    return n >= 2u * width ? int(n / width) : 0;
}

// No speculative rows. The successor's embedding and Engram rows see the
// already committed history, the complete predecessor and then its own IDs.
inline int prompt_input(const std::vector<int>& history, const std::vector<int>* previous,
                        const std::vector<int>& current, int pos) {
    if (pos < 0) throw std::runtime_error("ds41: invalid prompt position");
    size_t q = pos;
    if (q < history.size()) return history[q];
    q -= history.size();
    if (previous) {
        if (q < previous->size()) return (*previous)[q];
        q -= previous->size();
    }
    return current.at(q);
}

// Schedule full windows through two physical slots. Queue the older ticket
// on every downstream stage before allowing its successor onto stage zero.
// No host callback, state save, lane change or partial commit in this loop.
template<class Launch, class Submit, class Settle>
void prompt_chain(int count, Launch launch, Submit submit, Settle settle) {
    if (count < 2) throw std::runtime_error("ds41: expected two prompt windows");
    auto older = launch(0);
    for (int i=1; i<count; ++i) {
        submit(older);
        auto younger = launch(i);
        settle(older);
        older = younger;
    }
    submit(older);
    settle(older);
}
} // namespace fnx::ds41
