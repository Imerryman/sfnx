// Only adjacent full prompt windows, in a segment that cannot be interrupted.
// A successor always reads from the same lane. Its input IDs are known before
// inference and its predecessor can only be committed whole.
#pragma once
#include "ds41_prefill_plan.hpp"
#include "pipe.hpp"
#include <vector>

namespace fnx::ds41 {
inline bool prompt_pipeline_option(bool full_pool) {
    const auto mode = env_int("FNX_DS41_PROMPT_PIPELINE", 0);
    if (!mode) return false;
    const char* path = std::getenv("FNX_DS41_PREFILL");
    if (mode != 1 || !full_pool || env_int("FNX_TIER_ADMIT", 1) != 0 ||
        env_int("FNX_DS41_ADMIT_OVERLAP", 0) || (path && std::strcmp(path, "simple")) ||
        env_int("FNX_GRAPH_SLOTS", 3) < 2)
        throw std::runtime_error("FNX_DS41_PROMPT_PIPELINE: need 1, six-card frozen CPU, ordinary prefill, no overlap hook, >=2 graphs");
    return true;
}

// Loader only, before any scheduler lookup. Both stages() and stage_slots()
// cache their first result. An explicit FNX_STAGES still takes precedence.
inline const StageTable& prompt_stage_table(bool pipeline) {
    stages_default() = NCARD == 6 ? "0-3:0-27,4-5:27-40" : "";
    const auto& table = stages();
    if (pipeline && (table.n != 2 || stage_slots() < 2))
        throw std::runtime_error("ds41: prompt pipeline requires two stages and at least two slots");
    return table;
}

// The server explicitly opts into one additional full window between
// interrupt checks. This is a row bound, never a bound on elapsed time.
constexpr int PROMPT_PAIR_ROWS = 2 * WIDE_PROMPT;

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
