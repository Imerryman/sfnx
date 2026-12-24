// A prompt occupies the first ticket. One greedy decoder window can occupy the second.
// Both settle at this chunk boundary, before another prompt or request can be admitted.
#pragma once

#include "ds41_tier_admit.hpp"
#include "ds41_pool_option.hpp"

#include <algorithm>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace fnx::ds41 {

inline bool admit_overlap_option(bool paired, int stride, bool pool_loaded) {
    const auto flag = env_int("FNX_DS41_ADMIT_OVERLAP", 0);
    if (flag == 0) return false;
    const auto* path = std::getenv("FNX_DS41_PREFILL");
    if (flag != 1 || !paired || stride != 1 || !pool_loaded || !pool_enabled() ||
        tier_admit_option() || (path && std::strcmp(path, "simple") != 0))
        throw std::runtime_error("FNX_DS41_ADMIT_OVERLAP: expected 0 or 1 (paired server, stride 1, frozen CPU pool, ordinary prefill)");
    return true;
}

// Engine::prefill calls this hook only for the duration of the BGEN Session::read.
// A cancelled or refused read must not leave the next request a reference to this one.
class ScopedPromptHook {
    std::function<void(int)>& hook_;
public:
    ScopedPromptHook(std::function<void(int)>& hook, bool enabled, bool images, std::function<void(int)> f)
        : hook_(hook) {
        if (hook_) throw std::runtime_error("DS41 overlap: nested prompt read");
        if (enabled && !images) hook_ = std::move(f);
    }
    ~ScopedPromptHook() { hook_ = nullptr; }
    ScopedPromptHook(const ScopedPromptHook&) = delete;
    ScopedPromptHook& operator=(const ScopedPromptHook&) = delete;
};

template <class Decoder>
class AdmissionTicket {
    struct Round {
        std::vector<int> ids, limits;
        typename Decoder::Pending pending;
        int prompt_rows;
    };
    std::optional<Round> round_;
public:
    bool active() const { return round_.has_value(); }
    int width() const { return (int) round_.value().ids.size(); }
    int prompt_rows() const { return round_.value().prompt_rows; }

    // The prompt already owns its pages. Decline before fitting if a decode might
    // need to evict, pause or cut a lane, or should use both tickets itself.
    template <class Engine, class Slots, class Pages, class Stopped>
    void launch(Engine& engine, Decoder& dec, Slots& slots, int reader, int n, Pages pages_for, Stopped stopped) {
        if (active() || engine.in_flight() != 1 || engine.lane() < 0 || engine.lane() >= engine.lanes() ||
            slots.at(reader).lane != engine.lane())
            throw std::runtime_error("DS41 overlap: expected the reading lane's prompt ticket");
        using Lane = std::remove_reference_t<decltype(slots.front().bl)>;
        std::vector<Lane*> lanes;
        std::vector<int> ids, limits;
        int pages = 0;
        for (int i = 0; i < (int) slots.size(); ++i) {
            auto& s = slots[i];
            if (s.paused) return;
            if (!s.decoding) continue;
            if (s.sat_out || stopped(i) || s.bl.s.temperature != 0) return;
            if (s.lane < 0 || s.lane >= engine.lanes() || s.lane == engine.lane() || s.lane != s.bl.lane ||
                s.produced < 1 || s.produced >= s.max_new)
                throw std::runtime_error("DS41 overlap: invalid decode lane");
            for (auto* lane : lanes)
                if (lane->lane == s.lane) throw std::runtime_error("DS41 overlap: duplicate lane");
            if (lanes.size() == 3) return;
            const int pos = engine.lane_pos(s.lane);
            if (s.bl.rows() > engine.max_ctx() - pos) return;
            pages += std::max(0, pages_for(pos + s.bl.rows()) - engine.lane_pages(s.lane));
            lanes.push_back(&s.bl);
            ids.push_back(i);
            limits.push_back(s.max_new - s.produced);
        }
        if (lanes.empty() || pages > engine.free_pages()) return;
        dec.fit(lanes, limits);
        auto pending = dec.launch(lanes, limits);
        if (engine.in_flight() != 2) throw std::runtime_error("DS41 overlap: missing decoder ticket");
        round_.emplace(Round{std::move(ids), std::move(limits), std::move(pending), n});
    }

    // The reader's ticket is committed before the normal PP callback. Drain this
    // round even if an interrupt arrived after launch. It owns its full output
    // budget until settlement, exactly like an ordinary in-progress decode_step.
    template <class Engine, class Slots, class Emit, class Finish>
    void settle(Engine& engine, Decoder& dec, Slots& slots, Emit emit, Finish finish) {
        if (!active() || engine.in_flight() != 1)
            throw std::runtime_error("DS41 overlap: prompt not committed or no decoder ticket");
        auto& r = *round_;
        const auto got = dec.settle(r.pending, r.limits, [&](int row, int tok) {
            const int id = r.ids.at(row);
            emit(id, tok);
            ++slots[id].produced;
        });
        if (engine.in_flight() || got.size() != r.ids.size())
            throw std::runtime_error("DS41 overlap: incomplete decoder commit");
        for (size_t k = 0; k < r.ids.size(); ++k) {
            const int id = r.ids[k];
            auto& s = slots[id];
            ++s.rounds;
            if (got[k].eos || s.produced >= s.max_new) finish(id, got[k].eos);
        }
        round_.reset();
    }
};

}  // namespace fnx::ds41
