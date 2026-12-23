// Two disjoint greedy row windows per DS41 server step. No ticket survives a return to the input loop.
#pragma once

#include "env.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace fnx::ds41 {

inline bool paired_server_option() {
    const auto flag = env_int("FNX_DS41_SERVER_PAIR", 0);
    if (flag != 0 && flag != 1) throw std::runtime_error("FNX_DS41_SERVER_PAIR: expected 0 or 1");
    return flag == 1;
}

// FNX_DS41_SERVER_PIPE=1: two groups of streams keep a window each on its way (tools/serve_sched.hpp), from two streams on and at any
// temperature, where the pair above starts both, waits for both, and takes four greedy streams at least.
inline bool server_pipe_option(bool pair, int stages, int tickets) {
    const auto flag = env_int("FNX_DS41_SERVER_PIPE", 0);
    if (flag != 0 && flag != 1) throw std::runtime_error("FNX_DS41_SERVER_PIPE: expected 0 or 1");
    if (!flag) return false;
    if (pair) throw std::runtime_error("FNX_DS41_SERVER_PIPE=1 takes the place of FNX_DS41_SERVER_PAIR=1");
    if (stages != 2 || tickets < 2) throw std::runtime_error("FNX_DS41_SERVER_PIPE=1 needs two stages and two tickets");
    return true;
}

// FNX_DS41_SERVER_SLOTS=1: the front end is told (INFO solo=0) that a slot does all the way of a request alone does, drafts and all. Without
// it a stream whose neighbour has ended leaves its slot, and stands still while the next prompt is read: of two agents taking short turns
// the one stood still for every read of the other, with FNX_DS41_BULK_BESIDE too.
inline bool server_slots_option() {
    const auto flag = env_int("FNX_DS41_SERVER_SLOTS", 0);
    if (flag != 0 && flag != 1) throw std::runtime_error("FNX_DS41_SERVER_SLOTS: expected 0 or 1");
    return flag == 1;
}

inline int admission_stride(bool pair) {
    const auto value = env_int("FNX_DS41_ADMIT_STRIDE", 1);
    if (value != 1 && value != 2) throw std::runtime_error("FNX_DS41_ADMIT_STRIDE: expected 1 or 2");
    if (value == 2 && !pair) throw std::runtime_error("FNX_DS41_ADMIT_STRIDE=2 needs FNX_DS41_SERVER_PAIR=1");
    return (int) value;
}

// Use the wire command's image flag even when the embeddings file was empty.
inline bool pace_admission(int stride, int slot, bool images) {
    return stride == 2 && slot >= 0 && !images;
}

// Per BGEN prompt read. Only the optional decode callback can be deferred. Always report PP and
// handle the reader's interrupts first. A single extension costs at most one more prefill chunk.
// The time threshold is a decision at a chunk boundary, not a bound on response gaps.
class AdmissionProgress {
    using Clock = std::chrono::steady_clock;
    Clock::time_point last_{};
    bool recent_ = false;
public:
    void served(Clock::time_point now) {
        last_ = now;
        recent_ = true;
    }

    template <class Slots, class Stopped>
    bool defer(int done, int total, Clock::time_point now, const Slots& slots, Stopped stopped) {
        constexpr auto limit = std::chrono::ceil<Clock::duration>(std::chrono::milliseconds(300));
        const bool eligible = recent_ && done > 0 && total > 1 && done < total - 1 && now >= last_ &&
                              (last_ > Clock::time_point::max() - limit || now < last_ + limit);
        recent_ = false;
        if (!eligible) return false;
        bool active = false;
        for (int i = 0; i < (int) slots.size(); ++i) {
            const auto& s = slots[(size_t) i];
            if (s.paused) return false;
            if (!s.decoding) continue;
            if (s.sat_out || s.bl.s.temperature != 0 || stopped(i)) return false;
            active = true;
        }
        return active;
    }
};

inline void require_pair_support(bool block, int slots, int stages, int tickets) {
    if (!block || slots < 4 || slots > 6 || stages != 2 || tickets < 2)
        throw std::runtime_error("FNX_DS41_SERVER_PAIR: need block drafts, 4..6 slots, two stages and two tickets");
}

// rows already excludes stopped and paused slots. Check the full unfitted demand before touching
// draft vectors. If parking or page arbitration might be needed, leave it to the usual single window.
// Keep the groups intact only until both commits. In particular, slot cleanup and tier reporting can
// inspect shared engine state, so defer both until all tickets have settled.
template <class Engine, class Decoder, class Slots, class Pages, class Emit, class Finish>
bool paired_server_step(Engine& engine, Decoder& dec, Slots& slots, const std::vector<int>& rows,
                        Pages pages_for, Emit emit, Finish finish) {
    if (rows.size() < 4 || rows.size() > 6 || engine.in_flight()) return false;

    using Lane = std::remove_reference_t<decltype(slots.front().bl)>;
    struct Group {
        std::vector<Lane*> lanes;
        std::vector<int> ids, limit;
        typename Decoder::Pending pending;
    };
    std::array<Group, 2> groups;
    int pages = 0;
    for (size_t r = 0; r < rows.size(); ++r) {
        const int id = rows[r];
        auto& s = slots.at(id);
        if (!s.decoding || s.paused || s.sat_out || s.bl.s.temperature != 0) return false;
        if (s.lane < 0 || s.lane >= engine.lanes() || s.bl.lane != s.lane || s.produced < 1 || s.produced >= s.max_new)
            throw std::runtime_error("DS41 paired server: invalid active slot");
        for (size_t i = 0; i < r; ++i)
            if (slots[rows[i]].lane == s.lane) throw std::runtime_error("DS41 paired server: duplicate lane");
        const int pos = engine.lane_pos(s.lane);
        if (s.bl.rows() > engine.max_ctx() - pos) return false;
        pages += std::max(0, pages_for(pos + s.bl.rows()) - engine.lane_pages(s.lane));
        Group& g = groups[r % 2];
        g.lanes.push_back(&s.bl);
        g.ids.push_back(id);
        g.limit.push_back(s.max_new - s.produced);
    }
    if (pages > engine.free_pages()) return false;
    for (auto& g : groups) dec.fit(g.lanes, g.limit);
    for (auto& g : groups) g.pending = dec.launch(g.lanes, g.limit);
    std::array<bool, 6> ended{};
    for (size_t k = 0; k < groups.size(); ++k) {
        Group& g = groups[k];
        const auto got = dec.settle(g.pending, g.limit, [&](int r, int token) {
            const int id = g.ids.at(r);
            emit(id, token);
            ++slots[id].produced;
        });
        for (size_t i = 0; i < g.ids.size(); ++i) {
            auto& s = slots[g.ids[i]];
            ++s.rounds;
            ++s.paired_rounds;
            ended[2 * i + k] = got.at(i).eos;
        }
    }
    if (engine.in_flight()) throw std::runtime_error("DS41 paired server: uncommitted ticket");
    for (size_t r = 0; r < rows.size(); ++r) {
        const auto& s = slots[rows[r]];
        if (ended[r] || s.produced >= s.max_new) finish(rows[r], ended[r]);
    }
    return true;
}

}  // namespace fnx::ds41
