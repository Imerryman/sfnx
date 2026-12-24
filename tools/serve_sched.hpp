// Two persistent lane groups. A step settles the oldest window and launches that group's
// successor behind the other group. A barrier commits both before a prompt or state change.
#pragma once
#include "../src/batch_plan.hpp"
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <deque>
#include <optional>
#include <utility>
#include <vector>

namespace sfnx {
// A slot's prompt has been read, and it decodes from here on. first: its reply's first token, where a window of its own has made that; else the next window makes it,
// with drafts like every window after it (FNX_DS41_DRAFT_FIRST). x: its lane's next row. dec: the decoder its lane joins; null: there is none, or the lane is in it
template<class Slot, class Decoder, class Sampling>
void start_decoding(Slot& slot, Decoder* dec, const Sampling& s, int max_new, std::vector<int> prompt, std::optional<int> first) {
    if (first) prompt.push_back(*first);
    slot.decoding = true;
    slot.max_new = max_new;
    slot.produced = first ? 1 : 0;
    slot.rounds = 0;
    slot.x = prompt.back();
    if (dec) dec->join(slot.bl, slot.lane, s, slot.rng, std::move(prompt), first ? 0 : max_new);
}
// The lanes of two windows that begin together: the first half and the rest, in their order.
inline std::vector<std::vector<int>> two_groups(const std::vector<int>& rows) {
    const size_t h = (rows.size() + 1) / 2;
    std::vector<std::vector<int>> out;
    for (size_t b = 0; b < rows.size(); b += h) out.emplace_back(rows.begin() + long(b), rows.begin() + long(std::min(rows.size(), b + h)));
    return out;
}
// The lanes' rows for what begins now, one window or two: `most` of them in each. Then the K/V pages they take, which idle lanes may have to give up
// (make_room); where those do not do, each lane's drafts go as far as the pages it holds, and it keeps its own row. Lane: rows(), cut(rows), its position and how many
// pages of `page` positions it has.
template<class Lane, class Pages, class Room>
void fit_windows(std::vector<Lane>& lanes, bool two, int most, int page, Pages pages_for, Room make_room) {
    std::vector<int> all;
    for (size_t i = 0; i < lanes.size(); ++i) all.push_back(int(i));
    for (const auto& window : two && all.size() >= 2 ? two_groups(all) : std::vector<std::vector<int>>{all}) {
        std::vector<Lane*> of;
        for (int i : window) of.push_back(&lanes[size_t(i)]);
        fnx::cut_to_window(of, most);
    }
    int want = 0;
    for (const auto& l : lanes) want += std::max(0, pages_for(l.pos + l.rows()) - l.pages);
    if (want > 0 && !make_room(want))
        for (auto& l : lanes) l.cut(std::max(1, l.pages * page - 1 - l.pos));
}
template<class Pending> class ServeSched {
    struct Fly { std::vector<int> rows; Pending pending; };
    std::deque<Fly> fly_;
public:
    bool empty() const { return fly_.empty(); }
    template<class Launch> void start(const std::vector<int>& rows, Launch launch) {
        if (!empty()) throw std::runtime_error("serve scheduler: start with pending windows");
        for (auto& group : two_groups(rows)) {
            auto p = launch(group);
            fly_.push_back({std::move(group), std::move(p)});
        }
    }
    template<class Settle, class Ready, class Launch> void step(Settle settle, Ready ready, Launch launch) {
        if (empty()) return;
        Fly f = std::move(fly_.front());
        fly_.pop_front();
        settle(f.pending, f.rows);
        if (ready(f.rows)) {
            f.pending = launch(f.rows);
            fly_.push_back(std::move(f));
        }
    }
    template<class Settle> void drain(Settle settle) {
        while (!empty()) {
            Fly f = std::move(fly_.front());
            fly_.pop_front();
            settle(f.pending, f.rows);
        }
    }
};
} // namespace sfnx
