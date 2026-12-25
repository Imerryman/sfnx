// Two persistent lane groups. A step settles the oldest window and launches that group's
// successor behind the other group. A barrier commits both before a prompt or state change.
#pragma once
#include "../src/batch_plan.hpp"
#include "../src/env.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <deque>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace sfnx {
// A slot's prompt has been read, and it decodes from here on. first: its reply's first token, where a window of its own has made that; else the next window makes it,
// with drafts like every window after it (FNX_DS41_DRAFT_FIRST), or without (drafts false: one row). x: its lane's next row. dec: the decoder its lane joins; null: there is
// none, or the lane is in it
template<class Slot, class Decoder, class Sampling>
void start_decoding(Slot& slot, Decoder* dec, const Sampling& s, int max_new, std::vector<int> prompt, std::optional<int> first, bool drafts = true) {
    if (first) prompt.push_back(*first);
    slot.decoding = true;
    slot.max_new = max_new;
    slot.produced = first ? 1 : 0;
    slot.rounds = 0;
    slot.x = prompt.back();
    if (dec) dec->join(slot.bl, slot.lane, s, slot.rng, std::move(prompt), first || !drafts ? 0 : max_new);
}
// The lanes of two windows that begin together: the first half and the rest, in their order.
inline std::vector<std::vector<int>> two_groups(const std::vector<int>& rows) {
    const size_t h = (rows.size() + 1) / 2;
    std::vector<std::vector<int>> out;
    for (size_t b = 0; b < rows.size(); b += h) out.emplace_back(rows.begin() + long(b), rows.begin() + long(std::min(rows.size(), b + h)));
    return out;
}
// As ServeSched begins with them. fresh: one of them that has just joined and has no word yet (-1: nobody). It goes with the first window, in which its one row is hardly noticed. Two streams have that
// window between them, and one each from the next on.
inline std::vector<std::vector<int>> first_groups(const std::vector<int>& rows, int fresh) {
    auto groups = two_groups(rows);
    const auto in = [&](const std::vector<int>& v) { return std::find(v.begin(), v.end(), fresh) != v.end(); };
    if (rows.size() == 2 && in(rows)) groups = {rows};
    else if (groups.size() == 2 && in(groups[1])) {
        *std::find(groups[1].begin(), groups[1].end(), fresh) = groups[0].back(), groups[0].back() = fresh;
        for (auto& g : groups) std::sort(g.begin(), g.end());
    }
    return groups;
}
// FNX_DS41_BALANCE=1: where two windows begin with nothing on its way, three to six streams are shared out by the rows that each has in hand, and no longer the first half and the rest: a wide window
// keeps both stages waiting, turn after turn, for the groups stay as they are until the next such start. slots: the streams in their order, have: their rows. Of all halves (the first as large as ever, with
// `fresh` in it) the one with the fewest rows over `most`, then the smallest difference between the two, then the fewest streams that change sides, then the lowest slots. It counts only if fewer rows are
// over, or as few and the difference is smaller by two or more; else all is as ever.
struct Balance {
    std::vector<int> order;   // the slots, the first window's before the second's: two_groups() makes these two of them
    std::array<int, 2> before{}, after{};   // each window's rows, uncut
    int moved = 0;
    bool other = false;       // the halves are not today's
};
inline Balance balance_groups(const std::vector<int>& slots, const std::vector<int>& have, int most, int fresh = -1) {
    const size_t n = slots.size(), h = (n + 1) / 2;
    Balance out;
    out.order = slots;
    if (n < 3 || n > 6 || have.size() != n) return out;
    const auto today = first_groups(slots, fresh);
    const auto in_first = [&](int s) { return std::find(today[0].begin(), today[0].end(), s) != today[0].end(); };
    struct Cost {
        int over = 0, gap = 0, moved = 0;
        std::vector<int> first;
        std::array<int, 2> rows{};
        bool operator<(const Cost& o) const { return std::tie(over, gap, moved, first) < std::tie(o.over, o.gap, o.moved, o.first); }
    };
    const auto cost = [&](unsigned half) {
        Cost c;
        for (size_t i = 0; i < n; ++i) {
            const bool a = half >> i & 1;
            c.rows[a ? 0 : 1] += have[i];
            if (a) c.first.push_back(slots[i]), c.moved += !in_first(slots[i]);
        }
        for (int r : c.rows) c.over += std::max(0, r - most);
        c.gap = std::abs(c.rows[0] - c.rows[1]);
        return c;
    };
    unsigned was = 0;
    for (size_t i = 0; i < n; ++i) was |= unsigned(in_first(slots[i])) << i;
    const Cost base = cost(was);
    Cost best = base;
    unsigned half = was;
    for (unsigned x = 0; x < 1u << n; ++x) {
        size_t bits = 0;
        bool has = false;
        for (size_t i = 0; i < n; ++i) bits += x >> i & 1, has = has || ((x >> i & 1) && slots[i] == fresh);
        if (bits != h || (!has && std::find(slots.begin(), slots.end(), fresh) != slots.end())) continue;
        if (Cost c = cost(x); c < best) best = std::move(c), half = x;
    }
    out.before = out.after = base.rows;
    if (best.over == base.over && base.gap - best.gap < 2) return out;   // (never more rows over than today's: that comes first in what it costs)
    out.after = best.rows, out.moved = best.moved, out.other = true;
    out.order.clear();
    for (const unsigned side : {1u, 0u})
        for (size_t i = 0; i < n; ++i)
            if ((half >> i & 1) == side) out.order.push_back(slots[i]);
    return out;
}
// FNX_DS41_BALANCE: 0, 1, or a lab's file whose first character says which at every start, so that one load can have it both ways. FNX_DS41_BALANCE_LOG=1: a line for every start of three streams or more, the
// halves of both kinds in it whichever is taken, and one for the rows of its first eight windows and when each began
class BalanceOption {
    bool on_ = false;
    std::string file_;
public:
    bool log = false;
    BalanceOption() = default;
    explicit BalanceOption(bool two_windows) {
        const char* v = std::getenv("FNX_DS41_BALANCE");
        const std::string s = v ? v : "";
        log = fnx::env_flag("FNX_DS41_BALANCE_LOG");
        if (s.find('/') != std::string::npos) file_ = s;
        else if (s == "1") on_ = true;
        else if (!s.empty() && s != "0") throw std::runtime_error("FNX_DS41_BALANCE: 0, 1 or a file's path, not '" + s + "'");
        if (any() && !two_windows) throw std::runtime_error("FNX_DS41_BALANCE and FNX_DS41_BALANCE_LOG are for two windows on their way: set FNX_DS41_SERVER_PIPE=1, or unset them");
        if (!file_.empty() && !read()) throw std::runtime_error("FNX_DS41_BALANCE: " + file_ + " does not begin with 0 or 1");
    }
    bool any() const { return on_ || log || !file_.empty(); }
    bool now() {   // (a file that cannot be read just now changes nothing)
        if (!file_.empty()) (void) read();
        return on_;
    }
private:
    bool read() {
        std::FILE* f = std::fopen(file_.c_str(), "r");
        const int c = f ? std::fgetc(f) : EOF;
        if (f) std::fclose(f);
        if (c == '0' || c == '1') on_ = c == '1';
        return c == '0' || c == '1';
    }
};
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
    const Pending* next() const { return fly_.empty() ? nullptr : &fly_.front().pending; }   // the window that settles next: in step's settle(), the other group's
    // fresh: first_groups()
    template<class Launch> void start(const std::vector<int>& rows, Launch launch, int fresh = -1) {
        if (!empty()) throw std::runtime_error("serve scheduler: start with pending windows");
        for (auto& group : first_groups(rows, fresh)) {
            auto p = launch(group);
            fly_.push_back({std::move(group), std::move(p)});
        }
    }
    template<class Settle, class Ready, class Launch> void step(Settle settle, Ready ready, Launch launch) {
        if (empty()) return;
        Fly f = std::move(fly_.front());
        fly_.pop_front();
        settle(f.pending, f.rows);
        if (empty() && f.rows.size() > 1) {   // (they began in one window)
            if (ready(f.rows))
                for (auto& group : two_groups(f.rows)) {
                    auto p = launch(group);
                    fly_.push_back({std::move(group), std::move(p)});
                }
            return;
        }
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
