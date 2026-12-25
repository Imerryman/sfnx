// What a bulk read does with the lane it reads for, the cards aside (Engine::prompt_bulk, ds41_prefill.cu). tools/ds41_session_test.cpp reads through the same lines
// without cards.
#pragma once

#include "engine.hpp"

#include <algorithm>
#include <exception>
#include <functional>
#include <vector>

namespace fnx {

// tokens: what the current lane reads next. whole: every row of them goes through every layer. theirs: what others may do between its layers (null: nothing).
// read(beside): ds41::Bulk::read, with that; it returns how many tokens it read, all of them or as many chunks as it was let.
template <class Read> int Engine::bulk_on_lane(const std::vector<int>& tokens, bool whole, const std::function<bool()>& theirs, Read read) {
    const int was = cur_;
    const auto to = [&]() -> int& { return lanes_[size_t(was)].read_to; };
    const int cut = whole ? to() : std::max(to(), pos_ + int(tokens.size()));   // stopped on its way, what it left out of the early rows counts from its end
    // The chunks go into the lane's rings as they pass, over rows that what it holds still needs. Should the read fail, the history says that nothing has happened,
    // and yet there is no going on from here: only from a checkpoint, or anew.
    to() = LANE_LOST;
    std::exception_ptr stuck;   // theirs failed within a window: their lane cannot be left, and this one's tokens are not for it
    std::function<bool()> beside;
    if (theirs) beside = [&] {
        std::exception_ptr failed;
        bool any = false;
        admission_prefill_ = false;
        try { any = theirs(); } catch (...) { failed = std::current_exception(); }
        admission_prefill_ = true;
        try { use_lane(was); } catch (...) { stuck = failed ? failed : std::current_exception(); }
        if (failed || stuck) std::rethrow_exception(failed ? failed : stuck);
        return any;
    };
    const int rows = read(beside);
    if (stuck) std::rethrow_exception(stuck);
    fault_check();   // (a card flagged a neighbour's window beside it: this Engine is done, and the lane has read nothing)
    history_.insert(history_.end(), tokens.begin(), tokens.begin() + rows);
    pos_ += rows;
    to() = cut;   // (last: until its tokens are in the history the lane is lost, if only for want of memory)
    return rows;
}

// The same for a prompt in line (FNX_DS41_READ_LINE): it is posted at one time and booked at another, and in between other lanes are the current one. post():
// Bulk::post, its number in line.
template <class Post> long Engine::line_lend(const std::vector<int>& tokens, bool whole, Post post) {
    int& to = lanes_[size_t(cur_)].read_to;
    LineLane l{cur_, tokens, to, whole ? to : std::max(to, pos_ + int(tokens.size()))};
    to = LANE_LOST;
    long id = 0;
    try {
        id = post();
    } catch (...) {   // (nothing of it has begun)
        lanes_[size_t(l.lane)].read_to = l.was;
        throw;
    }
    in_line_[id] = std::move(l);
    return id;
}
// It is through: its lane is the current one, and holds its tokens.
inline void Engine::line_settle(long id) {
    LineLane& l = in_line_.at(id);
    fault_check();   // (as in bulk_on_lane: its lane stays lost)
    use_lane(l.lane);
    history_.insert(history_.end(), l.tokens.begin(), l.tokens.end());
    pos_ += int(l.tokens.size());
    lanes_[size_t(l.lane)].read_to = l.then;
    in_line_.erase(id);
}
// It never began: its lane is what it was.
inline void Engine::line_return(long id) {
    const LineLane& l = in_line_.at(id);
    lanes_[size_t(l.lane)].read_to = l.was;
    in_line_.erase(id);
}

}  // namespace fnx
