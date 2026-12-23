// What a bulk read does with the lane it reads for, the cards aside (Engine::prompt_bulk, ds41_prefill.cu). tools/ds41_session_test.cpp reads through the same lines
// without cards.
#pragma once

#include "engine.hpp"

#include <algorithm>
#include <exception>
#include <functional>
#include <vector>

namespace fnx {

// tokens: what the current lane reads next. whole: every row of them goes through every layer. theirs: what others may do between its layers (null: nothing);
// theirs_end: brings to its end what that leaves in flight from one call to the next (null: it leaves nothing). read(beside, beside_end): ds41::Bulk::read, with those; it
// returns how many tokens it read, all of them or as many chunks as it was let.
template <class Read> int Engine::bulk_on_lane(const std::vector<int>& tokens, bool whole, const std::function<bool()>& theirs, const std::function<void()>& theirs_end, Read read) {
    const int was = cur_;
    const auto to = [&]() -> int& { return lanes_[size_t(was)].read_to; };
    const int cut = whole ? to() : std::max(to(), pos_ + int(tokens.size()));   // stopped on its way, what it left out of the early rows counts from its end
    // The chunks go into the lane's rings as they pass, over rows that what it holds still needs. Should the read fail, the history says that nothing has happened,
    // and yet there is no going on from here: only from a checkpoint, or anew.
    to() = LANE_LOST;
    std::exception_ptr stuck;   // theirs failed within a window: their lane cannot be left, and this one's tokens are not for it
    // back: this lane is the current one again behind it. With a window of theirs in flight none can be taken up, so where theirs_end says when that is over it is once, then:
    // nothing of the read asks which lane is the current one.
    const auto as_theirs = [&](const std::function<bool()>& work, bool back) {
        std::exception_ptr failed;
        bool any = false;
        admission_prefill_ = false;
        try { any = work(); } catch (...) { failed = std::current_exception(); }
        admission_prefill_ = true;
        if (back) try { use_lane(was); } catch (...) { stuck = failed ? failed : std::current_exception(); }
        if (failed || stuck) std::rethrow_exception(failed ? failed : stuck);
        return any;
    };
    std::function<bool()> beside;
    std::function<void()> beside_end;
    if (theirs) beside = [&] { return as_theirs(theirs, !theirs_end); };
    if (theirs && theirs_end) beside_end = [&] { as_theirs([&] { return theirs_end(), true; }, true); };
    const int rows = read(beside, beside_end);
    if (stuck) std::rethrow_exception(stuck);
    history_.insert(history_.end(), tokens.begin(), tokens.begin() + rows);
    pos_ += rows;
    to() = cut;   // (last: until its tokens are in the history the lane is lost, if only for want of memory)
    return rows;
}

}  // namespace fnx
