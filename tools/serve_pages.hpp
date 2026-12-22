// Which of the lanes about to decode go on when the K/V pool is short and no idle lane has a page to give (tools/sfnx.cpp). Host arithmetic:
// tools/batch_plan_test.cpp.
#pragma once

#include <vector>

namespace sfnx {

struct PageTurn {
    enum What {
        run,     // `lanes` do, the others sit this window out
        wait,    // none does until the prompt being read is in
        pause,   // one of them is to be put aside for the others' pages
        full,    // one lane alone has outgrown the pool
    } what;
    std::vector<int> lanes;
};
// needs(lane): it takes a page for its next window. reading: a prompt is being read, on a lane that is none of these. That one took all the
// pages of its prompt as it began (it was let in on their being there), so a lone lane beside it may find none: it has to wait, for nobody can be
// paused, and once the prompt is in there are two to choose from.
template <class Needs> PageTurn page_turn(const std::vector<int>& lanes, int free, bool reading, Needs needs) {
    PageTurn t{PageTurn::run, {}};
    for (int i : lanes) {
        const bool page = needs(i);
        if (page && free < 1) continue;
        t.lanes.push_back(i);
        free -= page;
    }
    if (t.lanes.empty()) t.what = lanes.size() > 1 ? PageTurn::pause : reading ? PageTurn::wait : PageTurn::full;
    return t;
}

}  // namespace sfnx
