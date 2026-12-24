// While prompts are on their way through the stages one behind the other (FNX_DS41_READ_LINE, tools/sfnx.cpp): what the server's thread does next. It is the one thread
// that calls the engine, and so has everything between two pieces of a read to do: windows for whoever writes, a read's end and its first word, and the next request.
// Host arithmetic: tools/ds41_visits_test.cpp.
#pragma once

#include <algorithm>

namespace sfnx {

struct ReadsNow {
    int on_way = 0;          // reads in line
    bool through = false;    // the oldest has been through every stage: all that is left is its first word
    bool answered = true;    // the youngest's piece has begun, and its request has its answer
    bool asked = false;      // another request to read waits, and may be let in
    bool writers = false;    // somebody writes,
    double stood_ms = 0;     // and had the last window so long ago
    bool fresh = false;      // one of them has come since, and is without a word yet (FNX_DS41_DRAFT_FIRST: that comes out of a window for all)
    bool shared = false;     // the only read on its way is a long one: they go on beside it, window by window
    bool no_page = false;    // their last window found no page for any of them, and nothing has moved since: the next one would not either
};
struct ReadsRule {
    int most = 2;            // reads on their way at once: one for each stage
    double stand_ms = 150;   // whoever writes stands still for so long, whatever there is to read; and then for the one thing that was begun by then
};
struct ReadsNext {
    enum What {
        window,   // for whoever writes
        book,     // the oldest read's end, and its first word
        take,     // the next request
        wait,     // until something is new, `ms` at most
    } what;
    double ms = 0;
};
constexpr double READS_LOOK_MS = 1000;   // nothing is missed by a longer wait: this is only to look again

inline ReadsNext reads_next(const ReadsNow& n, const ReadsRule& r) {
    const double left = r.stand_ms - n.stood_ms;
    const bool writers = n.writers && !n.no_page;
    if (writers && (left <= 0 || n.fresh)) return {ReadsNext::window};
    if (n.through) return {ReadsNext::book};
    if (n.asked && n.answered && n.on_way < r.most) return {ReadsNext::take};
    if (writers && n.shared) return {ReadsNext::window};
    return {ReadsNext::wait, writers ? std::min(left, READS_LOOK_MS) : READS_LOOK_MS};
}

}  // namespace sfnx
