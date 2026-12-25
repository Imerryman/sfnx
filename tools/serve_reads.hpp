// While prompts are on their way through the stages one behind the other (FNX_DS41_READ_LINE, tools/sfnx.cpp): what the server's thread does next. It is the one thread
// that calls the engine, and so has everything between two pieces of a read to do: windows for whoever writes, a read's end and its first word, and the next request.
//
// So wherever it waits, what only it can bring about has to happen, or the wait has no end. It waits for the next line, for those on their way to be through, and for pages (Server::run, admit):
//
//   on their way       | nobody writes            | somebody can write            | the only writer has no page | several write, no page     | only paused ones
//   the oldest through | its end                  | a window if due, else its end | its end                     | a window: one is put aside | its end
//   none through       | sleep until news         | a window if due, else sleep   | sleep until news            | a window: one is put aside | sleep until news
//   nobody             | the next line, or refuse | a window                      | a window: idle lanes give   | a window: one is put aside | one comes back
//
// (reads_next() below has the first two rows, Server::decode_step the last one, and Server::go_on and run() see to it that whoever waits asks the right one.)
// A window is due when whoever writes has stood still for `stand_ms`; if that comes to be behind something else that has begun by then (a first word, a request let in, a copy), it is next behind that.
// Where the thread waits for the next line, another request is let in ahead of the sleep, and of the windows beside a long read: when the youngest on its way has its answer, there is room for one more
// (`most`) and nobody is paused. Where idle lanes have no page left to give to the only one who writes, with nobody on the way, their conversation has outgrown the pool and the engine ends, as it always did.
// Whoever writes can always go on as in main, for in no window do they meet a page that main would not know of: it is free, or some lane's that writes, is being read or in line, or is idle. A prompt in line has the
// pages of its own rows from its posting on, and gets through without this thread. One that is being let in (Server::line_in) has none but its lane's, and that lane is nobody's to take, as with every read (Server::reading): the last
// window comes before it is decided what it goes on from (Session::begin_), and none from there to its posting, copies of conversations included. So a writer without a page takes a free one, then those of the
// idle lanes, the longest unused first, and after that the table above holds: they wait for a read's end, or one of them is put aside.
// A stop is heard until a stage has begun the prompt: the stage asks as it is about to (VisitLine), and this thread takes the prompt out of the line. Behind that the read ends, and the request with it, cancelled.
// News is a visit that began or ended, or a line from the front end; a window that found no page is not tried again before there is some. Every field ends: a read gets through without this thread, its end
// makes a writer or an end, a writer has max_new, and an end frees pages. The next request is not let in while the thread waits for something else or somebody is paused, so their line gets empty.
// One that is being let in already is another matter: in a window of its own, before an idle conversation makes room for it or before its copies, those who write may find no page, and one of them is put aside. The
// request goes on all the same, in line too. Whoever was put aside waits until that line is empty, and it gets empty, as nobody comes behind this one.
// Host arithmetic: tools/ds41_visits_test.cpp. The whole of it: any_order() in tools/sfnx_server_test.cpp.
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
constexpr double READS_LOOK_MS = 1000;   // no news is missed by a longer wait. But every ten seconds the front end is told who has to wait, and that is done at each step (Server::say_waits)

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
