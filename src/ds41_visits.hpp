// FNX_DS41_READ_LINE: prompts read one behind the other. While one is on the second stage the next begins on the first, where nothing would have to do otherwise.
//
// A piece of a prompt visits the stages in an order of its own, each for some layers: today the first four cards and then the others. This file is who has a stage's
// cards when, and who waits for whom. One thread a stage makes the visits there one after another, and one more looks up the pieces' rows in the host's tables. A
// visit that has begun ends, and nobody who has a stage waits for another one: whatever the order of a piece's visits, the line goes on.
//
// No CUDA in here: what a visit does on the cards is the caller's (ds41_bulk.cu), and tools/ds41_visits_test.cpp has visits without any.
#pragma once

#include "env.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fnx::ds41 {

// FNX_DS41_READ_LINE=1: the next prompt is made ready while one is being read. 2: and it begins on the first stage as soon as that is free. 0: neither.
// FNX_DS41_READ_LINE_ROWS: tokens of two prompts on their way together, at most; a larger second one waits until the first is through. A window that gets in between
// waits for the CPU's part in a layer of each, and so for no more than beside one chunk of so many rows.
// FNX_DS41_READ_LINE_STAND_MS: how long whoever writes stands still for reads that have the cards to themselves. Then, once what was begun by that time is done (a first word,
// a request let in), everybody has a window between a read's layers.
// FNX_DS41_READ_LINE_BESIDE_TO=N: one read alone in line shares the cards with whoever writes, window by window, from FNX_DS41_BULK_BESIDE_FROM tokens on, but only below N. A larger one has them to itself,
// as a short one has, and whoever writes gets a window once they have stood still for so long. 0: no such limit.
// FNX_DS41_READ_LINE_IN_TURN=S, for measuring: for S seconds of the box's monotonic clock the server reads so and for as many as without, over and over, and the log
// says when. Two loads of one setting differ by as much as this is to be judged by.
struct ReadLine {
    int how = 0;
    int stand_ms = 150;
    int in_turn_s = 0;
    int rows = 2048;
    int beside_to = 0;
    int together() const { return how == 2 ? rows : 0; }
    bool on(double clock_s) const { return how && (!in_turn_s || (long long) (clock_s / in_turn_s) % 2 == 0); }
};
inline ReadLine read_line_option(bool bulk) {
    const auto how = env_int("FNX_DS41_READ_LINE", 0), stand = env_int("FNX_DS41_READ_LINE_STAND_MS", 150), turn = env_int("FNX_DS41_READ_LINE_IN_TURN", 0),
               rows = env_int("FNX_DS41_READ_LINE_ROWS", 2048), beside = env_int("FNX_DS41_READ_LINE_BESIDE_TO", 0);
    if (how < 0 || how > 2) throw std::runtime_error("FNX_DS41_READ_LINE: 0, 1 or 2");
    if (stand < 20 || stand > 10000) throw std::runtime_error("FNX_DS41_READ_LINE_STAND_MS: 20 to 10000");
    if (turn < 0 || turn > 3600) throw std::runtime_error("FNX_DS41_READ_LINE_IN_TURN: 0 to 3600 seconds");
    if (rows < 64 || rows > 65536) throw std::runtime_error("FNX_DS41_READ_LINE_ROWS: 64 to 65536");
    if (beside < 0 || beside > 1 << 20) throw std::runtime_error("FNX_DS41_READ_LINE_BESIDE_TO: 0 to 1048576 tokens");
    if (how && !bulk)
        throw std::runtime_error("FNX_DS41_READ_LINE needs FNX_DS41_BULK_ROWS, _BULK_SHARED and _BULK_BESIDE: such reads go in bulk, and whoever writes gets in between their layers");
    return {int(how), int(stand), int(turn), int(rows), int(beside)};
}

// While it is on, whoever comes to pass() waits there: the threads of the reads in line, where they would launch something more or give the CPU another piece, until a
// window that is due is through. What they have launched by then ends, and they go on where they were.
class HoldBack {
    std::mutex m_;
    std::condition_variable cv_;
    std::atomic<bool> on_{false};
    bool over_ = false;

public:
    void set(bool on) {
        {
            std::lock_guard<std::mutex> l(m_);
            on_ = on && !over_;
        }
        if (!on) cv_.notify_all();
    }
    // A stage has failed, and the line is at its end: nobody is held back from here on. Whoever has to wait for one of these threads on the way out does not wait for a window.
    void let_go() {
        {
            std::lock_guard<std::mutex> l(m_);
            over_ = true, on_ = false;
        }
        cv_.notify_all();
    }
    void pass() {
        if (!on_.load()) return;
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [&] { return !on_.load(); });
    }
};

struct Visit {
    int stage = 0, lo = 0, hi = 0;   // layers [lo, hi) on that stage's cards
};
struct InLine {   // a piece on its way, as the rule below sees it
    const std::vector<Visit>* visits = nullptr;
    int lane = 0, size = 0;  // size: its tokens
    size_t next = 0;         // its visits before this one have ended
    bool on_cards = false;   // this one has begun
    bool ready = false;      // its rows are there: the first may begin
    bool through() const { return next >= visits->size(); }
};
// Which of the pieces, the oldest first, a free stage takes; -1: none now. The oldest that needs it, and so one that has begun before a new one. Two pieces of a lane
// keep their order at every visit, as the rows of the later one go into the lane's rings behind the other's. A new one begins beside others as long as it and all before
// it that are not through have no more tokens than `together`, so that none goes before one that waits for room; 0: when all before it are through.
inline int next_visit(const std::vector<InLine>& line, int stage, int together) {
    int on_way = 0;   // tokens of those before this one that are not through
    for (size_t i = 0; i < line.size(); ++i) {
        const auto& p = line[i];
        if (p.through()) continue;
        const bool room = p.next || p.on_cards || !on_way || on_way + p.size <= together;
        on_way += p.size;
        if (!room || p.on_cards || (*p.visits)[p.next].stage != stage || (!p.next && !p.ready)) continue;
        bool waits = false;
        for (size_t k = 0; k < i; ++k) waits = waits || (line[k].lane == p.lane && line[k].next <= p.next);
        if (!waits) return int(i);
    }
    return -1;
}

// How the line stands, all of it in one look. Asked for one thing after the other, a prompt that begins and is through in between would be through, and not begun.
struct LineLook {
    uint64_t news = 0;   // how often something was new so far: a visit has begun or ended, or poke(). Whoever waits behind this number misses nothing that comes after the look
    std::chrono::steady_clock::time_point moved{};   // when the line last got on: a visit began or ended, or one was posted with nobody unfinished before it. Another behind one that is stuck is no sign of that, nor is a poke()
    struct One {
        long id = 0;
        bool begun = false, through = false;   // through: of every stage
        bool unwanted = false;                 // a stage was about to begin it, and nobody wanted it any more (Piece::unwanted): it never begins, and waits for drop()
    };
    std::vector<One> line;   // the oldest first
};

class VisitLine {
public:
    struct Piece {
        int lane = 0, size = 1;                          // its tokens
        std::vector<Visit> visits;
        std::vector<std::function<void()>> rows;         // its rows in the host's tables, a step at a time, in order, on a thread of the line's
        size_t before = 1;                               // so many of the steps before its first visit begins
        std::function<void(long id, size_t n)> visit;    // its n-th visit, on that stage's thread. The stage is free again when it returns; when it throws no other visit begins
        std::function<bool()> unwanted;                  // nobody wants it any more. Asked by a stage that is about to begin it, under the lock it is taken up with, so it may wait for nothing. Null: somebody does
    };

    // broken: of whoever has the rooms the pieces work in, as BulkFlow has it: set for good once anything has failed here, and then nobody is taken any more.
    // most: pieces on their way at once, from post() to collect(); together: next_visit's
    VisitLine(std::atomic<bool>& broken, int stages, size_t most, int together) : broken_(broken), most_(most), together_(together) {
        threads_.push_back(std::thread([this] { guarded([this] { look_up(); }); }));
        for (int s = 0; s < stages; ++s) threads_.push_back(std::thread([this, s] { guarded([this, s] { visits(s); }); }));
    }
    ~VisitLine() {   // (what has begun ends first)
        {
            std::lock_guard<std::mutex> l(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : threads_) t.join();
    }
    VisitLine(const VisitLine&) = delete;
    VisitLine& operator=(const VisitLine&) = delete;

    // All below on the thread of whoever has the line. What failed on one of its own is thrown by the next of these calls, and the line is of no more use.
    long post(Piece p) {
        std::unique_lock<std::mutex> l(m_);
        check();
        if (p.visits.empty() || !p.visit || p.size < 1) throw std::logic_error("ds41 read line: a piece without a visit, or of no tokens");
        if (line_.size() >= most_) throw std::logic_error("ds41 read line: more than " + std::to_string(most_) + " prompts on their way");
        auto o = std::make_shared<One>();
        o->piece = std::move(p), o->id = ++ids_;
        o->at.visits = &o->piece.visits, o->at.lane = o->piece.lane, o->at.size = o->piece.size, o->at.ready = !o->piece.before;
        if (std::all_of(line_.begin(), line_.end(), [](const auto& before) { return before->at.through(); })) moved_ = std::chrono::steady_clock::now();
        line_.push_back(o);
        l.unlock();
        cv_.notify_all();
        return ids_;
    }
    // A piece that has not begun leaves the line as if it had never been there; false: it has begun, and goes on.
    bool drop(long id) {
        std::unique_lock<std::mutex> l(m_);
        check();
        const auto o = find(id);
        if (o->at.next || o->at.on_cards) return false;
        o->dropped = true;
        cv_.wait(l, [&] { return broken_ || !o->looking; });   // (its rows go where the next one's will)
        check();
        line_.erase(std::find(line_.begin(), line_.end(), o));
        return true;
    }
    LineLook look() const {
        std::lock_guard<std::mutex> l(m_);
        check();
        LineLook now{news_, moved_, {}};
        for (const auto& o : line_) now.line.push_back({o->id, o->at.on_cards || o->at.next, o->at.through(), o->dropped});
        return now;
    }
    // It is through, and its place is somebody else's.
    void collect(long id) {
        std::unique_lock<std::mutex> l(m_);
        check();
        const auto o = find(id);
        if (!o->at.through()) throw std::logic_error("ds41 read line: prompt " + std::to_string(id) + " is still on its way");
        line_.erase(std::find(line_.begin(), line_.end(), o));
        l.unlock();
        cv_.notify_all();
    }
    size_t size() const {
        std::lock_guard<std::mutex> l(m_);
        return line_.size();
    }
    void wait(uint64_t seen, double ms) {   // until something is new since the look that said `seen`, `ms` at most
        std::unique_lock<std::mutex> l(m_);
        told_.wait_for(l, std::chrono::duration<double, std::milli>(std::clamp(ms, 0., 1000.)), [&] { return broken_ || news_ != seen; });
        check();
    }
    void poke() {   // from any thread: there is something else to look at
        {
            std::lock_guard<std::mutex> l(m_);
            ++news_;
        }
        told_.notify_all();
    }

    // Within a visit: until so many steps of the piece's rows have been made.
    void rows_there(long id, size_t steps) {
        std::unique_lock<std::mutex> l(m_);
        const auto o = find(id);
        cv_.wait(l, [&] { return broken_ || o->steps >= steps; });
        if (broken_) throw std::runtime_error("ds41 read line: another thread failed");
    }

private:
    struct One {
        Piece piece;
        long id = 0;
        InLine at;
        size_t steps = 0;       // of its rows
        bool looking = false, dropped = false;
    };
    using Ref = std::shared_ptr<One>;

    void check() const {
        if (failed_) std::rethrow_exception(failed_);
        if (broken_) throw std::runtime_error("ds41 bulk: a read has failed before, and its buffers may still be written to: no other is made with them");
    }
    Ref find(long id) const {
        for (const auto& o : line_)
            if (o->id == id) return o;
        throw std::logic_error("ds41 read line: no prompt " + std::to_string(id));
    }
    template <class F> void guarded(F f) {
        try {
            f();
        } catch (...) {
            {
                std::lock_guard<std::mutex> l(m_);   // (the flag and what failed at once: whoever is about to begin something here asks for the flag under this lock)
                broken_ = true;
                if (!failed_) failed_ = std::current_exception();
            }
            cv_.notify_all(), told_.notify_all();
        }
    }
    void look_up() {
        std::unique_lock<std::mutex> l(m_);
        for (;;) {
            Ref o;
            cv_.wait(l, [&] {
                for (const auto& x : line_)
                    if (!o && !x->dropped && x->steps < x->piece.rows.size()) o = x;
                return stop_ || broken_ || o;
            });
            // (where the line ends, a visit that has begun may still wait for its rows)
            if (broken_ || (stop_ && (!o || !(o->at.on_cards || o->at.next)))) return;
            o->looking = true;
            l.unlock();
            o->piece.rows[o->steps]();
            l.lock();
            o->looking = false;
            if (++o->steps >= o->piece.before) o->at.ready = true;
            cv_.notify_all();
        }
    }
    void visits(int stage) {
        std::unique_lock<std::mutex> l(m_);
        for (;;) {
            Ref o;
            cv_.wait(l, [&] {
                std::vector<InLine> all;
                std::vector<Ref> who;
                for (const auto& x : line_) {
                    if (!x->dropped && !x->at.next && !x->at.on_cards && x->piece.unwanted && x->piece.unwanted()) x->dropped = true, ++news_, told_.notify_all();
                    if (!x->dropped) all.push_back(x->at), who.push_back(x);
                }
                const int i = next_visit(all, stage, together_);
                o = i < 0 ? nullptr : who[size_t(i)];
                return stop_ || broken_ || o;
            });
            if (stop_ || broken_) return;
            o->at.on_cards = true, ++news_, moved_ = std::chrono::steady_clock::now();
            const size_t n = o->at.next;
            l.unlock();
            told_.notify_all();
            o->piece.visit(o->id, n);
            l.lock();
            o->at.on_cards = false, ++o->at.next, ++news_, moved_ = std::chrono::steady_clock::now();
            cv_.notify_all(), told_.notify_all();
        }
    }

    std::atomic<bool>& broken_;
    const size_t most_;
    const int together_;
    mutable std::mutex m_;
    std::condition_variable cv_, told_;   // for the line's own threads and whoever waits on them; for whoever has the line
    std::deque<Ref> line_;                // the oldest first
    long ids_ = 0;
    uint64_t news_ = 0;
    std::chrono::steady_clock::time_point moved_{};
    bool stop_ = false;
    std::exception_ptr failed_;           // what failed first, for whoever has the line. That something has is broken_'s to say
    std::vector<std::thread> threads_;
};

}  // namespace fnx::ds41
