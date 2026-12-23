// FNX_DS41_STAGE_QUEUE=1: who gets a stage's cards next. Without it whoever launches first has them, and what waits for something off the cards
// waits in their streams, in front of everybody else.
//
// A stage's cards do one job at a time and finish it: a window's part, or a stretch of a read's layer that has all it needs. One runs and one more may
// lie behind it, so that the cards never wait for the host. Who that is, is settled when the one before it starts:
//
//   1. a window that has waited 30 ms;
//   2. a read's stretch;
//   3. any other window;
//   4. a window whose rows the stage before is still making, and only on idle cards: it would stand there and wait. Not before the part that makes them is
//      on its cards: whoever held that stage and waited for this one's cards would wait for himself.
//
// Of two stretches the one that asked first; windows keep their order, whichever is seen to be ready first. Behind a window's last part the stage is kept
// for its sampler and, where it runs there, its streams' next draft, which come from whoever settles the window: 3 ms there start 15 on the first stage.
// Whoever must have the launching to himself, for a recording or for a draft whose parts the cards have to meet in one order, holds the queue: he is next,
// whatever lies on the cards and whomever the stage is kept for.
//
// Nobody waits here for ever: when somebody has asked for 20 s, all who wait are told who waits for what, and the engine fails. (A card that waits for
// another one inside its kernels gives up after 10 s, which fails the window and gives the stage back.)
//
// No CUDA in here: a job says itself whether it has ended, and the clock can be another (tools/ds41_queue_test.cpp).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fnx::ds41 {

struct StageAsk {
    bool window = false;   // else a read's stretch
    bool ready = true;
    double since = 0;      // ms: ready since then
    bool coming = true;    // what it waits for is being made
};
constexpr double WINDOW_WAITS_MS = 30, KEPT_MS = 5, IN_VAIN_MS = 20000;
constexpr int ON_CARDS = 2;   // jobs: one that runs and one behind it

// Which of them is next with `on_cards` jobs there now; -1: none yet. The windows among them in the order they were posted: only the first is asked. (Two that
// ended on the stage before at once were seen one after the other, and the second went first: an expert would have changed places too early for the first.)
inline int stage_next(const std::vector<StageAsk>& asks, int on_cards, double now) {
    int best = -1, rank = 5;
    bool window = false;
    if (on_cards >= ON_CARDS) return best;
    for (int i = 0; i < int(asks.size()); ++i) {
        const auto& a = asks[size_t(i)];
        if (a.window && std::exchange(window, true)) continue;
        const int r = !a.ready ? 4 : !a.window ? 2 : now - a.since >= WINDOW_WAITS_MS ? 1 : 3;
        if (r == 4 && (on_cards || !a.coming)) continue;
        if (r < rank || (r == rank && a.since < asks[size_t(best)].since)) best = i, rank = r;
    }
    return best;
}

class StageQueue {
public:
    using Ended = std::function<bool()>;   // asked over and over until it says yes; empty: nothing was launched
    struct Part {                          // a window's, launched on the queue's thread when its turn comes
        unsigned ticket = 0;               // rising
        std::function<Ended()> launch;
        std::function<bool()> ready;       // its rows are there; empty: they are
        bool last = false;                 // the window's last part: the stage is kept for what follows it
        std::function<bool()> coming;      // what makes its rows is on its own cards; empty: it is
    };

    explicit StageQueue(std::function<double()> clock = steady) : clock_(std::move(clock)), thread_([this] { run(); }) {}
    ~StageQueue() {
        {
            std::lock_guard<std::mutex> l(m_);
            stop_ = true;
        }
        work_.notify_all();
        thread_.join();
    }
    StageQueue(const StageQueue&) = delete;
    StageQueue& operator=(const StageQueue&) = delete;

    void post(Part p) {
        tell([&] {
            if (p.ticket <= posted_) throw std::logic_error("ds41 stage queue: window " + std::to_string(p.ticket) + " posted after " + std::to_string(posted_));
            posted_ = p.ticket;
            asks_.push_back({{true, false, 0}, 0, std::move(p), false, clock_()});
        });
    }
    // The caller's turn to launch a stretch of its own on the stage's cards, until done(). `ended`: of all of it; `ticket`: it was that window's part,
    // the next in line, launched by the caller itself.
    void take() { turn(false); }
    // The caller's turn before anybody else's: nobody launches on the stage's cards until done().
    void hold() { turn(true); }
    void done(Ended ended, unsigned ticket = 0) {
        tell([&] {
            turn_ = 0;
            if (ticket) posted_ = ticket, launched_ = ticket;
            if (ended) cards_.push_back({std::move(ended), ticket, {}});
        });
        told_.notify_all();
    }
    // Window `ticket`'s sampler and draft are launched, or it has none: the stage is anybody's again.
    void followed(unsigned ticket) {
        tell([&] {
            if (kept_ && kept_ <= ticket) kept_ = 0;
        });
    }
    // Until window `ticket`'s part is on the cards.
    void launched(unsigned ticket) {
        std::unique_lock<std::mutex> l(m_);
        told_.wait(l, [&] { return failed_ || launched_ >= ticket; });
        if (failed_) std::rethrow_exception(failed_);
    }
    // Everything posted is on the cards then, whatever the stage was kept for.
    void drain() {
        unsigned last;
        tell([&] { kept_ = 0, keep_ = false, last = posted_; });
        launched(last);
        tell([&] { keep_ = true; });
    }
    bool sent(unsigned ticket) const { return launched_.load() >= ticket; }      // window `ticket`'s part is on the cards
    bool through(unsigned ticket) const { return through_.load() >= ticket; }   // and has ended
    // Something short to launch whenever the stage has a pause: nothing lies on its cards but a window that waits there for its rows, nobody launches, and the
    // stage is kept for nobody. On the queue's thread; says whether to ask again soon. wake() when it may have something new.
    void pauses(std::function<bool()> what) { tell([&] { pause_ = std::move(what); }); }
    void wake() { tell([] {}); }
    // Tests: how many ask and have no turn yet; and, once looked() returns, the queue has gone by everything as it was at the call.
    size_t asking() const {
        std::lock_guard<std::mutex> l(m_);
        return asks_.size();
    }
    void looked() {
        std::unique_lock<std::mutex> l(m_);
        ++watched_;
        for (const auto n = looks_ + 2; looks_ < n && !failed_;) {
            news_ = true, work_.notify_all();
            told_.wait(l, [&, had = looks_] { return looks_ != had || failed_; });
        }
        --watched_;
    }

private:
    struct Ask {
        StageAsk what;
        uint64_t taker = 0;   // who waits in take() or hold(); 0: a window's part
        Part part;
        bool holds = false;
        double asked = 0;
    };
    struct Job {
        Ended ended;
        unsigned ticket = 0;
        std::function<bool()> ready;   // a window's that went there before its rows were made; empty: any other's
    };
    static double steady() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void turn(bool holds) {
        std::unique_lock<std::mutex> l(m_);
        const auto me = ++takers_;
        const double now = clock_();
        asks_.push_back({{false, true, now}, me, {}, holds, now});
        news_ = true, work_.notify_all();
        told_.wait(l, [&] { return failed_ || turn_ == me; });
        if (failed_) std::rethrow_exception(failed_);
    }
    template <class F> void tell(F f) {
        {
            std::lock_guard<std::mutex> l(m_);
            f();
            news_ = true;
        }
        work_.notify_all();
    }
    void run() {
        std::unique_lock<std::mutex> l(m_);
        for (;;) {
            // Nobody says when a job has ended or a window's rows are there: while something is under way this looks every 50 us.
            const auto news = [&] { return news_ || stop_; };
            if (cards_.empty() && asks_.empty() && !again_) work_.wait(l, news);
            else work_.wait_for(l, std::chrono::microseconds(50), news);
            news_ = false;
            if (stop_) return;
            if (failed_) continue;
            try {
                look(l);
                in_vain();
                again_ = false;
                // (who still asks now cannot be launched: his rows are not being made)
                if (pause_ && !turn_ && !kept_ && (cards_.empty() || (cards_.size() == 1 && cards_.front().ready && !cards_.front().ready()))) {
                    l.unlock();
                    const bool again = pause_();
                    l.lock();
                    again_ = again;
                }
                ++looks_;
                if (watched_) told_.notify_all();
            } catch (...) {
                if (!l.owns_lock()) l.lock();
                failed_ = std::current_exception();
                told_.notify_all();
            }
        }
    }
    void in_vain() const {
        const double now = clock_();
        if (std::none_of(asks_.begin(), asks_.end(), [&](const Ask& a) { return now - a.asked > IN_VAIN_MS; })) return;
        std::string all;
        for (const auto& a : asks_) {
            all += (all.empty() ? "" : ", ") + (a.taker ? std::string(a.holds ? "somebody who must launch alone" : "a read") : "window " + std::to_string(a.part.ticket));
            if (a.part.ready && !a.part.ready()) all += !a.part.coming || a.part.coming() ? " (its rows are being made)" : " (nobody makes its rows yet)";
            all += " for " + std::to_string(int(now - a.asked)) + " ms";
        }
        throw std::runtime_error("ds41 stage queue: nobody is next. Asking: " + all + ". On the cards: " + std::to_string(cards_.size()) + ". Windows posted, launched, through: " + std::to_string(posted_) +
                                 ", " + std::to_string(launched_.load()) + ", " + std::to_string(through_.load()) + (turn_ ? ". Somebody has the turn" : "") +
                                 (kept_ ? ". Kept for window " + std::to_string(kept_) : ""));
    }
    // Jobs that have ended leave the cards. Before every launch too: a window is posted once the one before it in its slot has ended, and marks its own
    // end with the same events, which the old one must not be asked about any more.
    void clear_cards() {
        while (!cards_.empty() && cards_.front().ended()) {
            const unsigned t = cards_.front().ticket;
            cards_.pop_front();
            if (t) through_ = t;
            if (t && t == kept_) kept_from_ = clock_();
        }
    }
    void look(std::unique_lock<std::mutex>& l) {
        for (clear_cards(); !turn_; clear_cards()) {
            std::vector<StageAsk> asks;
            int i = -1;
            for (auto& a : asks_) {
                if (!a.what.ready && (!a.part.ready || a.part.ready())) a.what.ready = true, a.what.since = clock_();
                a.what.coming = a.what.ready || !a.part.coming || a.part.coming();
                if (a.holds && i < 0) i = int(asks.size());
                asks.push_back(a.what);
            }
            if (i < 0) {
                if (kept_ && (!through(kept_) || clock_() - kept_from_ < KEPT_MS)) return;
                kept_ = 0;
                i = stage_next(asks, int(cards_.size()), clock_());
            }
            if (i < 0) return;
            Ask a = std::move(asks_[size_t(i)]);
            asks_.erase(asks_.begin() + i);
            if (a.taker) {
                turn_ = a.taker;
                told_.notify_all();
                return;
            }
            if (a.part.ticket <= launched_)
                throw std::logic_error("ds41 stage queue: window " + std::to_string(a.part.ticket) + " after window " + std::to_string(launched_.load()));
            turn_ = ~0ull;   // (nobody's: this thread launches)
            l.unlock();
            Ended ended = a.part.launch();
            l.lock();
            turn_ = 0;
            cards_.push_back({std::move(ended), a.part.ticket, a.what.ready ? std::function<bool()>{} : a.part.ready});
            launched_ = a.part.ticket;
            if (a.part.last && keep_) kept_ = a.part.ticket;
            told_.notify_all();
        }
    }

    const std::function<double()> clock_;   // ms
    mutable std::mutex m_;
    std::condition_variable work_, told_;   // for the queue's thread; for those who wait on it
    bool news_ = false, stop_ = false, keep_ = true, again_ = false;   // again_: pause_ wants to be asked soon
    std::function<bool()> pause_;
    std::vector<Ask> asks_;
    std::deque<Job> cards_;                 // on the cards, in their order
    uint64_t takers_ = 0, turn_ = 0;        // turn_: who launches now
    uint64_t looks_ = 0;
    int watched_ = 0;
    unsigned posted_ = 0, kept_ = 0;
    std::atomic<unsigned> launched_{0}, through_{0};
    double kept_from_ = 0;
    std::exception_ptr failed_;
    std::thread thread_;
};

}  // namespace fnx::ds41
