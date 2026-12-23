// A stage's queue (src/ds41_stage_queue.hpp) on the CPU alone. Its rules one by one; then the queue step by step, with a clock that stands until the test
// moves it and jobs that end when it says so: that a window beside a read that always has work waits its 30 ms and no more, that nothing comes between a
// window and its draft, that whoever holds the queue has the launching to himself, that what is left for a pause finds one and disturbs nobody. Then
// everything at once, windows, a read and drafts against cards that are a clock: no more than two jobs on the cards, windows in their order, none lost.
// And a launch that fails is told to whoever waits, as is a wait that is in vain.
// No check depends on how fast this machine is or what else it does.
#include "../src/ds41_stage_queue.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace fnx::ds41;
using Clock = std::chrono::steady_clock;

static int fails = 0, checks = 0;
static std::map<std::string, int> failed;   // how often each kind did
static void expect(bool ok, const std::string& what) {
    static std::mutex m;   // (the queues' threads check too)
    std::lock_guard<std::mutex> l(m);
    ++checks;
    if (!ok) ++fails, ++failed[what];
}
static double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }

static void rules() {
    const auto window = [](double since) { return StageAsk{true, true, since}; };
    const auto stretch = [](double since) { return StageAsk{false, true, since}; };
    const StageAsk early{true, false, 0};
    expect(stage_next({}, 0, 100) == -1, "nobody asks");
    expect(stage_next({window(90), stretch(95)}, 1, 100) == 1, "a read's stretch before a window that has just come");
    expect(stage_next({stretch(60), window(70)}, 1, 100) == 1, "a window that has waited 30 ms before a stretch");
    expect(stage_next({stretch(60), window(71)}, 1, 100) == 0, "29 ms are not 30");
    expect(stage_next({stretch(95), stretch(90)}, 0, 100) == 1, "of two stretches the first to ask");
    expect(stage_next({window(95), window(90)}, 0, 100) == 0 && stage_next({window(90), window(60)}, 1, 100) == 0, "windows in their order, whenever they were seen to be ready");
    expect(stage_next({window(10), stretch(20)}, 2, 100) == -1, "two on the cards are enough");
    expect(stage_next({early}, 0, 100) == 0 && stage_next({early}, 1, 100) == -1, "a window without its rows only in front of idle cards");
    expect(stage_next({early, stretch(99)}, 0, 100) == 1, "and behind a stretch that has all it needs");
    expect(stage_next({early, window(99)}, 0, 100) == 0 && stage_next({early, window(60)}, 1, 100) == -1, "but never behind a later window");
    const StageAsk earlier{true, false, 0, false};
    expect(stage_next({earlier}, 0, 100) == -1 && stage_next({earlier, stretch(99)}, 0, 100) == 1, "one whose rows nobody makes yet not even there");
}

// A stage by hand. What went on its cards stands in `log`, a letter a job.
struct Bench {
    std::atomic<double> ms{100};
    std::mutex m;
    std::string log;
    int turns = 0;   // taken and not yet given back
    std::map<char, std::shared_ptr<std::atomic<bool>>> over;
    StageQueue q{[this] { return ms.load(); }};
    std::vector<std::thread> others;
    ~Bench() { for (auto& t : others) t.join(); }
    StageQueue::Ended job(char name) {
        auto end = std::make_shared<std::atomic<bool>>(false);
        std::lock_guard<std::mutex> l(m);
        log += name, over[name] = end;
        return [end] { return end->load(); };
    }
    void window(unsigned ticket, char name, bool last = false) { q.post({ticket, [this, name] { return job(name); }, {}, last}); }
    void stretch(char name) {
        others.emplace_back([this, name] {
            q.take(), given(1);
            q.done(job(name)), given(-1);
        });
    }
    void given(int by) {
        std::lock_guard<std::mutex> l(m);
        turns += by;
    }
    void end(char name) {
        std::lock_guard<std::mutex> l(m);
        *over.at(name) = true;
    }
    // Waits for what has to come, and gives up after a minute: then it does not come.
    template <class F> void until(F there, const std::string& what) {
        for (const auto t = Clock::now(); !there(); std::this_thread::yield())
            if (Clock::now() - t > std::chrono::minutes(1)) {
                std::printf("FAIL: never came: %s, on the cards \"%s\"\n", what.c_str(), log.c_str());
                std::fflush(stdout), std::_Exit(1);
            }
    }
    void went(const std::string& jobs) {
        until([&] { std::lock_guard<std::mutex> l(m); return log.size() >= jobs.size() && !turns; }, jobs);
        std::lock_guard<std::mutex> l(m);
        expect(log == jobs, "on the cards \"" + log + "\", not \"" + jobs + "\"");
    }
    // `n` have asked, and the queue has gone by all there is without a turn for any of them
    void wait(size_t n, const std::string& what) {
        until([&] { return q.asking() >= n; }, what);
        q.looked();
        expect(q.asking() == n, what);
    }
};

static void a_busy_read() {
    Bench b;
    b.stretch('a'), b.went("a");
    b.stretch('b'), b.went("ab");
    b.window(1, 'w'), b.wait(1, "two on the cards, and a window that has come at 100");
    b.stretch('c'), b.wait(2, "and a read's next stretch");
    b.ms = 129.75, b.end('a'), b.went("abc");   // the stretch before a window that has waited 29.75 ms
    b.stretch('d'), b.wait(2, "the window still waits");
    b.ms = 130, b.end('b'), b.went("abcw");
    b.wait(1, "the stretch behind it");
    b.end('c'), b.went("abcwd");
    b.end('w'), b.end('d');
}
static void a_draft() {
    Bench b;
    b.window(1, 'w', true), b.went("w");
    b.stretch('r'), b.wait(1, "a stretch while the stage is kept for the window's draft");
    b.end('w'), b.wait(1, "and when the window is over");
    b.ms = 104.75, b.wait(1, "and 4.75 ms later");
    b.q.hold(), b.job('d'), b.wait(1, "and beside the draft"), b.q.done({});
    b.wait(1, "and behind it");
    b.q.followed(1), b.went("wdr");
    b.end('r');
    // one that never comes
    b.window(2, 'v', true), b.went("wdrv");
    b.stretch('s'), b.wait(1, "a stretch behind the next window");
    b.end('v'), b.wait(1, "its draft may yet come");
    b.ms = 109.75, b.went("wdrvs");
    b.end('s');
}
static void a_recording() {
    Bench b;
    b.stretch('a'), b.went("a");
    b.stretch('b'), b.went("ab");
    b.window(1, 'w'), b.wait(1, "two on the cards");
    b.q.hold();   // (however much lies there)
    b.end('a'), b.end('b'), b.wait(1, "idle cards, and nobody launches on them");
    b.ms = 200, b.wait(1, "not even a window that has waited long");
    b.q.done({}), b.went("abw");
    b.end('w');
}

// Something short for the stage's pauses: it is done when there is one, all of it though nobody says so again, and never beside a job, a turn or a draft.
static void a_pause() {
    std::atomic<int> left{0};
    std::atomic<bool> rows{false};
    Bench b;
    b.q.pauses([&] { return left > 0 && --left > 0; });
    const auto goes = [&](const std::string& when) { b.until([&] { return !left; }, "what was left for a pause, " + when); };
    const auto stays = [&](const std::string& when) {
        left = 1, b.q.wake(), b.q.looked();
        expect(left == 1, "taken for a pause: " + when);
    };
    left = 3, b.q.wake(), goes("with nobody there");
    b.stretch('a'), b.went("a"), stays("a job on the cards");
    b.end('a'), goes("behind a job");
    b.q.hold(), stays("somebody launches");
    b.q.done({}), goes("behind a turn");
    b.window(1, 'w', true), b.went("aw"), b.end('w'), stays("the stage is kept for a draft");
    b.q.followed(1), goes("behind a draft");
    b.q.post({2, [&b] { return b.job('e'); }, [&] { return rows.load(); }, false}), b.went("awe");
    left = 2, goes("beside a window that waits for its rows");
    rows = true, b.q.looked(), stays("a window that has them");   // (looked: what it began before the rows were there is over)
    b.end('e'), goes("behind it");
}

// A window's second part: not on the cards, idle as they are, while its first is still waiting for its own.
static void a_second_part() {
    std::atomic<bool> made{false}, coming{false};
    std::atomic<int> left{0};
    Bench b;
    b.q.pauses([&] { return left > 0 && --left > 0; });
    b.q.post({1, [&b] { return b.job('w'); }, [&] { return made.load(); }, false, [&] { return coming.load(); }});
    b.wait(1, "a window's second part before its first is launched");
    left = 2, b.until([&] { return !left; }, "what was left for a pause, beside a window that may not come yet");
    b.stretch('r'), b.went("r"), b.wait(1, "and beside a read");
    b.end('r'), b.wait(1, "and behind it");
    coming = true, b.went("rw");
    made = true, b.end('w');
}

// Twenty seconds without a turn are too many, for a window whose rows never come and for one behind somebody who keeps his turn. Not a millisecond less, and
// not all together: each of these two gets there with others having come and gone.
static void in_vain() {
    const auto told = [](Bench& b, unsigned ticket) {
        try {
            b.q.launched(ticket);
        } catch (const std::runtime_error& e) {
            return std::string(e.what());
        }
        return std::string("nothing");
    };
    {
        Bench b;
        b.q.post({1, [&b] { return b.job('w'); }, [] { return false; }, false, [] { return false; }});
        b.ms = 10100, b.stretch('r'), b.went("r"), b.end('r');
        b.ms = 100 + IN_VAIN_MS, b.wait(1, "a window whose rows may yet come");
        b.ms = 101 + IN_VAIN_MS;
        const auto why = told(b, 1);
        expect(why.find("window 1 (nobody makes its rows yet) for 20001 ms") != std::string::npos, "a window that waited in vain heard: " + why);
    }
    {
        Bench b;
        b.q.hold();
        b.ms = 5000, b.window(1, 'w');
        b.ms = 5000 + IN_VAIN_MS, b.wait(1, "a window behind somebody who has the turn");
        b.ms = 5001 + IN_VAIN_MS;
        const auto why = told(b, 1);
        expect(why.find("window 1 for 20001 ms") != std::string::npos && why.find("Somebody has the turn") != std::string::npos, "a window behind a turn that never ended heard: " + why);
        b.q.done({});
    }
}

// The cards: jobs one after another, each as long as it says. Two windows' ends are marked in two places in turn, as the engine's are by slot: whoever
// asks about a window once its place is another's gets that one's answer.
struct Cards {
    std::mutex m;
    double busy_until = 0;
    std::vector<double> ends;
    std::atomic<double> marked[2] = {};
    struct Done { char what; unsigned ticket; double launched, start, end; };
    std::vector<Done> done;
    StageQueue::Ended run(char what, unsigned ticket, double ms) {
        std::lock_guard<std::mutex> l(m);
        const double t = now_ms(), start = std::max(t, busy_until), end = start + ms;
        int here = 1;
        for (double e : ends) here += e > t;
        if (what != 'd') expect(here <= ON_CARDS, "more than two jobs on the cards"), ends.push_back(end);   // (a draft goes there past the queue)
        busy_until = end, done.push_back({what, ticket, t, start, end});
        if (what != 'w') return [end] { return now_ms() >= end; };
        marked[ticket % 2] = end;
        return [this, ticket, end] {
            expect(marked[ticket % 2] == end, "a window asked about after its place had become another's");
            return now_ms() >= marked[ticket % 2];
        };
    }
};
static void sleep_ms(double ms) { std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms)); }

// Two groups of streams on two stages, and a read whose layers take their turns on both. The windows' order, the drafts and the pauses.
static void traffic(unsigned seed, bool with_read) {
    std::mt19937 g(seed);
    const auto ms = [&](double lo, double hi) { return lo + (hi - lo) * double(g() % 1000) / 1000; };
    Cards cards[2];
    std::atomic<bool> stop{false};
    std::vector<std::pair<double, double>> kept;   // the second stage: a window's end, and when its draft was launched
    {
        StageQueue queue[2];
        std::vector<std::thread> reads;
        for (int s = 0; s < 2 && with_read; ++s)
            reads.emplace_back([&, s, r = std::mt19937(seed * 7 + unsigned(s))]() mutable {
                while (!stop) {
                    queue[s].take();
                    const double w = 0.2 + double(r() % 1000) / 500;
                    queue[s].done(cards[s].run('r', 0, w));
                    if (r() % 3 == 0) sleep_ms(double(r() % 1000) / 500);   // its experts are computed
                }
            });
        unsigned ticket = 0, loose = 0;
        std::deque<unsigned> flying;
        const auto launch = [&] {
            const unsigned t = ++ticket;
            const double a = ms(0.5, 3), b = ms(0.5, 3);
            queue[0].post({t, [&, t, a] { return cards[0].run('w', t, a); }, {}, false});
            queue[1].post({t, [&, t, b] { return cards[1].run('w', t, b); }, [&, t] { return queue[0].through(t); }, true, [&, t] { return queue[0].sent(t); }});
            flying.push_back(t);
        };
        launch(), launch();
        for (int i = 0; i < 60; ++i) {
            const unsigned t = flying.front();
            flying.pop_front();
            queue[1].launched(t);
            while (now_ms() < cards[1].marked[t % 2]) sleep_ms(0.05);   // (as the engine does: by the mark, not by what the queue knows)
            if (i % 7) {   // its draft, by whoever settles it: one in three has to have the launching to itself
                if (i % 3 == 0) queue[1].hold();
                cards[1].run('d', t, ms(0.1, 0.6));
                if (i % 3 == 0) queue[1].done({});
            }
            if (t != loose) kept.push_back({cards[1].marked[t % 2].load(), now_ms()});
            queue[1].followed(t);
            if (i == 30) loose = flying.front(), queue[0].drain(), queue[1].drain();   // (which gives up keeping the stage for the window in flight)
            launch();
        }
        for (auto& q : queue) q.drain();
        stop = true;
        for (auto& r : reads) r.join();
    }
    const std::string at = "seed " + std::to_string(seed) + (with_read ? ", beside a read: " : ": ");
    for (int s = 0; s < 2; ++s) {
        unsigned last = 0;
        for (const auto& d : cards[s].done)
            if (d.what == 'w') expect(d.ticket == last + 1, at + "windows out of their order"), last = d.ticket;
        expect(last == 62, at + "a window was lost");
    }
    for (const auto& d : cards[1].done)   // (behind the window's end by as much as the stage is kept, if this thread was that slow with the draft)
        for (const auto& [end, drafted] : kept) expect(d.what == 'd' || d.launched <= end || d.launched >= drafted || d.launched >= end + KEPT_MS, at + "somebody came between a window and its draft");
    // each part of the second stage starts once its rows are there
    for (const auto& d : cards[1].done)
        if (d.what == 'w')
            for (const auto& e : cards[0].done)
                if (e.what == 'w' && e.ticket == d.ticket) expect(d.launched >= e.launched, at + "a window's second part before its first");
}

static void failures() {
    StageQueue queue;
    queue.post({1, []() -> StageQueue::Ended { throw std::runtime_error("a card fell off"); }, {}, false});
    int told = 0;
    for (const auto& f : std::vector<std::function<void()>>{[&] { queue.launched(1); }, [&] { queue.take(); }, [&] { queue.drain(); }}) try {
        f();
    } catch (const std::runtime_error& e) {
        told += std::string(e.what()) == "a card fell off";
    }
    expect(told == 3, "a launch that failed was not told to everybody who waits");
    StageQueue order;
    order.post({5, [] { return StageQueue::Ended{[] { return true; }}; }, {}, false});
    bool refused = false;
    try {
        order.post({5, [] { return StageQueue::Ended{}; }, {}, false});
    } catch (const std::logic_error&) {
        refused = true;
    }
    expect(refused, "a window posted twice");
    // a window its launcher takes through himself counts like one posted
    order.drain();
    order.take(), order.done([] { return true; }, 6);
    order.launched(6);
    while (!order.through(6)) sleep_ms(0.05);
    order.post({7, [] { return StageQueue::Ended{[] { return true; }}; }, {}, false});
    order.launched(7);
}

int main() {
    rules();
    a_busy_read();
    a_draft();
    a_recording();
    a_pause();
    a_second_part();
    in_vain();
    for (unsigned seed = 1; seed <= 6; ++seed) traffic(seed, false), traffic(seed, true);
    failures();
    for (const auto& [what, n] : failed) std::printf("FAIL, %d times: %s\n", n, what.c_str());
    std::printf("ds41_queue_test: %d checks, %d failed\n", checks, fails);
    return fails != 0;
}
