// Prompts read one behind the other (src/ds41_visits.hpp), without cards: the rule by itself, then its threads with visits that only take time.
#include "../src/ds41_crew.hpp"
#include "../src/ds41_visits.hpp"
#include "serve_reads.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <tuple>

using namespace fnx::ds41;

namespace {
long checks = 0, failures = 0;
void expect(bool ok, const char* what) {
    ++checks;
    if (!ok && ++failures <= 20) std::fprintf(stderr, "FAIL: %s\n", what);
}
std::atomic<bool> broken{false};   // of all lines here but those that are to fail: a prompt that goes through or is dropped sets it no more than a line's end
template <class E = std::exception, class F> bool throws(F f) {
    try {
        f();
    } catch (const E&) {
        return true;
    }
    return false;
}
using ms = std::chrono::duration<double, std::milli>;
void nap(double t) { std::this_thread::sleep_for(ms(t)); }
LineLook::One stands(const VisitLine& line, long id) {
    for (const auto& o : line.look().line)
        if (o.id == id) return o;
    throw std::logic_error("no such prompt");
}

const std::vector<Visit> TODAY{{0, 0, 20}, {1, 20, 40}}, FOLDED{{0, 0, 10}, {1, 10, 30}, {0, 30, 40}};

InLine at(const std::vector<Visit>& v, size_t next, bool on = false, int lane = 0, bool ready = true, int size = 100) {
    InLine p;
    p.visits = &v, p.next = next, p.on_cards = on, p.lane = lane, p.ready = ready, p.size = size;
    return p;
}

void rule() {
    // the first on the second stage: the next one begins, unless it has to wait for the first's end
    expect(next_visit({at(TODAY, 1, true, 0), at(TODAY, 0, false, 1)}, 0, 2048) == 1, "the next prompt has the first stage once the last one has left it");
    expect(next_visit({at(TODAY, 1, true, 0), at(TODAY, 0, false, 1)}, 0, 0) == -1, "or waits until that is through, if asked to");
    expect(next_visit({at(TODAY, 2, false, 0), at(TODAY, 0, false, 1)}, 0, 0) == 1, "one that is through keeps nobody waiting");
    expect(next_visit({at(TODAY, 0, true, 0), at(TODAY, 0, false, 1)}, 0, 2048) == 1, "(whether the stage is free is its thread's to know)");
    expect(next_visit({at(TODAY, 0, false, 0, false), at(TODAY, 0, false, 1)}, 0, 2048) == 1, "one whose rows are not there keeps nobody waiting");
    expect(next_visit({at(TODAY, 1, false, 0), at(TODAY, 1, false, 1)}, 1, 2048) == 0, "the oldest first");
    // together they have only so many tokens, but one alone may have more, and those that have begun go on
    for (const int size : {1548, 1549})
        expect(next_visit({at(TODAY, 1, true, 0, true, 500), at(TODAY, 0, false, 1, true, size)}, 0, 2048) == (size == 1548 ? 1 : -1), "a second one as long as there is room for both");
    expect(next_visit({at(TODAY, 0, false, 0, true, 5000)}, 0, 2048) == 0 && next_visit({at(TODAY, 2, false, 0, true, 2000), at(TODAY, 0, false, 1, true, 2000)}, 0, 2048) == 1, "a large one by itself");
    expect(next_visit({at(TODAY, 1, true, 0, true, 2000), at(TODAY, 1, false, 1, true, 2000)}, 1, 2048) == 1, "one that has begun is not held up");
    expect(next_visit({at(TODAY, 1, true, 0, true, 1500), at(TODAY, 0, false, 1, true, 1000), at(TODAY, 0, false, 2, true, 100)}, 0, 2048) == -1, "a small one does not go before a larger one that waits for room");
    // folded: a prompt that comes back to the first cards goes before a new one, and a new one may use them while it is away
    expect(next_visit({at(FOLDED, 2, false, 0), at(FOLDED, 0, false, 1)}, 0, 2048) == 0, "one that has begun goes before a new one");
    expect(next_visit({at(FOLDED, 1, true, 0), at(FOLDED, 0, false, 1)}, 0, 2048) == 1, "a new one while it is on the other cards");
    // two pieces of one lane keep their order at every visit
    expect(next_visit({at(TODAY, 0, true, 3), at(TODAY, 0, false, 3)}, 0, 2048) == -1, "a lane's next piece before the one in front has left these layers");
    expect(next_visit({at(TODAY, 1, true, 3), at(TODAY, 0, false, 3)}, 0, 2048) == 1, "and behind it");
    expect(next_visit({at(TODAY, 1, true, 3), at(TODAY, 1, false, 3)}, 1, 2048) == -1, "on the second stage as well");
    expect(next_visit({}, 0, 2048) == -1, "nobody there");
}

// Prompts come at random times and are taken away once they are through, by one thread, as in the server. A stage has one visit at a time, every piece makes all of its own in
// their order, and begins with its rows there; everybody comes to an end. Some are stopped by another thread at any time: a stage that has been told so does not begin it, and one that has begun goes on.
long told_unwanted = 0;   // so many were
void random_lines(unsigned seed) {
    std::mt19937 r(seed);
    const auto up_to = [&](double t) { return std::uniform_real_distribution<double>(0, t)(r); };
    const int together = r() % 4 ? 1000 : 0;
    const size_t most = 2 + r() % 2;
    std::atomic<int> on[2] = {{0}, {0}}, tokens{0}, many{0};   // tokens, many: of those that have begun and are not through
    std::atomic<bool> overlap{false}, wrong{false}, crowd{false}, two{false};
    std::mutex m;
    std::map<long, size_t> made;
    std::vector<long> begun;
    struct Mark { std::atomic<bool> stopped{false}, said{false}; };   // said: a stage has been told
    std::vector<std::thread> front;
    {
        VisitLine line(broken, 2, most, together);
        std::deque<long> there;
        std::map<long, std::pair<size_t, size_t>> all;   // visits, steps
        int left = 14;
        std::map<long, bool> gone;
        while (left || !there.empty()) {
            const auto now = line.look();
            const auto seen = now.news;
            for (const auto& o : now.line) {
                wrong = wrong || (o.through && !o.begun) || (o.unwanted && o.begun);
                if (!o.unwanted) continue;
                expect(line.drop(o.id), "a stage has not begun it, and yet it can not be dropped");
                there.erase(std::find(there.begin(), there.end(), o.id)), gone[o.id] = true, ++told_unwanted;
            }
            if (left && there.size() < most && up_to(1) < .7) {
                VisitLine::Piece p;
                p.lane = int(r() % 6);
                p.visits = r() % 2 ? TODAY : FOLDED;
                p.size = 1 + int(r() % 900);
                const size_t steps = 1 + r() % 3;
                p.before = r() % 2 ? 1 : steps;
                const double t = up_to(1.5), look = up_to(.6);
                const auto visits = p.visits;
                for (size_t e = 0; e < steps; ++e) p.rows.push_back([look] { nap(look); });
                const auto mark = std::make_shared<Mark>();
                if (up_to(1) < .4) front.emplace_back([mark, after = up_to(4)] { nap(after), mark->stopped = true; });
                p.unwanted = [mark] { return mark->stopped && (mark->said = true); };
                p.visit = [&, mark, visits, t, steps, size = p.size](long id, size_t n) {
                    const int s = visits[n].stage;
                    if (mark->said) wrong = true;
                    if (on[s]++) overlap = true;
                    if (!n) {
                        const int with = tokens += size;
                        if (++many > 1) two = true, crowd = crowd || with > together;
                    }
                    {
                        std::lock_guard<std::mutex> l(m);
                        if (made[id]++ != n) wrong = true;
                        if (!n) begun.push_back(id);
                    }
                    if (!n) line.rows_there(id, steps);
                    nap(t);
                    if (n + 1 == visits.size()) tokens -= size, --many;   // (before its last visit is over: the next one may begin then)
                    --on[s];
                };
                const long id = line.post(std::move(p));
                all[id] = {visits.size(), steps};
                there.push_back(id), --left;
                if (up_to(1) < .15 && line.drop(id)) {
                    there.pop_back(), gone[id] = true;
                    continue;
                }
            }
            for (size_t i = 0; i < there.size();)
                if (stands(line, there[i]).through) line.collect(there[i]), there.erase(there.begin() + long(i));
                else ++i;
            if (!there.empty() || !left) line.wait(seen, 5);
        }
        expect(line.size() == 0, "somebody was forgotten in line");
        std::lock_guard<std::mutex> l(m);
        for (const auto& [id, n] : all) expect(gone.count(id) ? !made.count(id) : made[id] == n.first, "a prompt has not made all of its visits, or one that was dropped has made one");
        expect(std::is_sorted(begun.begin(), begun.end()), "a prompt began before one that came earlier");
    }
    for (auto& t : front) t.join();
    expect(!overlap, "two visits on a stage at once");
    expect(!crowd, "more tokens on their way together than there may be");
    expect(!two || together, "two on their way where one has to wait for the other");
    expect(!wrong, "a prompt's visits out of order");
}

// Not ahead: no two stages at work at once for two prompts of two visits.
void one_by_one() {
    std::atomic<int> on{0};
    std::atomic<bool> two{false};
    VisitLine line(broken, 2, 2, 0);
    std::deque<long> there;
    for (int left = 12; left || !there.empty();) {
        const auto seen = line.look().news;
        if (left && there.size() < 2) {
            VisitLine::Piece p;
            p.lane = left, p.visits = TODAY, p.rows.push_back([] {});
            p.visit = [&](long, size_t) {
                if (on++) two = true;
                nap(.3);
                --on;
            };
            there.push_back(line.post(std::move(p))), --left;
            continue;
        }
        if (stands(line, there.front()).through) line.collect(there.front()), there.pop_front();
        else line.wait(seen, 100);
    }
    expect(!two, "a prompt began though the one before was still being read");
}

// Two are on their way and one's visit fails, or its rows cannot be looked up: whoever has the line hears of it at the next call, nobody hangs, no further visit begins.
void failures_heard(bool in_rows, int where) {
    std::atomic<int> after{0};
    std::atomic<bool> failed{false}, rooms{false};   // rooms: theirs are broken from then on
    bool heard = false;
    const auto from = std::chrono::steady_clock::now();
    {
        VisitLine line(rooms, 2, 2, 2048);
        const auto piece = [&](int lane, bool bad) {
            VisitLine::Piece p;
            p.lane = lane, p.visits = TODAY, p.before = 1;
            p.rows = {[] { nap(.2); }, [&, bad] {
                if (!bad || !in_rows) return nap(.2);
                failed = true;
                throw std::runtime_error("no rows");
            }};
            p.visit = [&, bad](long id, size_t n) {
                if (failed) ++after;
                if (!n) line.rows_there(id, 2);
                nap(1);
                if (!bad || in_rows || int(n) != where) return;
                failed = true;
                throw std::runtime_error("a card is lost");
            };
            return p;
        };
        try {
            const long a = line.post(piece(0, where == 1));
            const long b = line.post(piece(1, where == 0));
            for (;;) {
                const auto seen = line.look().news;
                if (stands(line, a).through && stands(line, b).through) break;
                line.wait(seen, 50);
            }
        } catch (const std::runtime_error& e) {
            heard = std::string(e.what()) == (in_rows ? "no rows" : "a card is lost");
        }
        expect(throws<std::runtime_error>([&] { line.look(); }) && throws<std::runtime_error>([&] { line.post(piece(2, false)); }), "a line that failed takes nobody any more");
        VisitLine next(rooms, 2, 2, 2048);   // (or a long read failed that had the same rooms)
        expect(rooms && throws<std::runtime_error>([&] { next.post(piece(3, false)); }) && !next.size(), "nor does another one with its rooms");
    }
    expect(heard, "what failed first was not heard, or something else");
    expect(after <= 2, "visits began though one had failed");   // (one a stage may have begun at that moment)
    expect(ms(std::chrono::steady_clock::now() - from).count() < 5000, "a failure held somebody up");
}

// What the cards flagged in a visit is thrown by it: the stage takes nobody after that, though one waits for it, and the prompt goes on to no other stage.
void flagged_at_once() {
    std::atomic<bool> rooms{false};
    std::atomic<int> next{0}, other{0};
    bool heard = false;
    VisitLine line(rooms, 2, 2, 2048);
    const auto piece = [](int lane, std::function<void(long, size_t)> visit) {
        VisitLine::Piece p;
        p.lane = lane, p.visits = TODAY, p.rows.push_back([] {}), p.visit = std::move(visit);
        return p;
    };
    try {
        line.post(piece(0, [&](long, size_t n) {
            if (n) return void(++next);
            nap(2);
            throw std::runtime_error("a NaN");
        }));
        line.post(piece(1, [&](long, size_t) { ++other; }));
        for (;;) line.wait(line.look().news, 50);
    } catch (const std::runtime_error& e) {
        heard = std::string(e.what()) == "a NaN";
    }
    nap(1);
    expect(heard && !next && !other, "a visit after one that a card flagged");
}

// One stage fails just as the prompt behind it has its rows and could begin on the other: whoever can know of the failure begins nothing any more. Some threads look at the line all the time, so that whoever
// needs its lock has to wait for it.
void one_flag() {
    int late = 0;
    for (int k = 0; k < 400; ++k) {
        std::atomic<bool> rooms{false}, stop{false}, began{false};
        {
            VisitLine line(rooms, 2, 2, 2048);
            std::vector<std::thread> busy;
            for (int i = 0; i < 3; ++i) busy.emplace_back([&] { while (!stop) throws([&] { line.look(); }); });
            VisitLine::Piece a, b;
            a.visits = {{1, 20, 40}}, a.rows = {[] {}}, a.visit = [&](long, size_t) {
                nap(.1);
                throw std::runtime_error("a card is lost");
            };
            b.lane = 1, b.visits = TODAY, b.visit = [&](long, size_t) { began = true; };
            b.rows = {[&] { while (!rooms) std::this_thread::yield(); }};   // (there as soon as the failure is known)
            throws([&] { line.post(a), line.post(b); });
            while (!throws([&] { line.look(); })) std::this_thread::yield();
            nap(.1), stop = true;
            for (auto& t : busy) t.join();
        }
        late += began;
    }
    expect(!late, "a prompt began though a stage was known to have failed");
}

// A stage fails with the CPU's part of a layer under way, while a window that is due holds the reads back and waits for the stage's gate: its failure gets out all the same,
// and the window gets in. errand: the part has the thread that stays, or one of its own.
void failed_while_held(bool errand) {
    std::atomic<bool> over{false};
    std::thread watch([&] {   // (it would never end: said by whoever still can)
        for (int i = 0; i < 2000 && !over; ++i) nap(5);
        if (over) return;
        std::fprintf(stderr, "FAIL: a stage that failed waits for a CPU job, that for a window, and the window for the stage\n");
        std::_Exit(1);
    });
    HoldBack back;
    std::mutex gate;
    Errand stays;
    std::atomic<int> at{0};
    std::string said;
    std::thread stage([&] {
        try {
            std::unique_lock<std::mutex> held(gate);
            CpuPart part(errand ? &stays : nullptr, back);
            part.start([&] {
                at = 1;
                while (at < 2) nap(.1);
                back.pass(), at = 3;
            });
            while (at < 2) nap(.1);
            nap(5);   // (by now the job is held back, and the window waits)
            throw std::runtime_error("a card is lost");
        } catch (const std::runtime_error& e) {
            said = e.what();
        }
    });
    while (at < 1) nap(.1);
    back.set(true), at = 2;
    { std::lock_guard<std::mutex> window(gate); }
    back.set(false);
    stage.join();
    expect(said == "a card is lost" && at == 3, "what failed, and the job behind it is through");
    back.set(true), back.pass(), back.set(false);   // (nobody is held back after that)
    over = true, watch.join();
}

void dropped() {
    VisitLine line(broken, 2, 2, 2048);
    std::atomic<bool> go{false}, second{false};
    const auto piece = [&](int lane, std::function<void(long, size_t)> visit) {
        VisitLine::Piece p;
        p.lane = lane, p.visits = TODAY, p.rows.push_back([] { nap(1); }), p.visit = std::move(visit);
        return p;
    };
    const long a = line.post(piece(0, [&](long, size_t) { while (!go) nap(.1); }));
    while (!stands(line, a).begun) line.wait(line.look().news, 1);
    expect(!line.drop(a), "one that has begun can not be dropped");
    const long b = line.post(piece(1, [&](long, size_t) { second = true; }));
    expect(!stands(line, b).begun && line.drop(b) && line.size() == 1, "one that waits can");
    expect(throws<std::logic_error>([&] { stands(line, b); }), "it is not known any more");
    const long c = line.post(piece(2, [&](long, size_t) {}));   // (its place is free at once)
    expect(throws<std::logic_error>([&] { line.post(piece(3, [](long, size_t) {})); }), "more than there is room for");
    expect(throws<std::logic_error>([&] { line.collect(a); }), "one that is on its way can not be collected");
    go = true;
    for (const long id : {a, c}) {
        while (!stands(line, id).through) line.wait(line.look().news, 1);
        line.collect(id);
    }
    expect(!second && line.size() == 0, "a dropped prompt made a visit");
    // Nobody wants it any more by the time a stage could begin it: it does not begin, whoever is behind it goes on, and it waits for drop(). late: a stage has begun it by then, and it goes on
    for (const bool late : {false, true}) {
        VisitLine of(broken, 2, 3, 2048);
        std::atomic<bool> stop{false}, on{false}, made{false};
        const auto through = [&](long id) { while (!stands(of, id).through) of.wait(of.look().news, 1); };
        const long x = of.post(piece(0, [&](long, size_t) { while (!on) nap(.1); }));
        while (!stands(of, x).begun) of.wait(of.look().news, 1);
        auto p = piece(1, [&](long, size_t) { made = true; });
        p.unwanted = [&] { return stop.load(); };
        const long y = of.post(std::move(p)), z = of.post(piece(2, [](long, size_t) {}));
        stop = !late, on = true;
        through(z), stop = true;
        const auto at = stands(of, y);
        expect(at.begun == late && at.unwanted == !late && made == late && of.drop(y) == !late, "a stop before a stage has begun it is heard, and one behind that is not");
        if (late) through(y), of.collect(y);
        of.collect(x), of.collect(z);
        expect(of.size() == 0, "somebody is left in line");
    }
    // the end of a line with one on the cards that waits for the rest of its rows, and one behind it that has not begun
    std::atomic<int> ended{0}, begun{0};
    {
        VisitLine end(broken, 2, 2, 2048);
        VisitLine::Piece p;
        p.visits = TODAY, p.before = 1, p.rows = {[] {}, [] { nap(5); }};
        p.visit = [&](long id, size_t) { ++begun, end.rows_there(id, 2), nap(1), ++ended; };
        const long x = end.post(p);
        while (!stands(end, x).begun) end.wait(end.look().news, 1);
        p.lane = 1, end.post(p);
    }
    expect(begun == ended && begun >= 1, "a line that ended before a visit had");
}

// Nobody who asks for news first and then waits misses any; and poke() wakes who waits.
void news() {
    VisitLine line(broken, 1, 1, 2048);
    const auto seen = line.look().news;
    const auto from = std::chrono::steady_clock::now();
    line.wait(seen, 20);
    expect(ms(std::chrono::steady_clock::now() - from).count() >= 15, "no news, and it did not wait");
    std::thread other([&] { nap(5), line.poke(); });
    const auto again = std::chrono::steady_clock::now();
    line.wait(seen, 1000);
    expect(ms(std::chrono::steady_clock::now() - again).count() < 500, "a poke woke nobody");
    other.join();
    const auto late = std::chrono::steady_clock::now();
    line.wait(seen, 1000);
    expect(ms(std::chrono::steady_clock::now() - late).count() < 500, "news from before the wait got lost");
}

// The line gets on when a visit begins or ends, and when one comes with nobody unfinished before it. Behind one that is stuck another may come and be dropped, or somebody be poked: that is no sign of it.
void gets_on() {
    VisitLine line(broken, 2, 3, 4000);
    std::atomic<int> let{0};   // so many visits may end
    const auto piece = [&](int lane, int nth) {
        VisitLine::Piece p;
        p.lane = lane, p.visits = TODAY, p.rows.push_back([] { nap(20); }), p.visit = [&let, nth](long, size_t n) { while (let < nth + int(n)) nap(.1); };
        return p;
    };
    const auto moved = [&] { return line.look().moved; };
    const auto until = [&](auto what) { while (!what()) nap(.1); };
    const auto before = std::chrono::steady_clock::now();
    nap(1);
    const long a = line.post(piece(0, 1));   // (its rows take 20 ms)
    const auto posted = moved();
    until([&] { return stands(line, a).begun; });
    const auto stuck = moved();
    expect(posted > before && stuck > posted, "the first one is there, and then its first visit begins");
    nap(2);
    const long b = line.post(piece(1, 1));
    line.poke();
    expect(moved() == stuck, "one behind a prompt that is stuck, or a poke, and it seems to get on");
    expect(line.drop(b) && moved() == stuck, "one that is dropped, and it seems to get on");
    let = 1;   // its first visit ends, and the second begins
    until([&] { return moved() != stuck; });
    nap(5);
    const auto second = moved();
    nap(2);
    expect(second > stuck && moved() == second && !stands(line, a).through, "a visit that ends and one that begins");
    let = 2;
    until([&] { return stands(line, a).through; });
    const auto through = moved();
    expect(through > second, "the last visit's end");
    nap(2);
    let = 0;
    const long c = line.post(piece(2, 1));   // (the one before it is through, though nobody has come for it yet)
    expect(moved() > through, "one that comes when nobody is on the way");
    let = 9;
    until([&] { return stands(line, c).through; });
    line.collect(a), line.collect(c);
}

// While it is on nobody passes, and everybody who came does once it is off, whenever they came.
void held_back() {
    HoldBack back;
    std::atomic<bool> on{false}, stop{false}, wrong{false};
    std::atomic<long> passed{0};
    std::vector<std::thread> all;
    std::atomic<int> inside{0};
    for (int k = 0; k < 4; ++k) all.emplace_back([&] {
        while (!stop) {
            back.pass();
            ++inside;   // (what one does who has just passed may still go on when the next hold begins, as a launch does)
            ++passed;
            --inside;
            std::this_thread::yield();
        }
    });
    for (int i = 0; i < 200; ++i) {
        back.set(true);
        nap(.3);   // (whoever was past it has done its bit)
        const long at = passed;
        nap(.2);
        if (passed - at > 4) wrong = true;
        back.set(false);
        nap(.05);
    }
    const long before = passed;
    for (int i = 0; passed == before && i < 2000; ++i) nap(5);   // (on a busy box all four may not run for a while)
    stop = true;
    for (auto& t : all) t.join();
    expect(!wrong, "somebody went on though the reads were to hold back");
    expect(passed > before, "somebody was never let go");
}

void options() {
    const auto with = [](const char* how, const char* stand, bool bulk = true) {
        for (auto [k, v] : {std::pair{"FNX_DS41_READ_LINE", how}, {"FNX_DS41_READ_LINE_STAND_MS", stand}})
            if (v) setenv(k, v, 1); else unsetenv(k);
        return read_line_option(bulk);
    };
    expect(!with(nullptr, nullptr).how && !with(nullptr, nullptr, false).how && with(nullptr, nullptr).stand_ms == 150, "off if nothing is said");
    expect(!with("1", nullptr).together() && with("2", "400").together() == 2048 && with("2", "400").stand_ms == 400, "both steps and the limit");
    for (const char* v : {"3", "-1", "x"}) expect(throws([&] { with(v, nullptr); }), "another value");
    for (const char* v : {"19", "10001", ""}) expect(throws([&] { with("2", v); }) || !*v, "a limit out of its range");
    for (const auto& [turn, clock, on] : {std::tuple{"0", 1e6, true}, {"60", 59.9, true}, {"60", 60.1, false}, {"60", 123.4, true}}) {
        setenv("FNX_DS41_READ_LINE_IN_TURN", turn, 1);
        expect(with("2", nullptr).on(clock) == on && !with("0", nullptr).on(clock), "on and off in turn, or on all the time, or off");
    }
    setenv("FNX_DS41_READ_LINE_IN_TURN", "-1", 1);
    expect(throws([&] { with("2", nullptr); }), "less than no time");
    unsetenv("FNX_DS41_READ_LINE_IN_TURN");
    expect(!with("2", nullptr).beside_to, "a long read shares, however long it is");
    for (const auto& [to, fine] : {std::pair{"0", true}, {"1024", true}, {"-1", false}, {"1048577", false}}) {
        setenv("FNX_DS41_READ_LINE_BESIDE_TO", to, 1);
        expect(fine ? with("2", nullptr).beside_to == std::atoi(to) : throws([&] { with("2", nullptr); }), "from where on a read in line shares with nobody");
    }
    unsetenv("FNX_DS41_READ_LINE_BESIDE_TO");
    expect(throws([&] { with("1", nullptr, false); }) && throws([&] { with(nullptr, "5"); }), "without bulk reads, or a wrong limit where it is off");
    with(nullptr, nullptr);
}

// What the server's thread does next while prompts are on their way (serve_reads.hpp): in every state it can find, and then with a clock of its own.
void next_thing() {
    using sfnx::ReadsNext;
    const sfnx::ReadsRule rule{2, 250};
    expect(sfnx::ReadsRule{}.stand_ms == ReadLine{}.stand_ms, "one limit");
    for (int bits = 0; bits < 128; ++bits)
        for (const int on_way : {1, 2})
            for (const double stood : {0., 249., 250., 5000.}) {
                sfnx::ReadsNow n;
                n.on_way = on_way, n.stood_ms = stood;
                n.through = bits & 1, n.answered = bits & 2, n.asked = bits & 4, n.writers = bits & 8, n.shared = bits & 16, n.fresh = bits & 32, n.no_page = bits & 64;
                const auto next = sfnx::reads_next(n, rule);
                const bool can = n.writers && !n.no_page, overdue = can && (stood >= 250 || n.fresh), may_take = n.asked && n.answered && on_way < 2;
                expect((next.what == ReadsNext::window) == (overdue || (can && n.shared && !n.through && !may_take)), "a window for who writes: when it is due, or beside a long read with nothing else to do");
                expect((next.what == ReadsNext::book) == (n.through && !overdue), "a read's end as soon as it is there");
                expect((next.what == ReadsNext::take) == (may_take && !n.through && !overdue), "another request, once the last one has its answer and there is room");
                if (next.what == ReadsNext::wait) expect(next.ms > 0 && next.ms <= 1000 && (!can || stood + next.ms <= 250), "a wait that ends before a window is due");
            }
}
// short_: now and then whoever writes needs a page that only the end of a read brings, and has no window before
void server_on_a_clock(unsigned seed, bool short_) {
    std::mt19937 r(seed);
    const auto between = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(r); };
    struct Read { double begun, through; };
    std::deque<Read> line;
    const sfnx::ReadsRule rule{2, 250};
    double t = 0, wrote = 0, free0 = 0, free1 = 0, asked_at = 0, pause = 0, alone = 0;
    int left = 40, booked = 0;
    bool answered = true, writers = false, starved = false, no_page = false;
    const auto take = [&] {
        const double f0 = between(60, 900), f1 = between(60, 900);
        t += between(5, 60), --left, answered = false;
        const double b0 = std::max(t, free0), e0 = b0 + f0, e1 = std::max(e0, free1) + f1;
        free0 = e0, free1 = e1, alone += f0 + f1;
        line.push_back({b0, e1});
    };
    for (int steps = 0; left || !line.empty(); ++steps) {
        if (steps > 100000) return expect(false, "the server never ends");
        if (line.empty()) {   // (who writes has one window after another until somebody asks)
            starved = no_page = false;
            if (asked_at > t) t = wrote = asked_at;
            take();
            continue;
        }
        if (!answered && line.back().begun <= t) answered = true, asked_at = t + between(1, 150);
        sfnx::ReadsNow n;
        n.on_way = int(line.size()), n.through = line.front().through <= t, n.answered = answered, n.asked = left && answered && asked_at <= t, n.writers = writers, n.stood_ms = t - wrote, n.no_page = no_page;
        const auto next = sfnx::reads_next(n, rule);
        no_page = false;
        if (next.what == sfnx::ReadsNext::window && starved) no_page = true, t += 1e-3;
        else if (next.what == sfnx::ReadsNext::window) pause = std::max(pause, t - wrote), t += between(80, 250), wrote = t;
        else if (next.what == sfnx::ReadsNext::take) take();
        else if (next.what == sfnx::ReadsNext::book) {
            line.pop_front(), ++booked, t += between(40, 100);
            if (!writers || starved) writers = true, wrote = t;
            starved = short_ && r() % 3 == 0;
        } else {
            double news = t + next.ms;
            for (const double at : {line.front().through, answered ? news : line.back().begun, left && answered ? asked_at : news})
                if (at > t) news = std::min(news, at);
            t = news + 1e-3;   // (a clock's own next tick)
        }
    }
    expect(booked == 40, "a read that nobody booked");
    expect(pause <= 250 + 100 + 61, "who writes stood still for longer than the limit, a first word and one more request's beginning");
    expect(t < alone, "reads one behind the other take less time than one at a time");
}
}  // namespace

int main() {
    rule();
    next_thing();
    for (unsigned seed = 1; seed <= 200; ++seed) server_on_a_clock(seed, false), server_on_a_clock(seed, true);
    options();
    news();
    gets_on();
    held_back();
    dropped();
    one_by_one();
    for (const bool rows : {false, true})
        for (const int where : {0, 1}) failures_heard(rows, where);
    flagged_at_once();
    one_flag();
    for (const bool errand : {false, true}) failed_while_held(errand);
    for (unsigned seed = 1; seed <= 60; ++seed) random_lines(seed);
    expect(told_unwanted > 0, "no stage ever asked for one that was stopped");
    expect(!broken, "nothing has failed, and the rooms are broken");
    if (failures) return std::printf("ds41_visits_test: %ld of %ld checks failed\n", failures, checks), 1;
    std::printf("ds41_visits_test: ok (%ld checks)\n", checks);
}
