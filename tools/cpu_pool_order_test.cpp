// The pool's dispatch with the orders forced that nobody can wait for: src/cpu_pool.cpp compiled in here, so that threads can be
// stopped at the points it names (FNX_POOL_AT) and its state read and set by hand.
//   no argument: all; --callers: the one that is for ThreadSanitizer above all (the others are fit for it too); --sum: the two parts' sum alone, a few seconds
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <locale>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace orders {
enum Point { take, job, report, claim, piece, look, wait, idle, join, alone };
void at(Point, int part, long what);
}
#define FNX_POOL_AT(point, part, what) ::orders::at(::orders::point, part, (long) (what))
#define private public
#include "../src/cpu_pool.cpp"
#undef private
#include "cpu_pool_extra_case.hpp"

namespace orders {

using namespace std::chrono;
thread_local bool caller = false;   // this thread is run()'s

// Stops the next thread that comes to a point, until it is let go
struct Hold {
    std::atomic<int> state{0};   // 1 armed, 2 somebody is held
    std::atomic<Point> point{take};   // (these three are atomic too: a thread still in pass() may read them while the next arm() writes)
    std::atomic<long> what{-1};       // -1: any
    std::atomic<bool> of_caller{false};
    void arm(Point p, long w = -1, bool c = false) { point = p, what = w, of_caller = c, state.store(1); }
    void pass(Point p, long w) {
        if (state.load() != 1 || p != point.load()) return;
        const long only = what.load();
        if ((only >= 0 && w != only) || caller != of_caller.load()) return;
        int one = 1;
        if (!state.compare_exchange_strong(one, 2)) return;
        while (state.load() == 2) std::this_thread::sleep_for(microseconds(20));
    }
    bool held(const char* test) {
        for (int k = 0; k < 10000; ++k, std::this_thread::sleep_for(milliseconds(1)))
            if (state.load() == 2) return true;
        fail(std::string(test) + ": nobody came to the point");
        state.store(0);
        return false;
    }
    void go() { state.store(0); }
} one, two;

std::atomic<bool> log_pieces{false}, jitter{false}, counting{false};
std::mutex log_mu;
std::vector<long> pieces;                       // read, in order (one worker)
std::array<std::array<std::atomic<int>, 4096>, 2> ran;   // [part][job]
std::atomic<long> watched{-1};                           // a band: how often each part wrote its own rows of it by themselves
std::array<std::atomic<int>, 2> wrote_alone;

// Workers inside a read of a guess's piece: from the point in front of it to their next one that is no look, or their end. (Released only, acquired by test_whole alone: no thread of the pool
// is put in order with another by it, or ThreadSanitizer would miss what the pool forgets)
std::atomic<int> reading{0};
struct Reads {
    bool on = false;
    void set(bool now) { if (now != on) on = now, reading.fetch_add(now ? 1 : -1, std::memory_order_release); }
    ~Reads() { set(false); }
};

void at(Point p, int part, long what) {
    thread_local Reads reads;
    if (p != look) reads.set(p == piece);
    if (p == piece && log_pieces.load(std::memory_order_relaxed)) {
        const std::lock_guard<std::mutex> l(log_mu);
        pieces.push_back(what);
    }
    if (p == job && counting.load(std::memory_order_relaxed)) ran[(size_t) part][(size_t) what].fetch_add(1);
    if (p == alone && what == watched.load(std::memory_order_relaxed)) wrote_alone[(size_t) part].fetch_add(1);
    one.pass(p, what), two.pass(p, what);
    if (jitter.load(std::memory_order_relaxed)) {
        static std::atomic<unsigned> seed{1};
        thread_local Rng r(seed.fetch_add(1));
        const uint32_t v = r.u32();
        if (p != idle && p != look && v % 8 == 0) std::this_thread::sleep_for(microseconds(v % 1024 == 0 ? 5000 : (v >> 10) % 200));
    }
}

using Dispatch = CpuPool::Dispatch;
PoolOpts opts(int threads, int spin_us) {
    PoolOpts po;
    po.threads = threads, po.spin_us = spin_us;
    return po;
}
constexpr int LONG = 60000000;   // awake for the whole test
void nap(int ms) { std::this_thread::sleep_for(milliseconds(ms)); }
bool settles(const std::function<bool()>& f) {
    for (int k = 0; k < 10000 && !f(); ++k) nap(1);
    return f();
}

// Shutdown: a worker held just before it waits, with the bell set by hand to every value from which a ring, or the end's own mark,
// could bring it back to the one the worker saw
void test_bell(const Case& c) {
    const int fails0 = fails;
    for (int back = -3; back <= 3; ++back) {
        one.arm(wait);
        auto pool = std::make_unique<CpuPool>(*c.A, opts(2, 0));
        if (!one.held("bell")) return;
        auto& bell = pool->dispatch_->lane[0].bell;
        const uint32_t heard = bell.load(), set = heard + (uint32_t) back;
        if (set & Dispatch::QUIT) {
            one.go();
            continue;   // (no ring leads there)
        }
        bell.store(set);
        std::atomic<bool> gone{false};
        std::thread end([&] { pool->stop_workers(), gone.store(true); });
        settles([&] { return bell.load() != set; });
        nap(5);   // its wake-up has gone out, to nobody
        one.go();
        if (!settles([&] { return gone.load(); })) {
            fail("bell: with " + std::to_string(back) + " from the value heard, a worker sleeps for ever");
            std::fflush(stdout);
            std::_Exit(1);   // (nothing can join it)
        }
        end.join();
    }
    if (fails == fails0) ok("a worker held just before its wait ends with the pool, the bell back at the value it heard or next to it");
}

// Two callers in turn that tell each other with a relaxed flag: run, then the other's guess and run
void test_callers(const Case& c) {
    CpuPool pool(*c.A, opts(3, LONG));
    std::atomic<int> turn{0};
    std::atomic<int> bad{0};
    constexpr int TURNS = 400;
    const auto caller_of = [&](int me) {
        caller = true;
        for (int k = me; k < TURNS; k += 2) {
            while (turn.load(std::memory_order_relaxed) != k) std::this_thread::yield();
            const int slots[2] = {k % 8, (k + 3) % 8};
            if (k % 3) pool.warm(k % 2, slots, 2);
            std::string why;
            if (!c.run(pool, (size_t) k % 2, why)) ++bad;
            if (k % 5 == 0) pool.warm(k % 2, slots, 1);
            turn.store(k + 1, std::memory_order_relaxed);
        }
    };
    std::thread a(caller_of, 0), b(caller_of, 1);
    a.join(), b.join();
    if (bad) fail("two callers in turn: " + std::to_string(bad) + " wrong batches");
    else ok(std::string(c.M.name) + ": two callers in turn, with a relaxed flag between them: 400 batches bit for bit among guesses");
}

const size_t UNIT = 768 * 17;   // the small model's units are one piece each

// A worker with a piece in its hands, or half read, while its guess is replaced or a run goes by
void test_dropped(const Case& c) {
    const int fails0 = fails;
    const auto check = [&](const char* what, uint64_t got, uint64_t want) {
        if (got != want) fail(std::string("a dropped guess, ") + what + ": " + std::to_string(got) + " bytes read, want " + std::to_string(want));
    };
    const int a[2] = {0, 1}, b = 2;
    std::string why;
    for (const bool half : {false, true}) {
        const Point where = half ? look : piece;
        const long what = half ? 4096 : 5;
        const uint64_t part = half ? 4096 : 0;   // what it has read of its piece by then
        {
            CpuPool pool(*c.A, opts(2, LONG));
            one.arm(where, what);
            pool.warm(0, a, 2);
            if (!one.held("replaced")) return;
            const uint64_t before = pool.warmed();
            pool.warm(0, &b, 1);
            one.go();
            settles([&] { return pool.warmed() - before >= c.expert() + part; });
            nap(20);
            check(half ? "another came at the third look" : "another came as a piece was taken", pool.warmed() - before, c.expert() + part);
            // the same expert again: its number is another all the same
            one.arm(where, what);
            pool.warm(0, &b, 1);
            if (!one.held("again")) return;
            const uint64_t again = pool.warmed();
            pool.warm(0, &b, 1);
            one.go();
            settles([&] { return pool.warmed() - again >= c.expert() + part; });
            nap(20);
            check("the same expert guessed again", pool.warmed() - again, c.expert() + part);
        }
        {   // a whole run goes by meanwhile, the caller alone doing its jobs
            CpuPool pool(*c.A, opts(2, LONG));
            one.arm(where, what);
            pool.warm(0, a, 2);
            if (!one.held("a run")) return;
            const uint64_t before = pool.warmed();
            if (!c.run(pool, 0, why)) fail("a dropped guess: " + why);
            one.go();
            nap(30);
            check("a run has been", pool.warmed() - before, part);
        }
        {   // all jobs are taken and the last one is still being done
            CpuPool pool(*c.A, opts(2, LONG));
            one.arm(where, what);
            pool.warm(0, a, 2);
            if (!one.held("the last job")) return;
            const uint64_t before = pool.warmed();
            two.arm(report, -1, true);
            std::thread runner([&] {
                caller = true;
                if (!c.run(pool, 0, why)) fail("a dropped guess: " + why);
            });
            if (two.held("the last job")) {
                if (Dispatch::open(pool.dispatch_->lane[0].ticket.load())) fail("a dropped guess: jobs are left");
                one.go();
                nap(30);
                check("a run's last job is being done", pool.warmed() - before, part);
            }
            two.go();
            runner.join();
        }
    }
    if (fails == fails0) ok("a guess that is replaced, or run over: a piece in hand is not begun, one half read not finished, nor while a run's last job is done");
}

// A worker that found the old guess open, far on in it, and then takes from the new one: from its beginning
void test_first_first(const Case& c) {
    const int fails0 = fails;
    const int a[2] = {0, 1}, b[2] = {3, 4};
    const long all = (long) (2 * c.expert() / UNIT);
    for (const long far : {1L, all / 2, all / 2 + 1, all - 1}) {
        CpuPool pool(*c.A, opts(2, LONG));
        one.arm(claim, far);
        pool.warm(0, a, 2);
        if (!one.held("first")) return;
        pool.warm(1, b, 2);
        {
            const std::lock_guard<std::mutex> l(log_mu);
            pieces.clear();
        }
        log_pieces.store(true);
        const uint64_t before = pool.warmed();
        one.go();
        settles([&] { return pool.warmed() - before >= 2 * c.expert(); });
        nap(10);
        log_pieces.store(false);
        const std::lock_guard<std::mutex> l(log_mu);
        bool in_order = (long) pieces.size() == all;
        for (size_t i = 0; in_order && i < pieces.size(); ++i) in_order = pieces[i] == (long) i;
        if (!in_order) fail("the first expert first: held at piece " + std::to_string(far) + " of the old guess, the new one began at " + (pieces.empty() ? "none" : std::to_string(pieces[0])) + ", " + std::to_string(pieces.size()) + " pieces of " + std::to_string(all));
    }
    if (fails == fails0) ok("a worker held on its way to an old guess's piece begins the new guess at its first, and reads it whole");
}

// The pieces of an expert are its units' bytes, each once, in the order that a run reads them: for MXFP4 and for every kind beside it
void test_pieces(int node) {
    using K = iq::Kind;
    const int fails0 = fails;
    const std::vector<LayerKinds> kinds{{K::MXFP4, K::MXFP4}, {K::IQ2_XS, K::MXFP4}, {K::IQ2_XXS, K::IQ2_XXS}, {K::IQ2_XXS, K::IQ3_XXS}, {K::IQ2_S, K::IQ3_S}, {K::IQ3_XXS, K::IQ3_S}, {K::MXFP4, K::IQ2_S}};
    ExpertShape s;   // (DeepSeek's: units of several pieces; the cut of two parts falls inside a block of down's scales)
    s.k_in = 5120, s.ff = 2304, s.n_out = 5120, s.nexp = 4, s.gated = true, s.act = Act::SWIGLU;
    long all = 0;
    for (const int parts : {1, 2}) {
        const NumaArena A(s, std::vector<int>((size_t) parts, node), std::vector<int>(kinds.size(), 3), {}, kinds);
        CpuPool pool(A, opts(1, 0));
        const Dispatch& d = *pool.dispatch_;
        for (int l = 0; l < A.layers(); ++l)
            for (int p = 0; p < parts; ++p) {
                const std::string at = "pieces, " + std::string(iq::name(kinds[(size_t) l].gu)) + " / " + iq::name(kinds[(size_t) l].dn) + ", part " + std::to_string(p) + " of " + std::to_string(parts);
                const Dispatch::Pieces P = d.pieces(p, l);
                std::vector<std::pair<const uint8_t*, size_t>> want, got;
                const auto unit = [&](int m, int b) { want.push_back({A.unit(p, l, m, b, 1), A.unit_bytes(l, m)}); };
                for (int b = 0; b < A.nbp(p); ++b) unit(NumaArena::GATE, b), unit(NumaArena::UP, b);
                for (int b = 0; b < A.nbp(p); ++b) unit(NumaArena::DOWN, b);
                for (int b = 0; b < A.units(p, NumaArena::DBLK) && A.unit_bytes(l, NumaArena::DBLK); ++b) unit(NumaArena::DBLK, b);
                for (size_t k = 0; k < P.all; ++k) {
                    const auto [w, bytes] = d.piece_of(P, k, p, l, 1);
                    if (!bytes || bytes > Dispatch::PIECE) return fail(at + ": piece " + std::to_string(k) + " of " + std::to_string(bytes) + " bytes");
                    if (!got.empty() && got.size() <= want.size() && got.back().second < want[got.size() - 1].second && got.back().first + got.back().second == w) got.back().second += bytes;
                    else got.push_back({w, bytes});
                }
                if (got != want) fail(at + ": not the units one after another (" + std::to_string(got.size()) + " runs of pieces for " + std::to_string(want.size()) + " units)");
                all += (long) P.all;
            }
    }
    if (fails == fails0) ok("pieces: " + std::to_string(all) + " of them are an expert's units, each byte once, MXFP4 and i-quants, one part and two");
}

// spin_us is spin_us, guess or not
void test_deadline(const Case& c) {
    const int fails0 = fails;
    const int a[2] = {0, 1};
    std::string why;
    const auto asleep = [](CpuPool& pool) { return pool.dispatch_->lane[0].asleep.load() == 1; };
    {
        CpuPool pool(*c.A, opts(2, 0));
        settles([&] { return asleep(pool); });
        nap(5);
        one.arm(idle);
        if (!c.run(pool, 3, why)) fail("deadline: " + why);
        if (!one.held("deadline")) return;   // woken by the run, and just done with it
        pool.warm(0, a, 2);
        one.go();
        if (!settles([&] { return asleep(pool); })) fail("deadline, spin 0: does not sleep");
        nap(20);
        if (pool.warmed()) fail("deadline, spin 0: " + std::to_string(pool.warmed()) + " bytes of a guess read");
    }
    {
        CpuPool pool(*c.A, opts(2, 200000));
        one.arm(piece, 3);
        pool.warm(0, a, 2);
        if (!one.held("deadline")) return;
        const uint64_t before = pool.warmed();
        nap(250);   // past its time, with a piece in its hands
        one.go();
        if (!settles([&] { return asleep(pool); })) fail("deadline: does not sleep");
        nap(20);
        if (pool.warmed() - before != UNIT) fail("deadline: " + std::to_string(pool.warmed() - before) + " bytes read after it, want one piece");
    }
    if (fails == fails0) ok("a guess keeps nobody awake: none of it read with spin 0, no more than the piece in hand past the time");
}

// Every job of every run once, counted where it is begun: a worker held in front of the ticket over whole runs and let go in the
// middle of a later one, then all of them held at random
void test_once(const Case& c) {
    const int fails0 = fails;
    long runs = 0, jobs = 0;
    std::string why;
    const auto reset = [&] {
        for (auto& p : ran)
            for (auto& j : p) j.store(0);
    };
    const auto check = [&](CpuPool& pool, const char* what) {
        for (int p = 0; p < pool.parts(); ++p) {
            const int n = pool.plan_->jobs[p];
            for (int j = 0; j < 4096; ++j) {
                const int k = ran[(size_t) p][(size_t) j].load();
                if (k != (j < n)) return fail(std::string(what) + ": job " + std::to_string(j) + " of " + std::to_string(n) + ", part " + std::to_string(p) + ", begun " + std::to_string(k) + " times");
                jobs += k;
            }
        }
        ++runs;
    };
    counting.store(true);
    for (int later = 0; later < 4; ++later) {
        CpuPool pool(*c.A, opts(3, LONG));
        nap(5);
        one.arm(take);
        reset();
        std::atomic<bool> over{false};
        std::thread runner([&] {
            caller = true;
            if (!c.run(pool, 2, why)) fail("once: " + why);
            check(pool, "once, held in its run");
            for (int k = 0; k < later; ++k) {
                reset();
                if (!c.run(pool, (size_t) k % 3, why)) fail("once: " + why);
                check(pool, "once, held over a run");
            }
            two.arm(job, -1, true);   // in the middle of this one it is let go
            reset();
            if (!c.run(pool, 3, why)) fail("once: " + why);
            check(pool, "once, let go in a run");
            over.store(true);
        });
        if (one.held("once")) {
            settles([&] { return two.state.load() == 2 || over.load(); });
            one.go();
            nap(5);
        }
        two.go();
        runner.join();
        two.go();
    }
    caller = true;
    for (int spin : {0, 50, 20000}) {
        CpuPool pool(*c.A, opts(5, spin));
        jitter.store(true);
        Rng r(9);
        for (const uint64_t t0 = now_ns(); now_ns() - t0 < 5000000000ull && fails == fails0;) {
            reset();
            for (int g = r.below(3); g-- > 0;) {
                const int slots[2] = {r.below(8), r.below(8)};
                pool.warm(r.below(2), slots, 2);
            }
            if (!c.run(pool, (size_t) r.below((int) c.bs.size()), why)) fail("once: " + why);
            check(pool, "once, held at random");
        }
        jitter.store(false);
    }
    caller = false;
    counting.store(false);
    if (fails == fails0) ok(std::string(c.M.name) + ": every job once: " + std::to_string(jobs) + " jobs of " + std::to_string(runs) + " runs, workers held over whole runs and at random");
}

// Many guesses on top of one another with workers held at random, and the last one, left alone, read whole and no byte twice
void test_whole(const Case& c) {
    const int fails0 = fails;
    CpuPool pool(*c.A, opts(4, LONG));
    Rng r(12);
    int guesses = 0;
    for (const uint64_t t0 = now_ns(); now_ns() - t0 < 6000000000ull && fails == fails0;) {
        jitter.store(true);
        for (int k = 1 + r.below(4); k-- > 0; ++guesses) {
            const int slots[3] = {r.below(8), r.below(8), r.below(8)};
            pool.warm(r.below(2), slots, 1 + r.below(3));
            if (r.below(2)) std::this_thread::sleep_for(microseconds(r.below(300)));
        }
        pool.warm(0, nullptr, 0);   // nothing: whoever has a piece drops it
        jitter.store(false);
        // (not by the clock: a worker that the machine had stopped for longer than 8 ms added its last step to the next guess's bytes)
        if (!settles([] { return reading.load(std::memory_order_acquire) == 0; })) fail("whole: somebody still reads a dropped guess");
        const uint64_t before = pool.warmed();
        const int slots[2] = {1, 6};
        pool.warm(1, slots, 2);
        settles([&] { return pool.warmed() - before >= 2 * c.expert(); });
        nap(2);
        if (pool.warmed() - before != 2 * c.expert()) fail("whole: " + std::to_string(pool.warmed() - before) + " bytes read, want " + std::to_string(2 * c.expert()));
    }
    if (fails == fails0) ok("a guess after " + std::to_string(guesses) + " others that came on top of one another: read whole each time, and no more");
}

// Batch::sum: the part that comes second to a band of columns adds the other's rows to its own. Every order in which the two can meet there, with one thread a part (part 0's is the caller): one is through before
// the other looks, either way round; or both look before either has said that it is through, and then either is the first to say so. And many threads held at random
void test_sum(const Case& c) {
    const int fails0 = fails;
    std::string why;
    int met = 0;
    const char* const names[] = {"part 0 through before part 1 looks", "part 1 through before part 0 looks", "both look first, part 0 done first", "both look first, part 1 done first"};
    for (size_t i = 0; i < c.bs.size(); ++i)
        for (const long band : {0L, 5L})
            for (int order = 0; order < 4; ++order) {
                CpuPool pool(*c.A, opts(1, LONG));
                watched.store(band), wrote_alone[0].store(0), wrote_alone[1].store(0);
                const Point where = order < 2 ? join : alone;
                const bool zero_last = order % 2;   // (part 0 comes, or adds up, last)
                Hold &last = one, &first = two;
                last.arm(where, band, zero_last);
                if (order >= 2) first.arm(where, band, !zero_last);
                bool right = false;
                std::thread runner([&] {
                    caller = true;
                    right = c.run_sum(pool, i, why);
                });
                const bool there = last.held(names[order]) && (order < 2 || first.held(names[order]));
                if (there) {
                    first.go();
                    if (!settles([&] { return pool.joined_[(size_t) band].run.load() == 1; })) fail(std::string("a sum, ") + names[order] + ": the first of them never said that it was through");   // (the pool's first run)
                }
                first.go(), last.go();
                runner.join();
                const int w0 = wrote_alone[0].load(), w1 = wrote_alone[1].load();
                if (!right) fail(std::string("a sum, ") + names[order] + ", batch " + std::to_string(i) + ", band " + std::to_string(band) + ": " + why);
                if (there && (w0 != (order != 1) || w1 != (order != 0))) fail(std::string("a sum, ") + names[order] + ": the parts wrote rows of their own " + std::to_string(w0) + " and " + std::to_string(w1) + " times");
                met += there;
            }
    watched.store(-1);
    int runs = 0;
    {
        CpuPool pool(*c.A, opts(4, LONG));
        caller = true, jitter.store(true);
        for (const uint64_t t0 = now_ns(); now_ns() - t0 < 2000000000ull && fails == fails0; ++runs)
            if (!c.run_sum(pool, (size_t) runs % c.bs.size(), why)) fail("a sum, threads held at random: " + why);
        caller = false, jitter.store(false);
    }
    if (fails == fails0) ok("the two parts' sum: the four orders in which they meet at a band, " + std::to_string(met) + " times, and " + std::to_string(runs) + " batches with threads held at random, bit for bit");
}

}  // namespace orders

int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    std::thread([] {
        std::this_thread::sleep_for(std::chrono::seconds(400));
        std::printf("FAIL: cpu_pool_order_test still running after 400 s (a hang?)\n");
        std::fflush(stdout);
        std::_Exit(2);
    }).detach();
    try {
        const Case single(topology().nodes[0], 1), pair(topology().nodes[0], 2), iq_pair(topology().nodes[0], 2, IQ_KINDS);
        if (only != "--sum") orders::test_callers(pair), orders::test_callers(iq_pair);
        if (only != "--callers") orders::test_sum(pair), orders::test_sum(iq_pair);
        if (only != "--callers" && only != "--sum") {
            orders::test_bell(single);
            orders::test_dropped(single);
            orders::test_first_first(single);
            orders::test_deadline(single);
            orders::test_pieces(topology().nodes[0]);
            orders::test_once(pair);
            orders::test_once(iq_pair);
            orders::test_whole(pair);
        }
    } catch (const std::exception& e) {
        fail(std::string("exception: ") + e.what());
    }
    std::printf("cpu_pool_order_test: %s\n", fails ? (std::to_string(fails) + " FAILED").c_str() : "all passed");
    return fails ? 1 : 0;
}
