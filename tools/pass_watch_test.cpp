// The watch over a prompt's read (src/pass_watch.hpp), each case in a process of its own: it ends one in which nobody gets on any more, from another thread, and no other one, however long that takes. A pass that breaks
// off among its launches ends the process before anybody waits for the thread beside it. And which of the n-gram table's reads the watch goes by (PleRows::moved): a gather's own, those that came.
#include <signal.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "../src/gguf.hpp"
#include "../src/pass_watch.hpp"
#include "../src/ple_io.hpp"

using fnx::PassRun;
using fnx::PassWatch;

static int bad = 0;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void nap(double s) { std::this_thread::sleep_for(std::chrono::duration<double>(s)); }
// f in a process of its own, held still for 3.5 s after 0.3 if `held`: its exit code is `code`, after `from` to `to` seconds
static void ends(const char* what, int code, double from, double to, const std::function<void()>& f, bool held = false) {
    std::fflush(stdout);
    const double t0 = now();
    const pid_t kid = fork();
    if (!kid) {
        f();
        _exit(0);
    }
    if (held) nap(0.3), kill(kid, SIGSTOP), nap(3.5), kill(kid, SIGCONT);
    int st = 0, got = -1;
    while (!waitpid(kid, &st, WNOHANG) && now() - t0 < 15) usleep(2000);
    const double took = now() - t0;
    if (took >= 15) kill(kid, SIGKILL), waitpid(kid, &st, 0);
    else if (WIFEXITED(st)) got = WEXITSTATUS(st);
    if (got != code || took < from || took > to) ++bad, std::printf("FAIL: %s: exit %d after %.2f s, not %d within %.1f to %.1f s\n", what, got, took, code, from, to);
}
struct NoRoom : std::runtime_error { using std::runtime_error::runtime_error; };   // as Refused
struct Stop {};                                                                   // as the server's Interrupted
[[noreturn]] static void stand_still() {
    for (;;) pause();   // a call that never returns
}

static void check(bool ok, const char* what) {
    if (!ok) ++bad, std::printf("FAIL: %s\n", what);
}
// a table of 4,096 rows of 1 KiB in a file of its own, read from there
static void table() {
    constexpr uint64_t W = 256, ROWS = 4096;
    const std::string path = "/dev/shm/pass_watch_test." + std::to_string(getpid()) + ".gguf";
    {
        std::vector<uint8_t> b;
        const auto put = [&](const auto& v) { b.insert(b.end(), (const uint8_t*) &v, (const uint8_t*) &v + sizeof v); };
        put(uint32_t(0x46554747)), put(uint32_t(3)), put(uint64_t(1)), put(uint64_t(0));                       // "GGUF", version 3, one tensor, no keys
        put(uint64_t(1)), b.push_back('w'), put(uint32_t(2)), put(W), put(ROWS), put(uint32_t(0)), put(uint64_t(0));   // w: W x ROWS of F32
        b.resize((b.size() + 31) / 32 * 32 + W * ROWS * 4);
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f || std::fwrite(b.data(), 1, b.size(), f) != b.size() || std::fclose(f)) throw std::runtime_error("cannot write " + path);
    }
    setenv("FNX_NGRAM_CACHE_MIB", "4", 1), setenv("FNX_NGRAM_THREADS", "8", 1);
    {
        const fnx::Gguf g(path);
        fnx::PleRows rows(g, g.t("w"), fnx::PleRows::Mode::DISK);
        const auto some = [](uint64_t from) {   // 64 rows, each in a page of its own
            std::vector<uint64_t> r;
            for (uint64_t i = 0; i < 64; ++i) r.push_back(from + 8 * i);
            return r;
        };
        std::vector<uint8_t> to(64 * rows.row_bytes());
        rows.gather(some(0).data(), 64, to.data());
        const uint64_t own = rows.moved();
        check(own == 64, "a gather's reads count, each once");
        rows.prefetch(some(1024));
        for (int i = 0; i < 5000 && rows.stats().read_ops < 128; ++i) usleep(1000);
        rows.gather(some(0).data(), 64, to.data());   // (from the cache, once the reads ahead are over)
        check(rows.stats().read_ops == 128 && rows.moved() == own, "reads ahead of a gather count");
        if (truncate(path.c_str(), 2 << 20)) throw std::runtime_error("cannot cut " + path);
        bool failed = false;
        try {
            rows.gather(some(3000).data(), 64, to.data());
        } catch (const std::exception&) {
            failed = true;
        }
        check(failed && rows.moved() == own, "a read that did not come counts");
    }
    unlink(path.c_str());
}

int main() {
    const auto late = [] { _exit(7); };
    ends("one that stands still from the start", 7, 0.9, 3, [&] {
        PassWatch w(1, nullptr, late);
        stand_still();
    });
    ends("one that is through in time, and what comes after it", 0, 1.7, 4, [&] {
        { PassWatch w(1, nullptr, late); nap(0.3); }
        nap(1.5);
    });
    ends("many in a row, as a conversation's reads: none is held up at its end", 0, 0.2, 2, [&] {
        for (int i = 0; i < 200; ++i) {
            PassWatch w(30, nullptr, late);
            usleep(1000);
        }
    });
    // longer than the limit, and somebody gets on
    ends("one whose thread gets on for longer than the limit", 0, 4.9, 9, [&] {
        PassWatch w(2, nullptr, late);
        for (int i = 0; i < 20; ++i) nap(0.25), w.step();
    });
    static std::atomic<uint64_t> card;   // a number that a card writes
    const auto moved = [] { return card.load(); };
    const auto cards = [](double seconds) {
        std::thread([seconds] { for (const double t0 = now(); now() - t0 < seconds;) nap(0.25), ++card; }).detach();
    };
    ends("one whose thread stands still in a launch while the cards get on", 0, 4.9, 9, [&] {
        PassWatch w(2, moved, late);
        cards(5);
        nap(5);
    });
    ends("one whose cards stop after a while", 7, 4.4, 8, [&] {
        PassWatch w(2, moved, late);
        cards(3);
        stand_still();
    });
    // whoever waits for something with a limit of its own
    ends("a rest that is longer than the limit", 0, 3.9, 7, [&] {
        PassWatch w(2, nullptr, late);
        const PassWatch::Rest rest(&w);
        nap(4);
    });
    ends("one that stands still after its rest, one within another", 7, 4.9, 9, [&] {
        PassWatch w(2, nullptr, late);
        {
            const PassWatch::Rest rest(&w), no_watch(nullptr);
            { const PassWatch::Rest more(&w); }
            nap(3.2);   // (the inner one's end is not the outer one's)
        }
        stand_still();
    });
    ends("one that was held still for longer than the limit", 0, 4.5, 8, [&] {
        PassWatch w(2, nullptr, late);
        for (int i = 0; i < 100; ++i) usleep(10000);   // 1 s of its own
    }, true);
    ends("what the other process sees of it", 0, 0, 5, [&] {
        int32_t told = 0;
        bool ok = true;
        {
            PassWatch w(30, nullptr, late, &told);
            ok = ok && told == 1;
            { const PassWatch::Rest rest(&w); ok = ok && told == 0; }
            ok = ok && told == 1;
        }
        _exit(ok && told == 0 ? 0 : 9);
    });
    // a pass that breaks off, with a thread beside it that is at a slow disk
    const auto pass = [](bool launched, auto x) {
        PassRun r;
        try {
            r.run<NoRoom>([&] {
                r.launched = launched;
                if (launched && std::is_same_v<decltype(x), std::runtime_error>) r.beside = std::async(std::launch::async, [] { nap(8); });
                throw x;
            }, [](const std::string& why) { _exit(why == "a card's error" ? 7 : 8); });
        } catch (const NoRoom&) {
            _exit(5);
        } catch (const std::exception&) {
            _exit(6);
        } catch (const Stop&) {
            _exit(4);
        }
    };
    const std::runtime_error error("a card's error");
    ends("a pass that breaks off among its launches", 7, 0, 3, [&] { pass(true, error); });
    ends("a pass that fails before them", 6, 0, 3, [&] { pass(false, error); });
    for (const bool launched : {false, true}) {   // (never with launches behind it, but if it were so)
        ends("a pass there is no room for", 5, 0, 3, [&] { pass(launched, NoRoom("no page is free")); });
        ends("a pass that is stopped", 4, 0, 3, [&] { pass(launched, Stop{}); });
    }
    try {
        table();
    } catch (const std::exception& x) {
        ++bad, std::printf("FAIL: the table: %s\n", x.what());
    }
    std::printf("pass_watch_test: %s\n", bad ? "FAILED" : "ok");
    return bad != 0;
}
