// The watch over a prompt's read (src/pass_watch.hpp), each case in a process of its own: it ends one in which nobody gets on any more, from another thread, and no other one, however long that takes.
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <thread>

#include "../src/pass_watch.hpp"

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
[[noreturn]] static void stand_still() {
    for (;;) pause();   // a call that never returns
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
    std::printf("pass_watch_test: %s\n", bad ? "FAILED" : "ok");
    return bad != 0;
}
