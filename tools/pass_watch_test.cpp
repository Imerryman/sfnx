// The limit for a prompt pass that stands still (src/pass_watch.hpp), each case in a process of its own: it ends one that hangs, from another thread, and nothing else.
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>

#include "../src/pass_watch.hpp"

static int bad = 0;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// f in a process of its own, held still meanwhile if `held`: its exit code is `code`, after `from` to `to` seconds
static void ends(const char* what, int code, double from, double to, bool held, const std::function<void()>& f) {
    const double t0 = now();
    const pid_t kid = fork();
    if (!kid) {
        f();
        _exit(0);
    }
    if (held) usleep(300000), kill(kid, SIGSTOP), usleep(3500000), kill(kid, SIGCONT);
    int st = 0, got = -1;
    while (!waitpid(kid, &st, WNOHANG) && now() - t0 < 10) usleep(2000);
    const double took = now() - t0;
    if (WIFEXITED(st)) got = WEXITSTATUS(st);
    if (took >= 10) kill(kid, SIGKILL), waitpid(kid, &st, 0), got = -1;
    if (got != code || took < from || took > to) ++bad, std::printf("FAIL: %s: exit %d after %.2f s, not %d within %.1f to %.1f s\n", what, got, took, code, from, to);
}

int main() {
    using fnx::PassWatch;
    const auto late = [] { _exit(7); };
    ends("one that hangs", 7, 0.9, 2.5, false, [&] {
        PassWatch w(1, late);
        for (;;) pause();   // a call that never returns
    });
    ends("one that is through in time, and what comes after it", 0, 1.7, 3.5, false, [&] {
        { PassWatch w(1, late); usleep(300000); }
        usleep(1500000);
    });
    ends("one that was held still for longer than the limit", 0, 3.5, 6.5, true, [&] {
        PassWatch w(2, late);
        for (int i = 0; i < 80; ++i) usleep(10000);   // 0.8 s of its own
    });
    ends("many in a row, as a long conversation's passes: none is held up at its end", 0, 0.2, 1.5, false, [&] {
        for (int i = 0; i < 200; ++i) {
            PassWatch w(30, late);
            usleep(1000);
        }
    });
    std::printf("pass_watch_test: %s\n", bad ? "FAILED" : "ok");
    return bad != 0;
}
