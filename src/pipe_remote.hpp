// The first stage's process's end of the channel to the last's (ds41 WP5b, pipe.hpp FNX_LAYERS, pipe_chan.hpp), and
// the last's: the shared file, the hand-off links laid in it, posts from any thread (a saved state freed on another
// thread drops the last stage's copy), results by their command's number (a window finished out of its launch order
// finds its own).
#pragma once

#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "env.hpp"
#include "pipe.hpp"
#include "pipe_chan.hpp"

namespace fnx {

struct PipeRemote {
    PipeChan chan;
    PipeLink win, pf;            // the windows' and the prompt chunks' links, in the file
    bool registered = false;     // the file registered with CUDA (once a process)
    uint64_t ready_cmd = 0;      // the first: the current engine's PK_ENGINE (its PK_READY)
    std::mutex mu;
    std::unordered_map<uint64_t, std::pair<uint32_t, PipeMsg>> early;   // results read while waiting for an earlier one's
    uint64_t next_id = 0;        // saved states' ids (the first stage's)
    unsigned pf_seq = 0;         // prompt chunks' hand-off numbers, from 1 (both processes count them alike)

    PipeRemote() {
        const long long s = env_int("FNX_PIPE_REPLY_S", 60);
        if (s < 1) throw std::runtime_error("FNX_PIPE_REPLY_S: seconds, 1 or more, got " + std::to_string(s));
        chan.limit_s = (double) s;
    }
    uint64_t post(uint32_t kind, const PipeMsg& m) {
        std::lock_guard<std::mutex> g(mu);
        return chan.post(kind, m);
    }
    // command num's result (the engine's thread alone waits), within timeout_s (0: the channel's limit)
    PipeMsg wait(uint64_t num, uint32_t want, double timeout_s = 0) {
        uint32_t kind = 0;
        PipeMsg m;
        auto it = early.find(num);
        if (it != early.end()) {
            chan.check_stopped();   // as a result still in the ring (PipeChan::wait)
            kind = it->second.first;
            m = std::move(it->second.second);
            early.erase(it);
        } else {
            for (;;) {
                uint64_t n = 0;
                chan.take_result(kind, n, m, timeout_s);
                if (n == num) break;
                if (n > chan.posted() || early.count(n)) throw std::runtime_error("pipe: a result for command " + std::to_string(n) + " unasked");
                early.emplace(n, std::make_pair(kind, std::move(m)));
                m = PipeMsg{};
            }
        }
        if (kind != want)
            throw std::runtime_error("pipe: command " + std::to_string(num) + "'s result is of kind " + std::to_string(kind) + ", not " + std::to_string(want));
        return m;
    }
    PipeMsg call(uint32_t kind, const PipeMsg& m, uint32_t want) { return wait(post(kind, m), want); }
};

// This process ends here, and nothing on the way may hold it up. The other one (r null: there is none) hears why first. Nothing is unwound: an engine that is let go waits for its cards to be idle, which one whose
// stream waits for a lost flag never is, and its page-locked memory takes minutes to free. The message is written if there is room for it: whoever reads this process's output may have stopped, with another thread of
// it already waiting there, so it goes past the C library's lock and in one piece that a pipe with room takes whole. Whatever else stands still is over in 5 s
[[noreturn]] inline void pipe_end(PipeRemote* r, const char* who, const std::string& why) {
    ::signal(SIGALRM, SIG_DFL);
    sigset_t s;
    ::sigemptyset(&s), ::sigaddset(&s, SIGALRM);
    ::pthread_sigmask(SIG_UNBLOCK, &s, nullptr);
    ::alarm(5);
    if (r) r->chan.fail(why);
    const std::string said = std::string(who) + ": " + why + "\n";
    pollfd out{STDERR_FILENO, POLLOUT, 0};
    if (::poll(&out, 1, 1000) == 1 && (out.revents & POLLOUT)) (void) !::write(STDERR_FILENO, said.data(), std::min(said.size(), (size_t) PIPE_BUF));
    std::_Exit(EXIT_FAILURE);
}
// What the last stage's process does with the engine it holds until it is told to stop: a failure ends it like that
template <class Serve>
void pipe_serve(PipeRemote& r, const char* who, Serve serve) {
    try {
        serve();
    } catch (const std::exception& x) {
        pipe_end(&r, who, x.what());
    }
}

// the last stage's process hands its end to the Engine it makes (tools/sfnx_stage.cpp, before the Engine); the first
// stage's Engine makes its own
inline std::shared_ptr<PipeRemote>& pipe_remote_handoff() {
    static std::shared_ptr<PipeRemote> r;
    return r;
}

}  // namespace fnx
