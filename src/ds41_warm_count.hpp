// FNX_DS41_WARM_COUNT=1, a lab's: what becomes of the guesses that the CPU pool reads ahead while two stages take turns on it, and how long it has nothing to read though a guess of the other stage's,
// whose request is still to come, was given up unfinished. All of it on the service's thread; the pool does what it does without it.
#pragma once
#include "env.hpp"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
namespace fnx::ds41 {
inline bool warm_count_option() {
    const auto v = env_int("FNX_DS41_WARM_COUNT", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_DS41_WARM_COUNT: 0 or 1");
    return v == 1;
}
class WarmCount {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr double OLD_US = 1000, WINDOW_US = 2000;   // a guess older than this counts no more; and an idle pool this long after its last run is between windows
    // A guess of n experts for a request of stage s goes out; done: experts read of the one it takes the place of
    void guess(int s, uint32_t seq, int n, double done) {
        if (now_ >= 0) leave(done, by_guess_);
        open_[s] = {seq, n, 0, false, Clock::now()}, now_ = s, ++guesses_;
    }
    // A request of stage s is answered: whatever was out was taken back as it began
    void ran(int s, uint32_t seq, double done) {
        if (now_ >= 0) {
            Open& o = open_[now_];
            if (o.seq == seq) o.done = done;
            else leave(done, by_run_);
        }
        if (open_[s].n && open_[s].seq == seq) read_ += open_[s].done, whole_ += open_[s].done >= open_[s].n, first_ += open_[s].done >= 1, ++met_;
        open_[s] = {}, now_ = -1, ++runs_;
        last_ = ran_ = Clock::now();
    }
    // The pool has no request; done: experts read of the guess that is out
    void idle(double done) {
        const auto t = Clock::now();
        const double us = micros(last_, t);
        last_ = t;
        if (!runs_ || micros(ran_, t) > WINDOW_US) return;
        idle_us_ += us;
        const bool out = now_ >= 0 && done < open_[now_].n;
        for (int s = 0; s < 2; ++s) {   // the other stage's, given up
            const Open& o = open_[s];
            if (s == now_ || !o.n || !o.cut || o.done >= o.n || micros(o.since, t) > OLD_US) continue;
            if (!out) lost_us_ += us, lost_first_us_ += o.done < 1 ? us : 0;
            else if (done >= 1 && o.done < 1) behind_us_ += us;
        }
        if (!out) empty_us_ += us;
    }
    std::string text() const {
        char b[512];
        std::snprintf(b, sizeof b, "ds41_warm_count_v1 runs=%llu guesses=%llu met=%llu cut_by_run=%llu cut_by_guess=%llu read_of_met=%.2f first_read=%llu all_read=%llu idle_ms=%.1f empty_ms=%.1f lost_ms=%.2f "
                      "lost_first_ms=%.2f behind_ms=%.2f", u(runs_), u(guesses_), u(met_), u(by_run_), u(by_guess_), met_ ? read_ / double(met_) : 0.0, u(first_), u(whole_), idle_us_ / 1e3, empty_us_ / 1e3, lost_us_ / 1e3,
                      lost_first_us_ / 1e3, behind_us_ / 1e3);
        return b;
    }
private:
    struct Open { uint32_t seq = 0; int n = 0; double done = 0; bool cut = false; Clock::time_point since; };
    Open open_[2];
    int now_ = -1;   // the stage whose guess is out
    Clock::time_point last_{}, ran_{};
    uint64_t runs_ = 0, guesses_ = 0, met_ = 0, by_run_ = 0, by_guess_ = 0, first_ = 0, whole_ = 0;
    double read_ = 0, idle_us_ = 0, empty_us_ = 0, lost_us_ = 0, lost_first_us_ = 0, behind_us_ = 0;
    static unsigned long long u(uint64_t v) { return v; }
    static double micros(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
    void leave(double done, uint64_t& why) {
        Open& o = open_[now_];
        o.done = done;
        if (done < o.n) o.cut = true, ++why;
    }
};
}  // namespace fnx::ds41
