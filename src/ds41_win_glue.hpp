// FNX_DS41_WIN_GLUE=1: two waits of the host on the last stage's cards go, between a window there and the next (docs/ds41-win-glue.md). No CUDA in here.
//   - The 64 best of every row, which a drawn word needs, are made right behind the window (Engine::top_ahead). Without it the host waits for the window, sends for them and waits again.
//   - The other group's window is queued on the last stage as soon as this group's draft is queued there (Engine::draft_block's `next`), and not once that draft is back.
// What runs on a stream, and in which order, stays as it is: the window, its best words, the draft, the next window.
#pragma once
#include "env.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace fnx::ds41 {
// block: the lanes draft by the block source. The second wait is there only with a draft over the stage's cards and with the next window queued behind it at all
inline bool win_glue_option(bool block) {
    const auto v = env_int("FNX_DS41_WIN_GLUE", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_DS41_WIN_GLUE: 0 or 1, got " + std::to_string(v));
    if (v && (!block || env_int("FNX_DS41_DRAFT_CARDS", 0) != 1 || env_int("FNX_DS41_NEXT_FIRST", 0) != 1))
        throw std::runtime_error("FNX_DS41_WIN_GLUE=1 needs FNX_BATCH_DRAFTS=block, FNX_DS41_DRAFT_CARDS=1 and FNX_DS41_NEXT_FIRST=1: it queues the next window behind such a draft");
    return v == 1;
}
// The question that a window was launched with has to be the one that is asked once it is finished: its penalties are in its logits by then, so no second one can be answered from those
template <class Penalties> void same_question(unsigned window, int rows, const Penalties& told, int asked_rows, const Penalties& asked) {
    if (rows != asked_rows || !(told == asked))
        throw std::logic_error("top_tokens: window " + std::to_string(window) + " was launched for other rows or penalties than are asked for now, and those are in its logits already");
}
// Looks on while the host queues the next window behind a draft. Whatever stands still there does so for good, and the host with it: an expert that never arrives, a launch that the driver takes no more of. Nobody would
// come to look at the draft then. So once `until` is over, stuck(why), on this watch's own thread: it ends the process (Engine::stuck), and whoever stands still is left where it is
class SubmitWatch {
public:
    using Clock = std::chrono::steady_clock;
    explicit SubmitWatch(std::function<void(const std::string&)> stuck, std::chrono::milliseconds look = std::chrono::milliseconds(250)) : stuck_(std::move(stuck)), look_(look), thread_([this] { look_on(); }) {}
    ~SubmitWatch() {
        {
            std::lock_guard<std::mutex> l(mu_);
            over_ = true;
        }
        cv_.notify_one();
        thread_.join();
    }
    SubmitWatch(const SubmitWatch&) = delete;
    SubmitWatch& operator=(const SubmitWatch&) = delete;
    class Armed {
        SubmitWatch& w_;
    public:
        Armed(SubmitWatch& w, Clock::time_point until) : w_(w) { w_.set(until); }
        ~Armed() { w_.set({}); }
        void in_time() { w_.in_time(); }   // it came back: throws if that was past the limit, though the watch has not looked yet, and else takes the watch off
        Armed(const Armed&) = delete;
        Armed& operator=(const Armed&) = delete;
    };

private:
    void set(std::optional<Clock::time_point> until) {
        std::lock_guard<std::mutex> l(mu_);
        until_ = until;
    }
    void in_time() {
        std::lock_guard<std::mutex> l(mu_);
        if (until_ && Clock::now() > *until_) throw std::runtime_error("the next window could not be queued behind the draft in time");
        until_.reset();
    }
    void look_on() {
        std::unique_lock<std::mutex> l(mu_);
        while (!cv_.wait_for(l, look_, [&] { return over_; }))
            if (until_ && Clock::now() > *until_) {
                until_.reset();
                stuck_("the next window could not be queued behind the draft in time: its launch, or an expert that it waits for, stands still");
            }
    }
    const std::function<void(const std::string&)> stuck_;
    const std::chrono::milliseconds look_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::optional<Clock::time_point> until_;
    bool over_ = false;
    std::thread thread_;   // (last: it uses all of the above)
};
// All of a draft is queued on every card of its stage, and nobody has waited for it: what comes next. submit(held): the window's part, with the stage's lock as the draft has had it since before its first launch. It is handed
// over and not let go, so nobody has to be waited for, and whoever wants the stage meanwhile, a piece of a bulk read, comes behind both on every card. armed: the draft's own limit, counted from its launch
template <class Lock, class Submit> void submit_behind(Lock& held, SubmitWatch::Armed& armed, const Submit& submit) {
    try {
        submit(held.owns_lock());
    } catch (const std::exception& e) {   // (some cards may have the window and others not: the Engine is done)
        throw std::runtime_error(std::string("the next window could not be queued behind the draft: ") + e.what());
    }
    armed.in_time();
    if (held.owns_lock()) held.unlock();
}
// When a draft was over, by the host's clock, though the host looked only later, being at the next window's launches. The planner prices a draft by that time, and those launches are none of it. The cards say how long after
// an earlier draft it was over (two events of one stream): the last one whose end the host SAW. What was worked out this way is never measured from. A second after that sight fits() is false: the host waits for the next draft as
// without the setting, and has seen one again
class EndClock {
public:
    using Clock = std::chrono::steady_clock;
    bool fits(Clock::time_point now) const { return seen_ && now - *seen_ < std::chrono::seconds(1); }
    void seen(Clock::time_point at) { seen_ = at; }   // the host was looking when it ended
    // since_ms: from the end that was seen to this one's. submitted: when the launches began. -> how many ms ago it ended, and never more than the launches took: what came before them is the draft's in any case
    double late(Clock::time_point submitted, Clock::time_point now, double since_ms) const {
        const double all = std::chrono::duration<double, std::milli>(now - submitted).count();
        const double ago = std::chrono::duration<double, std::milli>(now - *seen_).count() - since_ms;
        return std::clamp(ago, 0.0, std::max(0.0, all));
    }
private:
    std::optional<Clock::time_point> seen_;
};
}  // namespace fnx::ds41
