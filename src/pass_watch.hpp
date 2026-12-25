// The watch over the read of a prompt. Whatever stands still in one stands still for good: a card's stream that waits for another card's flag has no limit (cuStreamWaitValue32), nor has a launch on that card once so
// much is queued there that the driver takes no more, nor a read from a disk that is gone. So another thread looks on. What it goes by is not how long the read takes, which may be as long as it likes, but whether
// anybody in it still gets on.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <mutex>
#include <thread>
#include <utility>

namespace fnx {

inline bool pass_watch_off = false;   // for the block of 26 December alone (FNX_PF_MARK_TEST): reads without a watch

class PassWatch {
public:
    // late(), once, when nobody has got on for limit_s seconds. It ends the process: whoever stands still is left where it is, and a read that is just over waits here meanwhile and tells nobody. They are seconds
    // that this process has seen: one that was held still itself (a signal, a debugger, a machine asleep) has not used them up.
    // moved(): a number that changes whenever anybody else gets on, besides whoever calls step(). Asked every second, on the watch's own thread: from memory alone, since a call into the driver could stand still too.
    // told: for the other of two processes, 1 while the seconds count here (PipeHdr::watched)
    PassWatch(int limit_s, std::function<uint64_t()> moved, std::function<void()> late, int32_t* told = nullptr)
        : limit_s_(limit_s), moved_(std::move(moved)), late_(std::move(late)), told_(told) {
        tell(1);
        if (!pass_watch_off) thread_ = std::thread([this] { look_on(); });
    }
    ~PassWatch() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            over_ = true;
        }
        if (thread_.joinable()) cv_.notify_one(), thread_.join();
        tell(0);
    }
    PassWatch(const PassWatch&) = delete;
    PassWatch& operator=(const PassWatch&) = delete;

    void step() { steps_.fetch_add(1, std::memory_order_relaxed); }   // somebody got on (any thread)

    // Nobody counts while one of these is there, and the limit starts anew after it: whoever has it is not at the read (other lanes' windows, their states on the way to RAM), or waits for something that has a limit of its own
    class Rest {
    public:
        explicit Rest(PassWatch* w) : w_(w) {
            if (w_) w_->rest(1);
        }
        ~Rest() {
            if (w_) w_->rest(-1);
        }
        Rest(const Rest&) = delete;
        Rest& operator=(const Rest&) = delete;

    private:
        PassWatch* w_;
    };

private:
    void look_on() {
        std::unique_lock<std::mutex> lk(mu_);
        uint64_t was = seen();
        for (int quiet = 0;;) {
            if (cv_.wait_for(lk, std::chrono::seconds(1), [&] { return over_; })) return;
            const uint64_t is = seen();   // (with the lock: the read is not over, and nobody comes back from a rest, before this has decided)
            quiet = rests_ || is != was ? 0 : quiet + 1;
            was = is;
            if (quiet >= limit_s_) return late_();
        }
    }
    uint64_t seen() const { return steps_.load(std::memory_order_relaxed) + (moved_ ? moved_() : 0); }
    void rest(int by) {
        std::lock_guard<std::mutex> lk(mu_);
        rests_ += by;
        step();
        tell(!rests_);
    }
    void tell(int counts) {
        if (told_) __atomic_store_n(told_, (int32_t) counts, __ATOMIC_RELEASE);
    }

    const int limit_s_;
    const std::function<uint64_t()> moved_;
    const std::function<void()> late_;
    int32_t* const told_;
    std::atomic<uint64_t> steps_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    int rests_ = 0;
    bool over_ = false;
    std::thread thread_;
};

// A pass of a read on the cards, and beside it the host's work for the next one, on a thread of its own. A pass that breaks off among its launches may leave cards that wait for each other for good, and so would whoever
// lets the engine go. So broken(why) ends the process then, before anything else: that thread may be at a slow disk or a dead one, and nobody waits for it first. A refusal is no such error, whenever it comes: there is
// no room for the read, which is found out before any of it is launched, and whoever asked for it goes on. Nor is a stop, which is no std::exception
class PassRun {
public:
    std::future<void> beside;   // (not a variable of the pass's own function: that one would be waited for on the error's way out of it)
    bool launched = false;      // from before `beside` begins and anything is launched, until all of it is through

    template <class Refusal, class Pass, class Broken> void run(Pass pass, Broken broken) {
        try {
            pass();
        } catch (const Refusal&) {
            throw;
        } catch (const std::exception& x) {
            if (launched) broken(x.what());
            throw;
        }
    }
};

}  // namespace fnx
