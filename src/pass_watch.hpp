// A limit for work that may stand still in a call that never returns. Another thread counts, and what is to be done when the time is up is done there, with whoever stands still left where it is.
#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace fnx {

class PassWatch {
public:
    // late(), once, after limit_s seconds, unless this is gone by then. They are seconds that the process has seen: one that was held still meanwhile (a stop signal, a machine asleep) has not used them up
    PassWatch(int limit_s, std::function<void()> late) : thread_([this, limit_s, late = std::move(late)] {
        std::unique_lock<std::mutex> lk(mu_);
        for (int s = 0; s < limit_s; ++s)
            if (cv_.wait_for(lk, std::chrono::seconds(1), [&] { return over_; })) return;
        late();
    }) {}
    ~PassWatch() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            over_ = true;
        }
        cv_.notify_one();
        thread_.join();
    }
    PassWatch(const PassWatch&) = delete;
    PassWatch& operator=(const PassWatch&) = delete;

private:
    std::mutex mu_;
    std::condition_variable cv_;
    bool over_ = false;
    std::thread thread_;   // (last: the rest is there when it starts)
};

}  // namespace fnx
