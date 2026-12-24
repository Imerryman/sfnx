// A thread that stays, for the CPU's part of every layer of a bulk read (ds41_bulk.cu): a new one a layer costs a short read 8 of its 620 ms. It watches
// for its next job; only when it has watched in vain for `watch_us` does it go to sleep, and takes the fifty microseconds to wake that a thread takes.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace fnx::ds41 {

class Errand {
    std::function<void()> job_;
    std::exception_ptr failed_;
    alignas(64) std::atomic<unsigned> given_{0};   // jobs so far
    alignas(64) std::atomic<unsigned> done_{0};    // the last one that is through
    std::atomic<bool> asleep_{false}, stop_{false};
    std::mutex mutex_;
    std::condition_variable wake_;
    bool open_ = false;   // started, not joined
    std::thread thread_;

    static void pause() { __asm__ volatile("pause"); }
    void work() {
        using Clock = std::chrono::steady_clock;
        for (unsigned seen = 0;;) {
            const auto since = Clock::now();
            for (unsigned n = 0; given_.load() == seen; ++n) {
                pause();
                if (n % 64 || Clock::now() - since < std::chrono::microseconds(watch_us.load(std::memory_order_relaxed))) continue;
                std::unique_lock<std::mutex> lock(mutex_);
                asleep_ = true;   // (before it looks once more: next() either sees this or is seen)
                wake_.wait(lock, [&] { return given_.load() != seen; });
                asleep_ = false;
            }
            seen = given_.load();
            if (stop_.load()) return;
            try {
                job_();
            } catch (...) {
                failed_ = std::current_exception();
            }
            done_.store(seen);
        }
    }
    void next() {
        given_.fetch_add(1);
        if (!asleep_.load()) return;
        std::lock_guard<std::mutex> lock(mutex_);
        wake_.notify_all();
    }

public:
    std::atomic<int> watch_us{100};

    Errand() { thread_ = std::thread([this] { work(); }); }
    ~Errand() {
        stop_ = true;
        next();
        thread_.join();
    }
    Errand(const Errand&) = delete;
    Errand& operator=(const Errand&) = delete;

    void start(std::function<void()> job) {   // join() before the next, and before what the job reads goes
        if (open_) throw std::logic_error("ds41 errand: a job is under way");
        job_ = std::move(job), open_ = true;
        next();
    }
    void join() {   // the job is through; throws what it threw
        if (!open_) return;
        while (done_.load() != given_.load()) pause();
        open_ = false;
        if (auto e = std::exchange(failed_, nullptr)) std::rethrow_exception(e);
    }
};

// Joins the job on the way out of a scope that failed: what it reads is the scope's.
struct ErrandJoined {
    Errand& errand;
    ~ErrandJoined() {
        try {
            errand.join();
        } catch (...) {   // the scope's own failure says more
        }
    }
};

}  // namespace fnx::ds41
