// Threads that wait beside a bulk read (ds41_bulk.cu) for the pieces of its layers: a stage's cards launched all at once, a thread a card, and a
// layer's experts on the CPU beside the launches. A piece takes some microseconds and comes thirty times a layer, so whoever waits for the next
// one watches for it; only one that has watched in vain for `watch_us` goes to sleep, and takes the fifty microseconds to wake that a thread takes.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace fnx::ds41 {

class Crew {
    struct alignas(64) Seat {
        std::atomic<unsigned> done{0};
        std::exception_ptr failed;
        std::thread thread;
    };
    std::vector<std::unique_ptr<Seat>> seats_;
    std::function<void(int)> job_;
    alignas(64) std::atomic<unsigned> turn_{0};
    std::atomic<int> asleep_{0};
    std::atomic<bool> stop_{false};
    std::mutex mutex_;
    std::condition_variable wake_;
    bool open_ = false;   // started, not joined

    static void pause() { __asm__ volatile("pause"); }
    void work(Seat& seat, int i, const std::function<void(int)>& begin) {
        using Clock = std::chrono::steady_clock;
        std::exception_ptr unfit;
        try {
            if (begin) begin(i);
        } catch (...) {
            unfit = std::current_exception();
        }
        for (unsigned seen = 0;;) {
            const auto since = Clock::now();
            for (unsigned n = 0; turn_.load() == seen; ++n) {
                pause();
                if (n % 64 || Clock::now() - since < std::chrono::microseconds(watch_us.load(std::memory_order_relaxed))) continue;
                asleep_.fetch_add(1);
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    wake_.wait(lock, [&] { return turn_.load() != seen; });
                }
                asleep_.fetch_sub(1);
            }
            seen = turn_.load();
            if (stop_.load()) return;
            try {
                if (unfit) std::rethrow_exception(unfit);
                job_(i);
            } catch (...) {
                seat.failed = std::current_exception();
            }
            seat.done.store(seen);
        }
    }
    void next() {
        turn_.fetch_add(1);
        if (!asleep_.load()) return;
        std::lock_guard<std::mutex> lock(mutex_);
        wake_.notify_all();
    }

public:
    std::atomic<int> watch_us{100};

    // Members first .. first + n - 1. begin(i): on each one's own thread, before anything else; what it throws comes out of its first job.
    Crew(int first, int n, const std::function<void(int)>& begin = {}) {
        try {
            for (int k = 0; k < n; ++k) {
                seats_.push_back(std::make_unique<Seat>());
                seats_.back()->thread = std::thread([this, seat = seats_.back().get(), i = first + k, begin] { work(*seat, i, begin); });
            }
        } catch (...) {
            dismiss();
            throw;
        }
    }
    ~Crew() { dismiss(); }
    Crew(const Crew&) = delete;
    Crew& operator=(const Crew&) = delete;

    void start(std::function<void(int)> job) {   // on every member; join() before the next, and before what the job reads goes
        if (open_) throw std::logic_error("ds41 crew: a job is under way");
        job_ = std::move(job), open_ = true;
        next();
    }
    // Every member has done its part. The first failure is thrown.
    void join() {
        if (!open_) return;
        const unsigned turn = turn_.load();
        for (auto& s : seats_)
            while (s->done.load() != turn) pause();
        open_ = false;
        std::exception_ptr failed;
        for (auto& s : seats_)
            if (auto e = std::exchange(s->failed, nullptr); e && !failed) failed = e;
        if (failed) std::rethrow_exception(failed);
    }
    bool finished() const {   // join() would not wait
        for (const auto& s : seats_)
            if (open_ && s->done.load() != turn_.load()) return false;
        return true;
    }

private:
    void dismiss() {
        stop_ = true;
        next();
        for (auto& s : seats_)
            if (s->thread.joinable()) s->thread.join();
    }
};

// Joins a crew's job on the way out of a scope that failed: what the job reads is the scope's.
struct CrewJoined {
    Crew& crew;
    ~CrewJoined() {
        try {
            crew.join();
        } catch (...) {   // the scope's own failure says more
        }
    }
};

}  // namespace fnx::ds41
