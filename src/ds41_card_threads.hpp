// A thread for each card of a stage but the first, and the caller for that one: two steps on every card at once, the second nowhere before the first is over everywhere. No CUDA in here.
// A draft in one graph a card (FNX_DS41_DRAFT_EXPERTS) waits for the last of four launches; one after the other they take four times as long, and behind a window each takes longer than in a loop of drafts.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace fnx::ds41 {
class CardThreads {
public:
    using Step = std::function<void(size_t card)>;
    explicit CardThreads(size_t cards) : errors_(cards) {
        for (size_t c = 1; c < cards; ++c) threads_.emplace_back([this, c] { serve(c); });
    }
    ~CardThreads() {
        {
            std::lock_guard<std::mutex> l(mu_);
            quit_ = true;
        }
        go_.notify_all();
        for (auto& t : threads_) t.join();
    }
    CardThreads(const CardThreads&) = delete;
    CardThreads& operator=(const CardThreads&) = delete;
    // Both steps on every card. If the first fails anywhere, the second runs nowhere. Throws what the lowest card threw, once all are through
    void run(const Step& first, const Step& second) {
        {
            std::lock_guard<std::mutex> l(mu_);
            first_ = &first, second_ = &second, left_ = threads_.size(), ++turn_;
            for (auto& e : errors_) e = nullptr;
            there_ = 0, failed_ = false;
        }
        go_.notify_all();
        both(0);
        std::unique_lock<std::mutex> l(mu_);
        done_.wait(l, [&] { return left_ == 0; });
        for (auto& e : errors_)
            if (e) std::rethrow_exception(e);
    }

private:
    void both(size_t c) {
        try {
            (*first_)(c);
        } catch (...) { errors_[c] = std::current_exception(), failed_ = true; }
        ++there_;
        for (int spins = 0; there_.load() < errors_.size(); ++spins)
            if (spins > 2000) std::this_thread::yield();
        if (failed_) return;
        try {
            (*second_)(c);
        } catch (...) { errors_[c] = std::current_exception(); }
    }
    void serve(size_t c) {
        for (unsigned long seen = 0;;) {
            {
                std::unique_lock<std::mutex> l(mu_);
                go_.wait(l, [&] { return quit_ || turn_ != seen; });
                if (quit_) return;
                seen = turn_;
            }
            both(c);
            std::lock_guard<std::mutex> l(mu_);
            if (--left_ == 0) done_.notify_one();
        }
    }
    std::vector<std::exception_ptr> errors_;   // [card]
    std::mutex mu_;
    std::condition_variable go_, done_;
    const Step *first_ = nullptr, *second_ = nullptr;
    unsigned long turn_ = 0;
    size_t left_ = 0;
    bool quit_ = false;
    std::atomic<size_t> there_{0};
    std::atomic<bool> failed_{false};
    std::vector<std::thread> threads_;   // (last: they use all of the above)
};
}
