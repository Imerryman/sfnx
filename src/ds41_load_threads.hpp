// Host threads for the DS41 load. The serial load reads one expert at a time through page faults: 480-570 s for the
// 1214 Q4_K_XL files on the box, whose drive gives about 3.4 GB/s. FNX_DS41_LOAD_THREADS=N (0, the default: the serial
// load) copies cold experts on N threads and fills every card on a thread of its own. What is stored where is the same.
#pragma once

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "env.hpp"

namespace fnx::ds41 {

inline int load_threads() {
    const auto n = env_int("FNX_DS41_LOAD_THREADS", 0);
    if (n < 0 || n > 64) throw std::runtime_error("FNX_DS41_LOAD_THREADS: 0 (serial) to 64");
    return int(n);
}

// f(0) .. f(n - 1), each once, on at most `threads` threads (0 or 1: in order, on the caller). The first exception ends
// the hand-out of items and is rethrown once every thread is back.
template <class F> void parallel_for(size_t n, int threads, const F& f) {
    if (threads <= 1 || n <= 1) {
        for (size_t i = 0; i < n; ++i) f(i);
        return;
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> stop{false};
    std::mutex mu;
    std::exception_ptr first;
    auto work = [&] {
        for (size_t i; !stop.load() && (i = next.fetch_add(1)) < n;) {
            try {
                f(i);
            } catch (...) {
                stop.store(true);
                std::lock_guard<std::mutex> lock(mu);
                if (!first) first = std::current_exception();
            }
        }
    };
    std::vector<std::thread> pool;
    try {
        for (size_t k = 0; k < std::min<size_t>(size_t(threads), n); ++k) pool.emplace_back(work);
    } catch (...) {   // fewer threads than asked still do every item; none is a failure
        if (pool.empty()) throw;
    }
    for (auto& t : pool) t.join();
    if (first) std::rethrow_exception(first);
}

// asks the kernel to start reading a mapped file range now, in large requests; a hint, so a refusal changes nothing
inline void read_ahead(const void* p, size_t bytes) {
    static const uintptr_t page = uintptr_t(sysconf(_SC_PAGESIZE));
    const uintptr_t a = uintptr_t(p) / page * page;
    if (bytes) (void) madvise((void*) a, uintptr_t(p) + bytes - a, MADV_WILLNEED);
}

}  // namespace fnx::ds41
