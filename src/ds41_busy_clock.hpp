// Where the times of a BusyLog come from (FNX_DS41_BUSY=1): each stage's first card has its events set against the host's clock.
#pragma once

#include "ds41_busy.hpp"

#include <chrono>
#include <cuda_runtime.h>
#include <stdexcept>

namespace fnx::ds41 {

struct BusyCounts {
    unsigned long long polled_ns[2] = {};   // by stage: its first card waited for the CPU inside windows
    double pool_ms = 0;                     // the CPU pool computed
};
struct BusyClock {
    BusyLog log;
    double from = 0;                        // since when it is kept
    BusyCounts began;
    cudaEvent_t mark[2] = {};
    double at[2] = {};                      // when mark passed
    static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    double when(int stage, cudaEvent_t e) const {   // e: on that card, and passed
        float ms = 0;
        if (cudaEventElapsedTime(&ms, mark[stage], e) != cudaSuccess) throw std::runtime_error("ds41 busy: an event's time");
        return at[stage] + ms;
    }
};

}  // namespace fnx::ds41
