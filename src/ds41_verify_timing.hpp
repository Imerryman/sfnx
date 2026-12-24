#pragma once

#include "pipe.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <ostream>

namespace fnx::ds41 {

struct VerifyTiming {
    using Clock = std::chrono::steady_clock;
    static double us(Clock::time_point begin, Clock::time_point end) {
        return std::chrono::duration<double, std::micro>(end - begin).count();
    }

    enum class Path { sync, grouped };
    struct Intervals {
        double submit_us = 0, ticket_gap_us = 0, settle_us = 0, later_submit_us = 0, completion_us = 0, capture_us = 0;
    };

    void add(Path path, int rows, const Intervals& t, const double* stream_ms, int stages) {
        auto& b = totals_[size_t(path)][t.capture_us > 0];
        ++b.windows;
        b.rows += rows;
        b.host.submit_us += t.submit_us;
        b.host.ticket_gap_us += t.ticket_gap_us;
        b.host.settle_us += t.settle_us;
        b.host.later_submit_us += t.later_submit_us;
        b.host.completion_us += t.completion_us;
        b.host.capture_us += t.capture_us;
        for (int s = 0; s < stages; ++s) b.stream_ms[s] += stream_ms[s];
    }

    void add_staged(Path path, int rows, const Intervals& t, const double* card_ms, const StageTable& stage_table) {
        std::array<double, PIPE_MAX_STAGES> stream_ms{};
        for (size_t c = 0; c < stage_table.of.size(); ++c) {
            auto& ms = stream_ms[stage_table.of[c]];
            ms = std::max(ms, card_ms[c]);
        }
        add(path, rows, t, stream_ms.data(), stage_table.n);
    }

    void write(std::ostream& o, Path path, int stages) const {
        const char* name = path == Path::sync ? "sync" : "grouped";
        for (size_t cold = 0; cold < 2; ++cold) {
            const auto& b = totals_[size_t(path)][cold];
            const char* graph = cold ? "capture" : "hit";
            o << "ds41_verify_host_v1 path=" << name << " graph=" << graph
              << " windows=" << b.windows << " rows=" << b.rows
              << " submit_us=" << b.host.submit_us << " ticket_gap_us=" << b.host.ticket_gap_us
              << " settle_us=" << b.host.settle_us << " later_submit_us=" << b.host.later_submit_us
              << " completion_us=" << b.host.completion_us << " capture_us=" << b.host.capture_us << '\n';
            for (int s = 0; s < stages; ++s)
                o << "ds41_verify_device_v1 path=" << name << " graph=" << graph << " stage=" << s
                  << " windows=" << b.windows << " stream_span_ms=" << b.stream_ms[s] << " active_kernel_ms=unavailable\n";
        }
    }

private:
    struct Totals {
        uint64_t windows = 0, rows = 0;
        Intervals host;
        std::array<double, PIPE_MAX_STAGES> stream_ms{};
    };
    std::array<std::array<Totals, 2>, 2> totals_{};
};

}  // namespace fnx::ds41
