// Quiescent lab snapshots. The phase boundaries own their samples, independently of the tier report's baselines.
#pragma once

#include "cpu_pool.hpp"
#include "tier_dev.hpp"
#include <algorithm>
#include <array>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace fnx::ds41 {

struct PoolPhaseSnapshot {
    using Stage = std::array<unsigned long long, tier::S_N>;
    std::vector<Stage> stage;
    uint64_t epoch;
    cpu::MbService::TraceCursor cpu;
};

template <typename ReadStage, typename ReadService>
PoolPhaseSnapshot pool_phase_snapshot(size_t stages, uint64_t epoch, ReadStage read_stage, ReadService read_service) {
    PoolPhaseSnapshot snapshot{std::vector<PoolPhaseSnapshot::Stage>(stages), epoch, {}};
    for (size_t i = 0; i < stages; ++i) read_stage(i, snapshot.stage[i]);
    snapshot.cpu = read_service();
    return snapshot;
}

inline void write_pool_phase(std::ostream& o, const char* phase, const PoolPhaseSnapshot& a, const PoolPhaseSnapshot& b) {
    if (a.stage.size() != b.stage.size()) throw std::runtime_error("ds41 phase timing: Engine stage count changed");
    const auto& before = a.cpu;
    const auto& after = b.cpu;
    const auto& x = before.stats;
    const auto& y = after.stats;
    o << "ds41_phase_cpu_v1 phase=" << phase << " scope=service_epoch epoch_begin=" << a.epoch << " epoch_end=" << b.epoch;
    if (a.epoch != b.epoch) {
        o << " status=epoch_changed";
    } else if (after.end < before.end || y.requests < x.requests || y.aborted < x.aborted ||
               y.entries < x.entries || y.rows < x.rows || y.busy_us < x.busy_us) {
        o << " status=counter_overflow";
    } else {
        const auto omitted = std::max(before.end, after.oldest) - before.end;
        const auto retained = after.end - before.end - omitted;
        const char* retention = omitted ? "overwritten" : (retained ? "complete" : "zero");
        o << " status=ok capacity=" << after.capacity << " begin=" << before.end << " end=" << after.end
          << " retained=" << retained << " omitted=" << omitted << " retention=" << retention
          << " answered=" << y.requests - x.requests << " aborted=" << y.aborted - x.aborted
          << " cold_entries=" << y.entries - x.entries << " expert_rows=" << y.rows - x.rows
          << " mailbox_us=" << y.busy_us - x.busy_us;
    }
    o << " queue_us=unavailable\n";

    // S_LAST_ERR is a gauge. All earlier fields are monotonically accumulated by the stage lead.
    for (size_t i = 0; i < b.stage.size(); ++i) {
        const auto& prev = a.stage[i];
        const auto& cur = b.stage[i];
        bool wrapped = false;
        for (int s = 0; s < tier::S_LAST_ERR; ++s) wrapped |= cur[s] < prev[s];
        o << "ds41_phase_gpu_v1 phase=" << phase << " scope=engine stage=" << i;
        if (wrapped) {
            o << " status=counter_overflow\n";
            continue;
        }
        const auto count = [&](tier::Stat s) { return cur[s] - prev[s]; };
        o << " status=ok calls=" << count(tier::S_CALLS) << " published=" << count(tier::S_PUBLISHED)
          << " picks=" << count(tier::S_PICKS) << " cold_picks=" << count(tier::S_COLD)
          << " cold_entries=" << count(tier::S_ENTRIES) << " pending=" << count(tier::S_WAITS)
          << " poll_ns=" << count(tier::S_WAIT_NS) << '\n';
    }
}

}  // namespace fnx::ds41
