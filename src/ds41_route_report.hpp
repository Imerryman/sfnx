// Read-only diagnostics for successful solo text admissions on a frozen DS41 pool.
#pragma once
#include "ds41_tier_admit.hpp"
#include "ds41_model.hpp"
#include "env.hpp"
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace fnx::ds41 {

inline bool solo_routes_option(bool pool) {
    const auto mode = env_int("FNX_DS41_SOLO_ROUTES", 0);
    if (mode == 0) return false;
    if (mode != 1 || !pool || tier_admit_option())
        throw std::runtime_error("FNX_DS41_SOLO_ROUTES=1 needs a frozen DS41 CPU pool");
    return true;
}

struct RouteSnapshot {
    struct Layer { uint64_t rows = 0, cold = 0, poll_ns = 0; };
    std::vector<Layer> layer;
    std::vector<unsigned> counts;
};

// The counters belong to the Model. Never clear them or treat a new Engine as a new origin.
template<class Read>
RouteSnapshot read_route_snapshot(const Plan& plan, size_t leads, Read read) {
    if (plan.stages.size() != leads) throw std::runtime_error("ds41 routes: stage count");
    int next = 0;
    for (const auto& stage : plan.stages) {
        if (stage.lo != next || stage.hi <= stage.lo || stage.hi > NL)
            throw std::runtime_error("ds41 routes: stage partition");
        next = stage.hi;
    }
    if (next != NL) throw std::runtime_error("ds41 routes: incomplete model");
    RouteSnapshot out;
    out.layer.resize(NL);
    out.counts.resize(NL*NEXP);
    for (size_t i = 0; i < leads; ++i) {
        const auto& stage = plan.stages[i];
        read(i, stage.lo, stage.hi - stage.lo, out.counts.data() + stage.lo*NEXP, out.layer.data() + stage.lo);
    }
    return out;
}

// Input rows include tentative target rows later rejected by verification.
// Only the plan bitmap is emitted. The actual lead-side cold counter provides
// an independent sum check per layer. No claim of actual DRAM traffic.
inline std::string solo_routes_report(const LoadPlan& p, long seq, int slot, int body,
                                      const RouteSnapshot& start, const RouteSnapshot& split,
                                      const RouteSnapshot& end) {
    static_assert(std::numeric_limits<unsigned>::digits == 32);
    for (const auto* sample : {&start, &split, &end})
        if (sample->layer.size() != NL || sample->counts.size() != NL*NEXP)
            throw std::runtime_error("ds41 routes: snapshot extent");
    if (p.resident.size() != NL || body < 0) throw std::runtime_error("ds41 routes: invalid report");
    std::ostringstream log;
    log.exceptions(std::ios::failbit | std::ios::badbit);
    auto interval = [&](const char* phase, const RouteSnapshot& a, const RouteSnapshot& b, bool prompt) {
        uint64_t expected = 0;
        for (int l = 0; l < NL; ++l) {
            const auto& first = a.layer[l];
            const auto& last = b.layer[l];
            if (p.resident[l].size() != NEXP || last.rows < first.rows || last.cold < first.cold ||
                last.poll_ns < first.poll_ns)
                throw std::runtime_error("ds41 routes: baseline or bitmap");
            const uint64_t rows = last.rows - first.rows;
            if (l == 0) expected = rows;
            if (rows != expected || (prompt && rows != uint64_t(body)) || rows > UINT32_MAX / TOPK)
                throw std::runtime_error("ds41 routes: inconsistent or unbounded row interval");
            log << "ds41_solo_routes_v1 seq=" << seq << " slot=" << slot << " phase=" << phase
                << " layer=" << l << " rows=" << rows << " cold=" << (last.cold-first.cold)
                << " poll_ns=" << (last.poll_ns-first.poll_ns) << " plan=";
            for (const char resident : p.resident[l]) {
                if (resident != 0 && resident != 1) throw std::runtime_error("ds41 routes: invalid resident bit");
                log << int(resident);
            }
            uint64_t total = 0, cold = 0;
            log << " counts=";
            for (int e = 0; e < NEXP; ++e) {
                const int i = l*NEXP + e;
                // A single 32-bit counter may wrap. The independent 64-bit
                // pick bound above makes the modular difference unambiguous.
                const unsigned delta = b.counts[i] - a.counts[i];
                if (delta > rows) throw std::runtime_error("ds41 routes: duplicate pick");
                total += delta;
                if (!p.resident[l][e]) cold += delta;
                if (e) log << ',';
                log << delta;
            }
            if (total != rows*TOPK || cold != last.cold-first.cold)
                throw std::runtime_error("ds41 routes: totals disagree");
            log << '\n';
        }
    };
    interval("prompt", start, split, true);
    interval("verify", split, end, false);
    return log.str();
}

}  // namespace fnx::ds41
