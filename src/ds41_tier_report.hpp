#pragma once

#include "cpu_pool.hpp"
#include "ds41_migration.hpp"
#include "tier_dev.hpp"
#include <algorithm>
#include <array>
#include <iomanip>
#include <sstream>
#include <vector>

namespace fnx::ds41 {

struct TickStats {
    uint64_t ticks = 0, skipped = 0, rows = 0, swaps = 0;
    double wall = 0;
    std::array<double, size_t(TickPart::count)> part{};
};
constexpr std::array<const char*, size_t(AdmissionPhase::count)> phase_names{"warmup", "prefill", "window", "prefix"};
using PhaseStats = std::array<TickStats, phase_names.size()>;

// Keep formatting and baseline publication together. The reader fills one lead card's counters or throws.
template <typename Tier, typename ReadStage>
std::string tier_report(Tier& t, bool delta, ReadStage read_stage) {
    const bool tracing = t.so.trace_calls != 0;
    constexpr size_t layer_stats = NL * tier::L_N;
    std::vector<std::array<unsigned long long, layer_stats + tier::S_N>> samples(t.stage.size());
    std::ostringstream o, gpu;
    o.exceptions(std::ios::badbit | std::ios::failbit);
    gpu.exceptions(std::ios::badbit | std::ios::failbit);
    o << "ds41 cpu tier swaps=" << (t.admission ? t.admission->finished : 0) << std::fixed << std::setprecision(3);
    for (size_t stage = 0; stage < t.stage.size(); ++stage) {
        const auto& s = t.stage[stage];
        if (!s.lead) continue;
        auto& v = samples[stage];
        read_stage(stage, v.data(), layer_stats + (tracing ? tier::S_N : 0));
        for (int l = 0; l < NL; ++l) {
            const auto at = l * tier::L_N;
            const auto rows = v[at + tier::L_CALLS] - (delta ? s.last[at + tier::L_CALLS] : 0);
            const auto cold = v[at + tier::L_COLD] - (delta ? s.last[at + tier::L_COLD] : 0);
            const auto ns = v[at + tier::L_WAIT_NS] - (delta ? s.last[at + tier::L_WAIT_NS] : 0);
            if (rows) o << " L" << l << " hit=" << (1. - double(cold) / (rows * TOPK)) * 100 << "% cpu_exposed_ms=" << ns / 1e6;
        }
        if (tracing) {
            const auto count = [&](tier::Stat stat) { return v[layer_stats + stat] - (delta ? s.last_gpu[stat] : 0); };
            gpu << "\nds41_cpu_pool_gpu_v1 stage=" << stage << " calls=" << count(tier::S_CALLS)
                << " cold_picks=" << count(tier::S_COLD) << " pending=" << count(tier::S_WAITS)
                << " poll_ns=" << count(tier::S_WAIT_NS);
        }
    }
    cpu::MbService::Trace trace{};
    const uint64_t begin = delta ? t.trace_begin : 0;
    if (tracing && t.service) trace = t.service->trace_since(begin);
    cpu::MbService::Stats service{};
    const auto ticks = t.ticks;
    if (t.timing) {
        if (t.service) {
            service = tracing ? trace.stats : t.service->stats();
            const auto previous = delta ? t.last_service : cpu::MbService::Stats{};
            o << " cpu_service{requests=" << service.requests - previous.requests
              << ",busy_ms=" << (service.busy_us - previous.busy_us) / 1e3 << '}';
        }
        for (size_t p = 0; p < ticks.size(); ++p) {
            const auto& now = ticks[p];
            const TickStats before = delta ? t.last_ticks[p] : TickStats{};
            const auto n = now.ticks - before.ticks, skipped = now.skipped - before.skipped;
            if (!n && !skipped) continue;
            const auto swaps = now.swaps - before.swaps;
            const double wall = now.wall - before.wall;
            const auto ms = [&](TickPart part) { return now.part[size_t(part)] - before.part[size_t(part)]; };
            const double sync = ms(TickPart::fence), read = ms(TickPart::heat_io), decide = ms(TickPart::policy);
            const double movement = ms(TickPart::gather) + ms(TickPart::d2h) + ms(TickPart::repack) +
                                    ms(TickPart::h2d) + ms(TickPart::writeback);
            const double publication = ms(TickPart::publish);
            o << " admission_" << phase_names[p] << "{ticks=" << n << ",skipped=" << skipped
              << ",rows=" << now.rows - before.rows << ",swaps=" << swaps << ",weight_bytes_each_way=" << swaps * EXPERT_BYTES
              << ",tick_ms=" << wall << ",sync_ms=" << sync << ",readback_ms=" << read << ",policy_ms=" << decide
              << ",move_ms=" << movement << ",alloc_gather_ms=" << ms(TickPart::gather) << ",d2h_ms=" << ms(TickPart::d2h)
              << ",repack_ms=" << ms(TickPart::repack) << ",h2d_ms=" << ms(TickPart::h2d) << ",ram_writeback_ms=" << ms(TickPart::writeback)
              << ",publish_ms=" << publication
              << ",other_ms=" << std::max(0.0, wall - sync - read - decide - movement - publication) << '}';
        }
    }
    if (tracing && t.service)
        o << '\n' << trace.report(t.trace_epoch, begin, delta ? t.last_trace : cpu::MbService::Stats{}) << gpu.str();

    // Construct the string before advancing any baseline. Report callers serialize access to this Engine.
    auto line = o.str();
    if (delta) {
        for (size_t stage = 0; stage < t.stage.size(); ++stage) {
            auto& s = t.stage[stage];
            if (!s.lead) continue;
            const auto& v = samples[stage];
            std::copy_n(v.begin(), layer_stats, s.last.begin());
            if (tracing) std::copy_n(v.begin() + layer_stats, tier::S_N, s.last_gpu.begin());
        }
        if (t.timing) {
            if (t.service) t.last_service = service;
            t.last_ticks = ticks;
        }
        if (tracing && t.service) {
            t.trace_begin = trace.end;
            t.last_trace = trace.stats;
        }
    }
    return line;
}

}  // namespace fnx::ds41
