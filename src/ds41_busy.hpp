// FNX_DS41_BUSY=1: what each stage's cards and the CPU pool did with the time. More streams only add to the total where something stood still:
// this says what, and for what it waited. Host arithmetic; engine_stages.cu brings the times.
#pragma once

#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace fnx::ds41 {

using Spans = std::vector<std::pair<double, double>>;   // from, to: ms of the host's clock

// in order, apart from each other, and inside [from, to]
inline Spans merged(Spans v, double from, double to) {
    for (auto& [a, b] : v) a = std::max(a, from), b = std::min(b, to);
    v.erase(std::remove_if(v.begin(), v.end(), [](const auto& s) { return !(s.first < s.second); }), v.end());
    std::sort(v.begin(), v.end());
    Spans out;
    for (const auto& s : v)
        if (!out.empty() && s.first <= out.back().second) out.back().second = std::max(out.back().second, s.second);
        else out.push_back(s);
    return out;
}
inline Spans both(Spans a, const Spans& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
// a without b, both merged
inline Spans without(const Spans& a, const Spans& b) {
    Spans out;
    size_t j = 0;
    for (auto [from, to] : a) {
        while (j < b.size() && b[j].second <= from) ++j;
        for (size_t i = j; i < b.size() && b[i].first < to; ++i) {
            if (b[i].first > from) out.push_back({from, b[i].first});
            from = std::max(from, b[i].second);
        }
        if (from < to) out.push_back({from, to});
    }
    return out;
}
inline double length(const Spans& v) {
    double ms = 0;
    for (const auto& [a, b] : v) ms += b - a;
    return ms;
}

struct BusyLog {
    struct Stage {
        Spans windows, reads;    // its cards have layers of a window, of a prompt read in bulk
        Spans works;             // inside reads: when they had something to compute, not only the CPU's part or experts from RAM to wait for
        double window_wait = 0;  // ms its cards say they waited for the CPU inside windows (where a read on a track of its own may have computed meanwhile)
    };
    Stage stage[2];
    Spans drafts;                // DSpark's pass
    int draft_stage = 0;         // on one card of this stage
    double pool_ms = 0;          // the CPU pool computed

    struct Share {
        double compute = 0, cpu = 0, draft = 0, other = 0, still = 0;   // of the time, adding up to 1
        double both = 0;                                                // of it, too: a read on a track of its own computed while a window was there
    };
    Share share(int s, double from, double to) const {
        const auto& me = stage[s];
        const auto& they = stage[1 - s];
        const auto windows = merged(me.windows, from, to), reads = without(merged(me.reads, from, to), windows);
        const auto waits = without(reads, merged(me.works, from, to));
        const auto mine = merged(both(windows, reads), from, to);
        const auto drafting = s == draft_stage ? without(merged(drafts, from, to), mine) : Spans{};
        const auto had = merged(both(mine, drafting), from, to);
        const auto other = without(merged(both(they.windows, they.reads), from, to), had);
        const double all = to - from;
        Share r;
        if (all <= 0) return r;
        // A read on a track of its own computes while a window waits. When the window's cards waited is not known, only for how long: as if evenly through its time.
        const double passes = length(windows), beside = passes > 0 ? 1 - length(without(windows, merged(me.works, from, to))) / passes : 0;
        r.cpu = (std::min(me.window_wait, passes) * (1 - beside) + length(waits)) / all, r.both = passes * beside / all;
        r.compute = length(mine) / all - r.cpu;
        r.draft = length(drafting) / all, r.other = length(other) / all;
        r.still = 1 - length(had) / all - r.other;
        return r;
    }
    std::string text(double from, double to) const {
        std::string out;
        char t[200];
        double both[2];
        for (int s = 0; s < 2; ++s) {
            const auto r = share(s, from, to);
            both[s] = r.both;
            std::snprintf(t, sizeof t, "stage %d compute %.0f%% wait-cpu %.0f%% draft %.0f%% wait-other-stage %.0f%% idle %.0f%%; ", s, r.compute * 100, r.cpu * 100, r.draft * 100, r.other * 100, r.still * 100);
            out += t;
        }
        // a window's pass through each stage: longer beside other work than alone means that work slows it
        const auto pass = [&](int s) { double ms = 0; for (const auto& [a, b] : stage[s].windows) ms += b - a; return stage[s].windows.empty() ? 0. : ms / double(stage[s].windows.size()); };
        std::snprintf(t, sizeof t, "cpu pool busy %.0f%% of %.0f ms; windows %zu, a pass %.1f and %.1f ms", to > from ? pool_ms / (to - from) * 100 : 0., to - from, stage[0].windows.size(), pass(0), pass(1));
        out += t;
        if (both[0] + both[1] >= .0005) {   // (.05%: what the read's own launches may lie over a window's edge)
            std::snprintf(t, sizeof t, "; a read computed beside windows %.1f%% and %.1f%%", both[0] * 100, both[1] * 100);
            out += t;
        }
        return out;
    }
};

}  // namespace fnx::ds41
