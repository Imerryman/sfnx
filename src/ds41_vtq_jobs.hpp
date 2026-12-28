#pragma once

#include "big_job.hpp"

#include <algorithm>
#include <vector>

namespace fnx::ds41 {

struct VtqExpertRun {
    int expert, first, jobs, rows;
};

// Put long expert runs first, leaving pick addresses and reduction order intact.
inline std::vector<VtqExpertRun> order_vtq_jobs(std::vector<BigJob>& gu, std::vector<BigJob>& dn) {
    std::vector<VtqExpertRun> runs;
    for (int i = 0; i < int(gu.size()); ++i) {
        const auto& job = gu[i];
        if (runs.empty() || runs.back().expert != job.w) runs.push_back({job.w, i, 0, 0});
        ++runs.back().jobs;
        runs.back().rows += job.n;
    }
    std::stable_sort(runs.begin(), runs.end(), [](const auto& a, const auto& b) { return a.rows > b.rows; });
    std::vector<BigJob> gate, down;
    gate.reserve(gu.size());
    down.reserve(dn.size());
    for (auto& run : runs) {
        const int from = run.first;
        run.first = int(gate.size());
        gate.insert(gate.end(), gu.begin() + from, gu.begin() + from + run.jobs);
        down.insert(down.end(), dn.begin() + from, dn.begin() + from + run.jobs);
    }
    gu.swap(gate);
    dn.swap(down);
    return runs;
}

}  // namespace fnx::ds41
