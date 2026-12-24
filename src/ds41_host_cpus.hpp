// FNX_DS41_HOST_CPUS=17,35,53,71: where those threads of the process run that the CPU pool has not pinned: the launches, the Engram readers,
// what a bulk read starts, the driver's own. The pool takes 17 cores of each socket and leaves the last one to them (docs/ds41-speed.md);
// unconfined they wander over all of them, and one that lands on a worker's core or beside it slows the part every window waits for.
#pragma once

#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx::ds41 {

// "17,35" or "17,53-55": two CPUs at least (a thread on one alone counts as pinned)
inline cpu_set_t cpu_list(const std::string& s) {
    const auto bad = [&] { return std::runtime_error("FNX_DS41_HOST_CPUS: a list of two CPUs or more, like 17,35 or 53-55, not '" + s + "'"); };
    cpu_set_t set;
    CPU_ZERO(&set);
    for (size_t at = 0; at <= s.size();) {
        const size_t end = std::min(s.find(',', at), s.size());
        const std::string part = s.substr(at, end - at);
        const size_t dash = part.find('-');
        const std::string a = part.substr(0, dash), b = dash == std::string::npos ? a : part.substr(dash + 1);
        for (const auto* n : {&a, &b})
            if (n->empty() || n->size() > 4 || n->find_first_not_of("0123456789") != std::string::npos) throw bad();
        const int from = std::stoi(a), to = std::stoi(b);
        if (from > to || to >= CPU_SETSIZE) throw bad();
        for (int c = from; c <= to; ++c) CPU_SET(c, &set);
        at = end + 1;
    }
    if (CPU_COUNT(&set) < 2) throw bad();
    return set;
}

// Every thread of this process that may run on more than one CPU, to those of `set`. How many there were. (Threads they start inherit it.)
inline int confine_threads(const cpu_set_t& set) {
    int n = 0;
    for (const auto& t : std::filesystem::directory_iterator("/proc/self/task")) {
        const pid_t tid = std::atoi(t.path().filename().c_str());
        cpu_set_t now;
        CPU_ZERO(&now);
        if (sched_getaffinity(tid, sizeof now, &now) != 0 || CPU_COUNT(&now) < 2) continue;   // gone meanwhile, or pinned
        if (sched_setaffinity(tid, sizeof set, &set) == 0) ++n;
    }
    return n;
}

// As an Engine is made, once the pool has its CPUs. Unset again (the lab compares Engines on one load): back to where they were.
inline void host_cpus() {
    static bool confined = false;
    static cpu_set_t before;
    const char* v = std::getenv("FNX_DS41_HOST_CPUS");
    const bool want = v && *v;
    if (!want && !confined) return;
    if (!confined && sched_getaffinity(0, sizeof before, &before) != 0) throw std::runtime_error("FNX_DS41_HOST_CPUS: sched_getaffinity");
    const int n = confine_threads(want ? cpu_list(v) : before);
    confined = want;
    std::fprintf(stderr, "ds41 host threads: %d of them on CPUs %s\n", n, want ? v : "as before");
}

}  // namespace fnx::ds41
