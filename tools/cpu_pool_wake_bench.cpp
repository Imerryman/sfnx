// What a sleeping pool costs: run()'s time for a small batch with the workers awake, and after they slept for a while. The
// difference is the wake-up. Run it with the box to itself.
//   bin/cpu_pool_wake_bench [threads a part] [node,node]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "../src/cpu_mx_ref.hpp"
#include "../src/cpu_pool.hpp"

using namespace fnx::cpu;

int main(int argc, char** argv) {
    const auto now_us = [] { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const Topology topo = topology();
    std::vector<int> nodes = argc > 2 ? parse_cpulist(argv[2]) : std::vector<int>{topo.nodes[0], topo.nodes.back()};
    ExpertShape s;
    s.k_in = 5120, s.ff = 2304, s.n_out = 5120, s.nexp = 384;
    const int slots = 24;   // 450 MB: past the L3
    NumaArena A(s, nodes, {slots});
    {
        std::vector<uint8_t> g((size_t) s.ff * s.row_bytes_in(), 0x35), d((size_t) s.n_out * s.row_bytes_ff(), 0x35);
        for (size_t i = 0; i < g.size(); i += 17) g[i] = 120;
        for (size_t i = 0; i < d.size(); i += 17) d[i] = 120;
        for (int k = 0; k < slots; ++k) A.fill(0, k, g.data(), g.data(), d.data());
    }
    std::vector<uint8_t> xq((size_t) s.kb() * 36);
    std::vector<float> x((size_t) s.k_in, 0.5f), out((size_t) A.parts() * s.n_out);
    ref::q81_row(x.data(), s.k_in, xq.data());
    PoolOpts po;
    po.threads = argc > 1 ? std::atoi(argv[1]) : 0;
    po.spin_us = 1000;
    po.caller_cpu = topo.node_cores(nodes[0])[0].cpus[0];
    CpuPool pool(A, po);
    pin_self(po.caller_cpu);
    std::printf("%d + ... threads a part, %d parts, fan %s\n", pool.threads(0), pool.parts(),
#ifdef FNX_WAKE_FAN
                std::to_string(FNX_WAKE_FAN).c_str()
#else
                "as built"
#endif
    );
    int at = 0;
    const auto call = [&] {
        MbEnt e{};
        e.expert = 0, e.n = 1, e.w[0] = 1.0f;
        const int slot = at++ % slots;
        Batch b;
        b.nrows = 1, b.xq = xq.data(), b.xq_row = xq.size(), b.ent = &e, b.slot = &slot, b.nent = 1, b.lim = 10.0f, b.out_stride = (size_t) s.n_out;
        for (int p = 0; p < A.parts(); ++p) b.out[p] = out.data() + (size_t) p * s.n_out;
        const double t0 = now_us();
        pool.run(b);
        return now_us() - t0;
    };
    const auto say = [](const char* what, std::vector<double> t) {
        std::sort(t.begin(), t.end());
        std::printf("%-28s p10 %7.1f  p50 %7.1f  p90 %7.1f us\n", what, t[t.size() / 10], t[t.size() / 2], t[t.size() * 9 / 10]);
    };
    for (int k = 0; k < 500; ++k) call();
    std::vector<double> awake;
    for (int k = 0; k < 300; ++k) awake.push_back(call());
    say("awake", awake);
    for (int gap_ms : {3, 30, 200}) {   // (the deeper the core sleeps, the longer it takes)
        std::vector<double> first, second;
        for (int k = 0; k < (gap_ms == 200 ? 30 : 100); ++k) {
            std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
            const double t0 = now_us();   // (the caller's own core awake again, as a polling service's is)
            while (now_us() - t0 < 200.0) {}
            first.push_back(call());
            second.push_back(call());
        }
        char what[64];
        std::snprintf(what, sizeof what, "asleep, idle for %d ms", gap_ms);
        say(what, first);
        say("  the call after it", second);
    }
}
