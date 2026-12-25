// ds41_copy_bench [SLOTS [EXPERTS [REPS]]]: does it matter how a cold expert lies in RAM when it is copied to a stage's four cards? Without a model.
//   now:  a card's share of an expert is three times 18 units of 87,040 bytes, each as far from the next as a layer has slots (three pitched copies, BulkStage::upload)
//   run:  the same 54 units one behind the other (one copy)
// The same bytes out of the same page-locked memory on the same nodes: experts 0 to 35 of the FF blocks on node 0 for a stage's first two cards, the others on node 1. Order now, run, run, now; by the first four
// cards, the other four, and all at once; each with the RAM idle and with 16 threads a node reading it all the time, as the CPU pool does while copies are under way.
#include "../src/numa_arena.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

using namespace fnx;
namespace {
constexpr size_t UNIT = 87040;
constexpr int BLOCKS = 18, PART_BLOCKS = 36, GROUP = 4;   // a card's FF blocks, a node's, experts a buffer
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "ds41_copy_bench: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
double ms_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
struct Card {
    int dev = 0, node = 0, half = 0;   // half: of its node's 36 blocks
    cudaStream_t up = nullptr;
    char* raw[3] = {};
};
}   // namespace
int main(int argc, char** argv) {
    const int slots = argc > 1 ? std::atoi(argv[1]) : 170, experts = argc > 2 ? std::atoi(argv[2]) : 48, reps = argc > 3 ? std::atoi(argv[3]) : 12;
    int seen = 0;
    ck(cudaGetDeviceCount(&seen), "cards");
    if (seen < 4 || slots < 8 || experts < GROUP || reps < 1) return std::fprintf(stderr, "ds41_copy_bench: four cards or eight, 8 slots, 4 experts\n"), 2;
    const int stages = seen >= 8 ? 2 : 1;
    const size_t bytes = size_t(3) * PART_BLOCKS * size_t(slots) * UNIT;
    std::vector<cpu::NodeMem> ram;
    for (int node = 0; node < 2; ++node) {
        cpu::AllocOpts o;
        o.bind = true;
        ram.push_back(cpu::node_alloc(bytes, node, o));
        ck(cudaHostRegister(ram.back().p, ram.back().bytes, cudaHostRegisterPortable), "page-locked");
    }
    std::vector<Card> cards;
    for (int d = 0; d < 4 * stages; ++d) {
        Card c;
        c.dev = d, c.node = d % 4 / 2, c.half = d % 2;
        ck(cudaSetDevice(d), "card"), ck(cudaStreamCreateWithFlags(&c.up, cudaStreamNonBlocking), "stream");
        for (auto& r : c.raw) ck(cudaMalloc(&r, size_t(GROUP) * 3 * BLOCKS * UNIT), "buffer");
        cards.push_back(c);
    }
    std::mt19937 g(1);
    double launch = 0;
    const auto once = [&](bool run, int first, int last) {   // `experts` of them to each of these cards; ms
        std::vector<int> which;
        for (int i = 0; i < experts; ++i) which.push_back(int(g() % unsigned(slots)));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < experts; i += GROUP)
            for (int k = first; k < last; ++k) {
                auto& c = cards[size_t(k)];
                ck(cudaSetDevice(c.dev), "card");
                const char* const from = static_cast<const char*>(ram[size_t(c.node)].p);
                for (int e = 0; e < GROUP && i + e < experts; ++e) {
                    const size_t slot = size_t(which[size_t(i + e)]);
                    char* const to = c.raw[size_t(i / GROUP) % 3] + size_t(e) * 3 * BLOCKS * UNIT;
                    if (run) {
                        ck(cudaMemcpyAsync(to, from + (slot * 3 * PART_BLOCKS + size_t(c.half) * 3 * BLOCKS) * UNIT, 3 * BLOCKS * UNIT, cudaMemcpyHostToDevice, c.up), "run");
                        continue;
                    }
                    for (int m = 0; m < 3; ++m)
                        ck(cudaMemcpy2DAsync(to + size_t(m) * BLOCKS * UNIT, UNIT, from + ((size_t(m) * PART_BLOCKS + size_t(c.half) * BLOCKS) * size_t(slots) + slot) * UNIT, size_t(slots) * UNIT, UNIT, BLOCKS,
                                             cudaMemcpyHostToDevice, c.up), "now");
                }
            }
        launch = ms_since(t0);
        for (int k = first; k < last; ++k) ck(cudaSetDevice(cards[size_t(k)].dev), "card"), ck(cudaStreamSynchronize(cards[size_t(k)].up), "copies");
        return ms_since(t0);
    };
    const auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2; };
    std::printf("ds41_copy_bench: %d slots a layer, %d experts at a time, %.1f MB of each to a card, %d times each\n", slots, experts, 3 * BLOCKS * UNIT / 1e6, 2 * reps);
    for (const bool busy : {false, true}) {
        std::atomic<bool> stop{false};
        std::atomic<unsigned long long> sum{0};
        std::vector<std::thread> readers;
        const auto topo = cpu::topology();
        if (busy)
            for (int node = 0; node < 2; ++node)
                for (int t = 0; t < 16; ++t)
                    readers.emplace_back([&, node, t] {
                        const auto& cores = topo.node_cores(node);
                        cpu::pin_self(cores[size_t(t) % cores.size()].cpus.at(0));
                        const auto* p = static_cast<const unsigned long long*>(ram[size_t(node)].p);
                        const size_t n = bytes / 8, from = n / 16 * size_t(t), to = from + n / 16;
                        unsigned long long s = 0;
                        while (!stop)
                            for (size_t i = from; i < to && !(i % 65536 == 0 && stop); i += 8) s += p[i];
                        sum += s;
                    });
        for (const auto& [name, first, last] : {std::tuple{"the first four cards", 0, 4}, {"the other four", 4, 8}, {"all eight", 0, 8}}) {
            if (last > int(cards.size())) continue;
            std::vector<double> ms[2], cpu[2];
            for (int k = 0; k < 2; ++k) once(k, first, last);   // (the first touch of each)
            for (int r = 0; r < reps; ++r)
                for (const int run : {0, 1, 1, 0}) ms[run].push_back(once(run, first, last)), cpu[run].push_back(launch);
            const double a = median(ms[0]), b = median(ms[1]);
            std::printf("RAM %s, %-20s now %7.2f ms (%.0f us an expert, %.1f GB/s a card, launched in %.2f)  one run %7.2f ms (%.0f us, launched in %.2f): %+.1f%%\n", busy ? "busy" : "idle", name, a, a * 1e3 / experts,
                        double(experts) * 3 * BLOCKS * UNIT / a / 1e6, median(cpu[0]), b, b * 1e3 / experts, median(cpu[1]), 100 * (b / a - 1));
            std::fflush(stdout);
        }
        stop = true;
        for (auto& t : readers) t.join();
    }
    for (auto& m : ram) cudaHostUnregister(m.p), cpu::node_free(m);
    return 0;
}
