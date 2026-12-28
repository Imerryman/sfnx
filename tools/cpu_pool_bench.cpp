// The CPU expert pool's speed (src/cpu_pool.hpp): a call's time and an expert's at 1, 2, 4, 8 and 16 rows an expert,
// for DeepSeek's shape (5120 -> 2304 -> 5120, SwiGLU) and Nano's (768 -> 4096 -> 768, relu^2), on an arena of experts
// large enough that each call's weights come from RAM; then calibrate() (what WP6's placement reads) and the mailbox's
// round trip (FakeDevice publishing, MbService answering). It loads every socket's memory bandwidth and spins every
// core it is given: run it only with the box to itself (a test window: remote.sh --kind bench), never beside prod.
//   bin/cpu_pool_bench [--shape ds41|nano|both] [--rows 1,2,4,8,16] [--experts 1,2,4,6,8] [--slots N] [--nodes 0,1]
//                      [--threads N] [--reps N] [--spin-us N] [--gu-split N] [--dn-rows N] [--pf N] [--no-calib]
//                      [--no-mailbox] [--pack8] [--small-pages] [--warm US] [--chunk ROWS --experts N [--each R] [--mix 0,2]]
//   bin/cpu_pool_bench --kinds all|vtq_t2p5|GU/DN,...  [--rows 1,2,4,8] [--experts 4] [--slots N] [--nodes 0,1] [--reps N]
//                      [--threads 17,34] [--gu-split 0,4] [--dn-rows 0,80] [--pf 512,1024]   (or --chunk ROWS and its settings)
//   --vtq-opt plain|pairs|prefetch|blocks|all: experimental VTQ kernel settings
//   --nodes: the arena's parts (default: every node this process may take memory from and run on)
//   --pack8: eight rows' blocks together, as DeepSeek's frozen experts are kept (FNX_DS41_CPU_PACK8)
//   --chunk ROWS: a bulk read's calls (FNX_DS41_BULK_ROWS) and nothing else: N experts whose rows, R each on the mean, a few with many and
//     most with few, are spread over ROWS; --pf and --mix take lists here, --threads too
//   --slots 2 or so: the weights stay in L3, against RAM's time at the default
//   --kinds: DeepSeek's matrix formats (iq2_xxs/iq3_xxs, all for UD-Q2_K_XL's pairs, vtq_t2p5 for all three matrices).
//     Reports ms an expert by its rows with weights out of RAM, with MXFP4 first and last. Settings take lists.
//   --warm US: each call's experts guessed right US microseconds before it (CpuPool::warm)
//   --small-pages: the arena on 4 KiB pages, for what those experts lose that found no huge ones as a model was loaded
//   --threads: threads a part (default: one a physical core; part 0's count includes the calling thread)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../src/cpu_mailbox.hpp"
#include "../src/cpu_mx_ref.hpp"
#include "../src/cpu_pool.hpp"
#include "../src/iq_units.hpp"
#include "../src/numa_arena.hpp"

using namespace fnx::cpu;
namespace iq = fnx::iq;

namespace {

double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<int> int_list(const std::string& s) {
    std::vector<int> v;
    size_t a = 0;
    while (a <= s.size()) {
        const size_t b = s.find(',', a);
        const std::string t = s.substr(a, b == std::string::npos ? std::string::npos : b - a);
        if (t.empty() || t.find_first_not_of("0123456789") != std::string::npos) throw std::runtime_error("not a list of numbers: '" + s + "'");
        v.push_back(std::atoi(t.c_str()));
        if (b == std::string::npos) break;
        a = b + 1;
    }
    return v;
}

struct Args {
    std::string shape = "both", vtq_opt = "plain";
    VtqPoolOpts vtq;
    std::vector<int> rows = {1, 2, 4, 8, 16}, experts = {1, 2, 4, 6, 8}, nodes;
    std::vector<int> pfs = {512}, mixes = {0}, threads_of = {0}, gu_splits = {0}, dn_rows_of = {0};
    int slots = 0, threads = 0, reps = 40, spin_us = 20000, gu_split = 0, dn_rows = 0, pf = 512, chunk = 0, each = 5;
    bool calib = true, mailbox = true, pack8 = false, small_pages = false;
    int warm = 0;
    std::vector<LayerKinds> kinds;
    bool some_rows = false, some_experts = false;   // asked for
};

std::vector<LayerKinds> kind_list(const std::string& s) {
    using K = iq::Kind;
    if (s == "all") return {{K::IQ2_XS, K::MXFP4}, {K::IQ2_XXS, K::IQ2_XXS}, {K::IQ2_XXS, K::IQ3_XXS}, {K::IQ2_S, K::MXFP4}, {K::IQ2_S, K::IQ3_S}, {K::IQ3_XXS, K::IQ3_S}, {K::IQ3_XXS, K::IQ3_XXS}};
    const auto one = [&](std::string t) {
        for (char& c : t) c = (char) std::toupper((unsigned char) c);
        for (int k = 0; k < iq::KINDS; ++k)
            if (t == iq::name((K) k)) return (K) k;
        throw std::runtime_error("--kinds: '" + t + "' is no kind of matrix");
    };
    std::vector<LayerKinds> v;
    for (size_t a = 0; a <= s.size();) {
        const size_t b = std::min(s.find(',', a), s.size()), m = s.find('/', a);
        const std::string name = s.substr(a, b - a);
        if (name == "vtq_t2p5" || name == "VTQ_T2P5") v.push_back({K::MXFP4, K::MXFP4, true});
        else {
            if (m == std::string::npos || m >= b) throw std::runtime_error("--kinds: use VTQ_T2P5 or gate/up kind / down kind (got '" + name + "')");
            v.push_back({one(s.substr(a, m - a)), one(s.substr(m + 1, b - m - 1))});
        }
        a = b + 1;
    }
    return v;
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(k + " needs a value");
            return argv[++i];
        };
        auto num = [&]() {
            const std::string v = val();
            if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos) throw std::runtime_error(k + ": '" + v + "' is not a number");
            return std::atoi(v.c_str());
        };
        if (k == "--shape") a.shape = val();
        else if (k == "--rows") a.rows = int_list(val()), a.some_rows = true;
        else if (k == "--experts") a.experts = int_list(val()), a.some_experts = true;
        else if (k == "--kinds") a.kinds = kind_list(val());
        else if (k == "--vtq-opt") {
            a.vtq_opt = val();
            const auto& v = a.vtq_opt;
            if (v != "plain" && v != "pairs" && v != "prefetch" && v != "blocks" && v != "all")
                throw std::runtime_error("--vtq-opt requires plain, pairs, prefetch, blocks or all");
            a.vtq = {v == "pairs" || v == "all", v == "prefetch" || v == "all", v == "blocks" || v == "all"};
        }
        else if (k == "--nodes") a.nodes = int_list(val());
        else if (k == "--slots") a.slots = num();
        else if (k == "--threads") a.threads_of = int_list(val()), a.threads = a.threads_of[0];
        else if (k == "--mix") a.mixes = int_list(val());
        else if (k == "--chunk") a.chunk = num();
        else if (k == "--each") a.each = num();
        else if (k == "--reps") a.reps = num();
        else if (k == "--spin-us") a.spin_us = num();
        else if (k == "--gu-split") a.gu_splits = int_list(val()), a.gu_split = a.gu_splits[0];
        else if (k == "--dn-rows") a.dn_rows_of = int_list(val()), a.dn_rows = a.dn_rows_of[0];
        else if (k == "--pf") a.pfs = int_list(val()), a.pf = a.pfs[0];
        else if (k == "--no-calib") a.calib = false;
        else if (k == "--no-mailbox") a.mailbox = false;
        else if (k == "--pack8") a.pack8 = true;
        else if (k == "--small-pages") a.small_pages = true;
        else if (k == "--warm") a.warm = num();
        else throw std::runtime_error("unknown argument " + k + " (usage at the top of tools/cpu_pool_bench.cpp)");
    }
    if (a.shape != "ds41" && a.shape != "nano" && a.shape != "both") throw std::runtime_error("--shape ds41, nano or both");
    if (a.reps < 3) throw std::runtime_error("--reps: at least 3");
    for (int r : a.rows)
        if (r < 1 || r > MB_ENT_ROWS) throw std::runtime_error("--rows: 1 .. 16");
    for (int e : a.experts)
        if (e < 1) throw std::runtime_error("--experts: at least 1");
    return a;
}

void rand_bytes(std::vector<uint8_t>& v, size_t blocks, uint32_t& st) {
    v.resize(blocks * 17);
    for (size_t b = 0; b < blocks; ++b) {
        uint8_t* p = v.data() + b * 17;
        for (int j = 0; j < 17; ++j) {
            st = st * 1664525u + 1013904223u;
            p[j] = (uint8_t) (st >> 24);
        }
        p[0] = (uint8_t) (118 + (p[0] % 6));   // scales like a trained expert's
    }
}

void bench_chunk(const NumaArena& A, const ExpertShape& s, float lim, const Args& a, int slots);
double expert_bytes(const NumaArena& A) {   // an expert's of layer 0
    double bytes = 0;
    for (int p = 0; p < A.parts(); ++p)
        for (int m = NumaArena::GATE; m <= NumaArena::DBLK; ++m)
            if (A.has(m)) bytes += (double) (A.units(p, 0, m) * A.unit_bytes(0, m));
    return bytes;
}

// An expert's time by its matrices' kinds: calls of so many experts, each with the same number of rows, from slots so many that no weight is still
// in a cache when its slot comes round again. MXFP4 first and last: how far apart these two are is what the box's noise can be blamed for.
void bench_kinds(const ExpertShape& s, float lim, const Args& a, const std::vector<int>& nodes) {
    const std::vector<int> rows = a.some_rows ? a.rows : std::vector<int>{1, 2, 4, 8}, experts = a.some_experts ? a.experts : std::vector<int>{4};
    const int emax = *std::max_element(experts.begin(), experts.end());
    std::vector<LayerKinds> list(1);
    list.insert(list.end(), a.kinds.begin(), a.kinds.end());
    list.push_back({});
    const Topology topo = topology();
    const size_t qr = (size_t) s.kb() * 36;
    std::vector<uint8_t> xq(MB_ROWS * qr);
    uint32_t st = 99;
    const auto random = [&] { return st = st * 1664525u + 1013904223u, st >> 8; };
    std::vector<float> x((size_t) s.k_in);
    for (int t = 0; t < MB_ROWS; ++t) {
        for (float& v : x) v = ((float) random() / 16777216.0f - 0.5f) * 4.0f;
        ref::q81_row(x.data(), s.k_in, xq.data() + (size_t) t * qr);
    }
    const auto matrix = [&](const LayerKinds& kinds, iq::Kind k, int r, int cols) {
        std::vector<uint8_t> m;
        if (kinds.vtq()) {
            m.resize(size_t(r) * fnx::vtq::row_bytes(cols));
            for (uint8_t& v : m) v = uint8_t(random());
            for (size_t at = 0; at < m.size(); at += fnx::vtq::BLOCK_BYTES) {
                const uint16_t d = uint16_t(0x2400 + random() % 0x800);
                std::memcpy(m.data() + at, &d, sizeof(d));
            }
            return m;
        }
        if (k == iq::Kind::MXFP4) return rand_bytes(m, (size_t) r * cols / 32, st), m;
        m.resize((size_t) r * cols / iq::BLOCK * iq::block_bytes(k));
        for (uint8_t& v : m) v = (uint8_t) random();
        for (size_t b = 0; b < m.size(); b += (size_t) iq::block_bytes(k)) {   // d's that keep h where a trained expert's is
            const uint16_t d = (uint16_t) ((k == iq::Kind::IQ3_S ? 0x0400 : 0x0c00) + random() % 0x800);
            std::memcpy(&m[b], &d, 2);
        }
        return m;
    };
    std::vector<PoolOpts> arms;   // every setting with every other
    for (int threads : a.threads_of)
        for (int split : a.gu_splits)
            for (int dn : a.dn_rows_of)
                for (int pf : a.pfs) {
                    PoolOpts po;
                    po.threads = threads, po.spin_us = a.spin_us, po.gu_split = split, po.dn_rows = dn, po.pf = pf, po.mix = a.mixes[0];
                    po.vtq = a.vtq;
                    arms.push_back(po);
                }
    std::vector<double> first;   // MXFP4's, the first time: [arm, experts, rows]
    if (!a.chunk) std::printf("ms an expert, median, the tenth best of a hundred, and the median against MXFP4's of the same settings\n%-18s %5s %5s | %7s %5s %7s %5s | %7s",
                "gate, up / down", "MB", "slots", "threads", "split", "dn rows", "pf", "experts");
    for (int r : rows)
        if (!a.chunk) std::printf(" | %10s %-6s", "rows", std::to_string(r).c_str());
    std::printf("\n");
    for (size_t li = 0; li < list.size(); ++li) {
        const LayerKinds& k = list[li];
        const std::string name = k.vtq() ? "VTQ_T2P5" : std::string(iq::name(k.gu)) + " / " + iq::name(k.dn);
        const double matrix_bytes = k.slot(0, s.nb(), s.k_in, s.n_out).bytes;
        const int slots = a.slots ? a.slots : std::max((a.chunk ? 1 : 4) * emax, (int) std::ceil(0.9e9 / matrix_bytes));   // (a chunk's call reads far more than the caches hold)
        AllocOpts o;
        o.pack8 = true;
        if (a.small_pages) o.hugetlb = o.thp = false;
        NumaArena A(s, nodes, {slots}, o, {k});
        const double bytes = expert_bytes(A);
        A.fill(0, 0, matrix(k, k.gu, s.ff, s.k_in).data(), matrix(k, k.gu, s.ff, s.k_in).data(), matrix(k, k.dn, s.n_out, s.ff).data());
        std::vector<std::thread> th;   // the other slots: the same expert again, each part's from its own node
        for (int p = 0; p < A.parts(); ++p)
            th.emplace_back([&, p] {
                pin_self(topo.node_cores(A.node(p))[0].cpus[0]);
                for (int m = NumaArena::GATE; m <= NumaArena::DBLK; ++m)
                    for (int b = 0; b < A.units(p, 0, m); ++b)
                        for (int sl = 1; sl < slots; ++sl) std::memcpy(A.unit(p, 0, m, b, sl), A.unit(p, 0, m, b, 0), A.unit_bytes(0, m));
            });
        for (auto& t : th) t.join();
        if (a.chunk) {
            std::printf("\n== %s, %.2f MB an expert, %d slots", name.c_str(), bytes / 1e6, slots);
            bench_chunk(A, s, lim, a, slots);
            continue;
        }
        size_t at = 0;
        for (const PoolOpts& arm : arms) {
            std::vector<std::vector<double>> got;   // [experts, rows]: ms an expert, p50 and p10
            rusage before{}, after{};
            std::thread([&] {   // (a thread of its own: the pool takes its CPUs from those its maker may use)
                PoolOpts po = arm;
                po.caller_cpu = topo.node_cores(A.node(0))[0].cpus[0];
                CpuPool pool(A, po);
                pin_self(po.caller_cpu);
                std::vector<float> out((size_t) A.parts() * MB_ROWS * s.n_out);
                std::vector<MbEnt> ent((size_t) emax);
                std::vector<int> slot((size_t) emax);
                size_t rot = 0;
                const auto call = [&](int r, int ne) {
                    for (int i = 0; i < ne; ++i) {
                        MbEnt& e = ent[(size_t) i];
                        e.expert = i, e.n = r;
                        for (int t = 0; t < r; ++t) e.row[t] = (uint8_t) t, e.w[t] = 0.25f;
                        slot[(size_t) i] = (int) (rot++ % (size_t) slots);
                    }
                    Batch b;
                    b.nrows = r, b.xq = xq.data(), b.xq_row = qr, b.ent = ent.data(), b.slot = slot.data(), b.nent = ne, b.lim = lim, b.out_stride = (size_t) s.n_out;
                    for (int p = 0; p < A.parts(); ++p) b.out[p] = out.data() + (size_t) p * MB_ROWS * s.n_out;
                    const double t0 = now_us();
                    pool.run(b);
                    return (now_us() - t0) / 1e3 / ne;
                };
                for (const double t0 = now_us(); now_us() - t0 < 100000.0;) call(1, emax);   // the clocks ramped, the pages warm
                if (getrusage(RUSAGE_SELF, &before) != 0) throw std::runtime_error("getrusage before timing");
                for (int ne : experts)
                    for (int r : rows) {
                        std::vector<double> t;
                        for (int i = 0; i < a.reps; ++i) t.push_back(call(r, ne));
                        std::sort(t.begin(), t.end());
                        got.push_back({t[t.size() / 2], t[t.size() / 10]});
                    }
                if (getrusage(RUSAGE_SELF, &after) != 0) throw std::runtime_error("getrusage after timing");
            }).join();
            for (size_t e = 0; e < experts.size(); ++e) {
                std::printf("%-18s %5.2f %5d | %7d %5d %7d %5d | %7d", name.c_str(), bytes / 1e6, slots, arm.threads, arm.gu_split,
                            arm.dn_rows, arm.pf, experts[e]);
                for (size_t r = 0; r < rows.size(); ++r, ++at) {
                    const auto& g = got[e * rows.size() + r];
                    if (li == 0) first.push_back(g[0]);
                    std::printf(" | %5.3f %5.3f %5.2f", g[0], g[1], g[0] / first[at]);
                }
                std::printf("\n");
            }
            std::printf("  timing page faults: %ld minor, %ld major (all pool threads)\n",
                        after.ru_minflt - before.ru_minflt, after.ru_majflt - before.ru_majflt);
            std::fflush(stdout);
        }
    }
}

// A bulk read's calls: the rows of each expert spread over a chunk's, batch by batch as bulk_cpu() makes them.
void bench_chunk(const NumaArena& A, const ExpertShape& s, float lim, const Args& a, int slots) {
    const size_t qr = (size_t) s.kb() * 36, rows = (size_t) a.chunk;
    const int nb = (a.chunk + MB_ROWS - 1) / MB_ROWS;
    const Topology topo = topology();
    std::vector<uint8_t> xq(rows * qr);
    {
        std::vector<float> x((size_t) s.k_in);
        uint32_t st = 99;
        for (size_t t = 0; t < rows; ++t) {
            for (float& v : x) st = st * 1664525u + 1013904223u, v = ((float) (st >> 8) / 16777216.0f - 0.5f) * 4.0f;
            ref::q81_row(x.data(), s.k_in, xq.data() + t * qr);
        }
    }
    std::vector<std::vector<float>> out((size_t) A.parts());   // each part's on its own node, as the engine's are
    for (int p = 0; p < A.parts(); ++p)
        std::thread([&, p] {
            pin_self(topo.node_cores(A.node(p))[0].cpus[0]);
            out[(size_t) p].assign(rows * s.n_out, 0.0f);
        }).join();
    const double per_expert = expert_bytes(A);
    for (int ne : a.experts) {
        // each expert's rows: 1 + an exponential's whole part, the same every time
        uint32_t st = 4242;
        const auto uniform = [&] { return st = st * 1664525u + 1013904223u, ((double) (st >> 8) + 0.5) / 16777216.0; };
        std::vector<std::vector<int>> of((size_t) ne);
        long all = 0;
        for (auto& e : of) {
            const int n = std::min(48, 1 + (int) (-std::log(uniform()) * (a.each - 0.5)));
            while ((int) e.size() < n) {
                const int r = (int) (uniform() * a.chunk);
                if (std::find(e.begin(), e.end(), r) == e.end()) e.push_back(r);
            }
            std::sort(e.begin(), e.end());
            all += n;
        }
        std::vector<MbEnt> ent;
        std::vector<int> first{0}, expert;
        for (int m = 0; m < nb; ++m) {
            for (int e = 0; e < ne; ++e) {
                MbEnt t{};
                t.expert = e;
                for (int r : of[(size_t) e])
                    if (r / MB_ROWS == m) t.row[t.n] = (uint8_t) (r % MB_ROWS), t.w[t.n++] = 0.25f;
                if (t.n) ent.push_back(t), expert.push_back(e);
            }
            first.push_back((int) ent.size());
        }
        std::printf("\n%d experts, %ld rows of theirs among %d (%.1f each)\n%8s %6s %5s %10s %10s %10s %10s %10s\n", ne, all, a.chunk, (double) all / ne, "threads", "pf", "mix", "call p50", "p10",
                    "an expert", "GB/s", "T prod/s");
        for (int threads : a.threads_of)
            for (int pf : a.pfs)
                for (int mix : a.mixes) {
                    PoolOpts po;
                    po.threads = threads, po.spin_us = a.spin_us, po.gu_split = a.gu_split, po.dn_rows = a.dn_rows, po.pf = pf, po.mix = mix;
                    po.vtq = a.vtq;
                    po.max_batches = nb, po.max_rows = std::max((int) all, MB_ROWS * 16), po.max_ent = std::max(ne, MB_ROWS * 16);
                    po.caller_cpu = topo.node_cores(A.node(0))[0].cpus[0];
                    std::vector<double> t;
                    std::thread([&] {   // (a thread of its own: the pool takes its CPUs from those its maker may use)
                        CpuPool pool(A, po);
                        pin_self(po.caller_cpu);
                        std::vector<int> slot(ent.size());
                        std::vector<Batch> bs((size_t) nb);
                        std::vector<uint32_t> masks((size_t) nb);
                        size_t rot = 0;
                        for (int k = 0; k < a.reps + 3; ++k, rot += (size_t) ne) {
                            for (size_t i = 0; i < ent.size(); ++i) slot[i] = (int) ((rot + (size_t) expert[i]) % (size_t) slots);
                            for (int m = 0; m < nb; ++m) {
                                Batch& b = bs[(size_t) m];
                                const size_t at = (size_t) m * MB_ROWS, e0 = (size_t) first[(size_t) m];
                                b.layer = 0, b.nrows = std::min(MB_ROWS, a.chunk - (int) at), b.xq = xq.data() + at * qr, b.xq_row = qr, b.lim = lim, b.out_stride = (size_t) s.n_out;
                                b.ent = ent.data() + e0, b.slot = slot.data() + e0, b.nent = first[(size_t) m + 1] - (int) e0;
                                for (int p = 0; p < A.parts(); ++p) b.out[p] = out[(size_t) p].data() + at * (size_t) s.n_out;
                            }
                            const double t0 = now_us();
                            pool.run(bs.data(), nb, masks.data());
                            if (k >= 3) t.push_back(now_us() - t0);
                        }
                    }).join();
                    std::sort(t.begin(), t.end());
                    const double p50 = t[t.size() / 2];
                    std::printf("%8d %6d %5d %8.2fms %8.2fms %8.1fus %10.1f %10.2f\n", threads, pf, mix, p50 / 1e3, t[t.size() / 10] / 1e3, p50 / ne, per_expert * ne / p50 / 1e3,
                                3.0 * s.k_in * s.ff * (double) all / p50 / 1e6);
                    std::fflush(stdout);
                }
    }
}

void bench_shape(const char* name, const ExpertShape& s, float lim, const Args& a, const std::vector<int>& nodes) {
    const int emax = *std::max_element(a.experts.begin(), a.experts.end());
    const double per_expert = (double) ((s.gated ? 2 : 1) * (size_t) s.ff * s.row_bytes_in() + (size_t) s.n_out * s.row_bytes_ff());
    // slots: the largest call's experts many times over, and well past every socket's L3 (46 MB here)
    const int slots = a.slots ? a.slots : std::max(4 * emax, (int) std::ceil(1.5e9 / per_expert));
    std::printf("\n== %s: %.1f MB an expert, %d cold slots (%.2f GB), parts on nodes", name, per_expert / 1e6, slots, slots * per_expert / 1e9);
    for (int n : nodes) std::printf(" %d", n);
    std::printf("\n");
    AllocOpts packed;
    packed.pack8 = a.pack8;
    if (a.small_pages) packed.hugetlb = packed.thp = false;
    NumaArena A(s, nodes, {slots}, packed);
    {
        uint32_t st = 7;
        std::vector<uint8_t> g, u, d;
        if (s.gated) rand_bytes(g, (size_t) s.ff * s.kb(), st);
        rand_bytes(u, (size_t) s.ff * s.kb(), st);
        rand_bytes(d, (size_t) s.n_out * s.nb(), st);
        const double t0 = now_us();
        for (int sl = 0; sl < slots; ++sl) A.fill(0, sl, s.gated ? g.data() : nullptr, u.data(), d.data());
        for (int sl = 0; sl < slots && sl < s.nexp; ++sl) A.set_slot(0, sl, sl);
        std::printf("filled in %.2f s\n%s", (now_us() - t0) / 1e6, A.describe().c_str());
    }
    for (int p = 0; p < A.parts(); ++p) {
        const Placement pl = A.placement(p);
        std::printf("part %d pages: %s, %s, %zu MiB on huge pages\n", p, pl.checked ? pl.detail.c_str() : "not checked", pl.method.c_str(), pl.huge_bytes >> 20);
    }
    if (a.chunk) return bench_chunk(A, s, lim, a, slots);
    const Topology topo = topology();
    PoolOpts po;
    po.threads = a.threads;
    po.spin_us = a.spin_us;
    po.gu_split = a.gu_split;
    po.dn_rows = a.dn_rows;
    po.pf = a.pf;
    po.caller_cpu = topo.node_cores(A.node(0))[0].cpus[0];
    CpuPool pool(A, po);   // (before this thread is pinned: the pool takes its workers' CPUs from the ones its caller may use)
    pin_self(po.caller_cpu);
    std::printf("%s", pool.describe().c_str());
    // a fixed input: MB_ROWS q8_1 rows
    const size_t qr = (size_t) s.kb() * 36;
    std::vector<uint8_t> xq(MB_ROWS * qr);
    std::vector<float> x((size_t) s.k_in);
    uint32_t st = 99;
    for (int t = 0; t < MB_ROWS; ++t) {
        for (float& v : x) {
            st = st * 1664525u + 1013904223u;
            v = ((float) (st >> 8) / 16777216.0f - 0.5f) * 4.0f;
        }
        ref::q81_row(x.data(), s.k_in, xq.data() + (size_t) t * qr);
    }
    std::vector<float> out((size_t) A.parts() * MB_ROWS * s.n_out);
    std::vector<MbEnt> ent((size_t) emax);
    std::vector<int> slot((size_t) emax);
    size_t rot = 0;
    auto call = [&](int rows, int ne) {
        for (int i = 0; i < ne; ++i) {
            MbEnt& e = ent[(size_t) i];
            e.expert = i;
            e.n = rows;
            for (int k = 0; k < rows; ++k) {
                e.row[k] = (uint8_t) k;
                e.w[k] = 1.0f / (float) ne;
            }
            slot[(size_t) i] = (int) (rot++ % (size_t) slots);
        }
        Batch b;
        b.layer = 0;
        b.nrows = rows;
        b.xq = xq.data();
        b.xq_row = qr;
        b.ent = ent.data();
        b.slot = slot.data();
        b.nent = ne;
        b.lim = lim;
        for (int p = 0; p < A.parts(); ++p) b.out[p] = out.data() + (size_t) p * MB_ROWS * s.n_out;
        b.out_stride = (size_t) s.n_out;
        if (a.warm) {
            pool.warm(0, slot.data(), ne);
            for (const double w0 = now_us(); now_us() - w0 < a.warm;) {}
        }
        const double t0 = now_us();
        pool.run(b);
        return now_us() - t0;
    };
    for (const double t0 = now_us(); now_us() - t0 < 300000.0;) call(1, emax);   // the clocks ramped, the pages warm
    std::printf("%5s %7s %10s %10s %10s %12s %8s\n", "rows", "experts", "call p50", "call p10", "call p90", "expert p50", "GB/s");
    for (int r : a.rows)
        for (int ne : a.experts) {
            std::vector<double> t;
            for (int k = 0; k < a.reps; ++k) t.push_back(call(r, ne));
            std::sort(t.begin(), t.end());
            const double p50 = t[t.size() / 2], p10 = t[t.size() / 10], p90 = t[t.size() * 9 / 10];
            std::printf("%5d %7d %8.1fus %8.1fus %8.1fus %10.1fus %8.1f\n", r, ne, p50, p10, p90, p50 / ne, per_expert * ne / (p50 * 1e-6) / 1e9);
        }
    if (a.calib) {
        CalibOpts co;
        co.rows = a.rows;
        co.experts = a.experts;
        co.reps = std::max(5, a.reps / 4);
        const Calib c = calibrate(pool, 0, lim, co);
        std::printf("calibration: %s", c.report().c_str());
    }
    if (a.mailbox) {
        // the round trip a card sees: publish (1 expert, 1 row), the service's poll, the pool, the answer
        MbLayout L;
        L.k_in = s.k_in;
        L.n_out = s.n_out;
        L.parts = A.parts();
        L.max_ent = 64;
        L.slots = 8;
        void* mem = std::aligned_alloc(64, (L.bytes() + 63) / 64 * 64);
        if (!mem) throw std::runtime_error("aligned_alloc");
        std::memset(mem, 0, (L.bytes() + 63) / 64 * 64);
        // the fake device spins on its answers as the service spins on requests: this thread moves off the service's
        // CPU (where the two would take turns at the scheduler's pace) to that core's SMT sibling, which no worker
        // takes unless --threads asks for more threads than the part has cores; with no sibling, any other CPU
        const Core& c0 = topo.node_cores(A.node(0))[0];
        if (c0.cpus.size() > 1) {
            pin_self(c0.cpus[1]);
        } else {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            for (const auto& nc : topo.cores)
                for (const Core& c : nc)
                    for (int cpu : c.cpus)
                        if (cpu != po.caller_cpu) CPU_SET(cpu, &cs);
            pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
        }
        {
            SvcOpts so;
            so.cpu = po.caller_cpu;
            so.lim = {lim};
            MbService svc(pool, {{mem, L}}, so);
            const FakeDevice dev{L, mem};
            for (int r : {1, 4})
                for (int ne : {1, 4}) {
                    std::vector<double> t;
                    for (int k = 0; k < a.reps + 10; ++k) {
                        const uint32_t seq = 64 + (uint32_t) (rot % 1000000);
                        const int held = std::min(slots, s.nexp);   // experts 0 .. held - 1 have slots
                        const int first = (int) (rot % (size_t) (held - ne + 1));
                        rot += (size_t) ne;
                        for (int i = 0; i < ne; ++i) {
                            MbEnt& e = ent[(size_t) i];
                            e.expert = first + i;
                            e.n = r;
                            for (int q = 0; q < r; ++q) {
                                e.row[q] = (uint8_t) q;
                                e.w[q] = 0.25f;
                            }
                        }
                        const double t0 = now_us();
                        dev.publish(seq, 0, r, xq.data(), ent.data(), ne);
                        const FakeDevice::Wait w = dev.wait(seq, 2000000000ull, now_ns);
                        const double us = now_us() - t0;
                        if (w != FakeDevice::DONE) throw std::runtime_error("mailbox round trip: no answer for seq " + std::to_string(seq));
                        if (k >= 10) t.push_back(us);
                    }
                    std::sort(t.begin(), t.end());
                    std::printf("mailbox round trip, %d row(s) x %d expert(s): p50 %.1f us, p10 %.1f us, p90 %.1f us\n", r, ne, t[t.size() / 2],
                                t[t.size() / 10], t[t.size() * 9 / 10]);
                }
        }
        std::free(mem);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args a = parse(argc, argv);
        const Topology topo = topology();
        std::vector<int> nodes = a.nodes;
        if (nodes.empty())
            for (int n : topo.nodes)
                if (topo.mem_ok(n)) nodes.push_back(n);
        if (nodes.empty()) throw std::runtime_error("no node to put the arena on");
        ExpertShape ds;
        ds.k_in = 5120;
        ds.ff = 2304;
        ds.n_out = 5120;
        ds.nexp = 384;
        ds.gated = true;
        ds.act = Act::SWIGLU;
        ExpertShape nano;
        nano.k_in = 768;
        nano.ff = 4096;
        nano.n_out = 768;
        nano.nexp = 512;
        nano.gated = false;
        nano.act = Act::RELU2;
        if (std::any_of(a.kinds.begin(), a.kinds.end(), [](const LayerKinds& k) { return k.vtq(); }))
            std::printf("VTQ options: %s\n", a.vtq_opt.c_str());
        else if (a.vtq_opt != "plain") throw std::runtime_error("--vtq-opt requires --kinds vtq_t2p5");
        if (!a.kinds.empty()) return bench_kinds(ds, 10.0f, a, nodes), 0;
        if (a.shape != "nano") bench_shape("DeepSeek 5120-2304-5120 MXFP4", ds, 10.0f, a, nodes);
        if (a.shape != "ds41") bench_shape("Nano 768-4096-768 MXFP4", nano, 16.0f, a, nodes);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "cpu_pool_bench: %s\n", e.what());
        return 1;
    }
    return 0;
}
