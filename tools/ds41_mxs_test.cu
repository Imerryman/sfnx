// The two-plane expert kernels (experts_split, src/ds41_mxs.cuh) against experts_gu / experts_down, one card, no model
// file: every g and u, every h and scale, every down row bit for bit, on the slice widths of the six- and eight-card
// plans and DSpark's whole experts, at the row counts of decode and prompt windows; the planes turned back give the
// file's bytes; and the experts and the shared one with their sums by halves (FNX_DS41_SUM_HALVES) against the old ones. Then the ways' speed on experts that do
// not fit L2 (printed, not checked), the shared expert's as an engine runs it: beside the experts on a side stream, or with them.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/ds41_kernels.hpp"
#include "../src/ds41_tries.hpp"

namespace {
using namespace fnx::ds41;
void cu(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t n_) : n(n_) { cu(cudaMalloc(&p, n * sizeof(T))); cu(cudaMemset(p, 0xff, n * sizeof(T))); cu(cudaStreamSynchronize(nullptr)); }
    // (waits: a copy from pageable memory returns once it is staged, and the kernels run on a stream of their own)
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { cu(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); cu(cudaDeviceSynchronize()); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    std::vector<T> get() const { std::vector<T> v(n); cu(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
struct Rng {
    unsigned s = 0x9e3779b9u;
    unsigned next() { return s = s * 1664525u + 1013904223u; }
    int below(int n) { return int((unsigned long long) (next() >> 4) * n >> 28); }
    float uni(float a, float b) { return a + (b - a) * float(next() >> 8) / 16777216.f; }
};
struct Q81 { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q81) == 36);
constexpr int KB = N / 32;
constexpr float LIM = 10.f;
int checks = 0, fails = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) ++fails, std::printf("  FAIL %s\n", what.c_str());
}
template <class T> bool same(const std::vector<T>& a, const std::vector<T>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)); }

// n experts' slices of one matrix, 17-byte blocks and their two planes
struct Slab {
    size_t blocks;   // an expert's
    Dev<uint8_t> file, planes;
    std::unique_ptr<Dev<const char*>> ep_file, ep_planes;
    Slab(int n, size_t blocks_, Rng& g) : blocks(blocks_), file(size_t(n) * blocks_ * 17), planes(size_t(n) * ((blocks_ * 17 + 255) / 256 * 256)) {
        std::vector<uint8_t> h(file.n);
        for (size_t b = 0; b < h.size(); b += 17) {
            h[b] = uint8_t(118 + g.below(6));
            for (int i = 0; i < 16; i += 4) { const unsigned r = g.next() ^ g.next() >> 13; std::memcpy(&h[b + 1 + i], &r, 4); }
        }
        cu(cudaMemcpy(file.p, h.data(), h.size(), cudaMemcpyHostToDevice));
        const size_t step = (blocks * 17 + 255) / 256 * 256;
        std::vector<const char*> a, b;
        for (int e = 0; e < n; ++e) {
            a.push_back((const char*) file.p + e * blocks * 17);
            b.push_back((const char*) planes.p + e * step);
            mx_split_planes(a.back(), (void*) b.back(), blocks, 0);
        }
        cu(cudaDeviceSynchronize());
        Dev<uint8_t> back(blocks * 17);
        for (int e : {0, n - 1}) {
            mx_join_planes(b[e], back.p, blocks, 0);
            cu(cudaDeviceSynchronize());
            check(!std::memcmp(back.get().data(), &h[e * blocks * 17], blocks * 17), "planes of expert " + std::to_string(e) + " turned back");
        }
        ep_file = std::make_unique<Dev<const char*>>(a), ep_planes = std::make_unique<Dev<const char*>>(b);
    }
};

struct Picks {
    std::vector<fnx::Job> jobs;
    std::vector<float> w;
    int distinct = 0;
};
// T rows of 6 distinct experts of n, a few of them hot; a job an expert and 16 of its rows, as the router makes them
Picks picks(int T, int n, int hot, Rng& g) {
    Picks p;
    std::map<int, std::vector<std::pair<int, int>>> by;
    std::vector<int> order;
    for (int t = 0; t < T; ++t) {
        std::vector<int> row;
        while ((int) row.size() < TOPK) {
            const int e = hot && g.below(3) == 0 ? g.below(hot) : g.below(n);
            if (std::find(row.begin(), row.end(), e) != row.end()) continue;
            if (!by.count(e)) order.push_back(e);
            by[e].push_back({t, t * TOPK + (int) row.size()});
            row.push_back(e);
        }
    }
    for (int i = 0; i < T * TOPK; ++i) p.w.push_back(g.uni(.05f, .6f));
    p.distinct = (int) order.size();
    for (int e : order)
        for (size_t at = 0; at < by[e].size(); at += JOB_ROWS) {
            fnx::Job j{};
            j.w = e;
            j.n = (int) std::min<size_t>(JOB_ROWS, by[e].size() - at);
            for (int s = 0; s < j.n; ++s) j.y[s] = by[e][at + s].first, j.out[s] = by[e][at + s].second;
            p.jobs.push_back(j);
        }
    return p;
}

template <class F> double graph_us(cudaStream_t st, int reps, F body) {
    cudaGraph_t g;
    cudaGraphExec_t x;
    cu(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    body();
    cu(cudaStreamEndCapture(st, &g));
    cu(cudaGraphInstantiate(&x, g, 0));
    cu(cudaGraphLaunch(x, st));
    cudaEvent_t a, b;
    cu(cudaEventCreate(&a));
    cu(cudaEventCreate(&b));
    cu(cudaEventRecord(a, st));
    for (int i = 0; i < reps; ++i) cu(cudaGraphLaunch(x, st));
    cu(cudaEventRecord(b, st));
    cu(cudaEventSynchronize(b));
    float ms;
    cu(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a), cudaEventDestroy(b), cudaGraphExecDestroy(x), cudaGraphDestroy(g);
    return 1000. * ms / reps;
}
// What comes before a launch in a window: megabytes of other weights, so that nothing of its own lies in the L2 (6 MB)
constexpr size_t OTHER = size_t(14) << 20;
__global__ void k_other(const int4* p, size_t n, int* out) {
    int4 a{0, 0, 0, 0};
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) { const int4 v = __ldg(p + i); a.x ^= v.x, a.y ^= v.y, a.z ^= v.z, a.w ^= v.w; }
    if ((a.x ^ a.y ^ a.z ^ a.w) == 0x7fffffff) *out = 1;
}
// us of body behind those reads
template <class F> double behind_us(cudaStream_t st, int4* other, F body) {
    const auto read = [&] { k_other<<<160, 256, 0, st>>>(other, OTHER / 16 - 1, reinterpret_cast<int*>(other + OTHER / 16 - 1)); };
    return (graph_us(st, 6, [&] { for (int i = 0; i < 8; ++i) read(), body(); }) - graph_us(st, 6, [&] { for (int i = 0; i < 8; ++i) read(); })) / 8;
}

void run(int ffs, Rng& g, cudaStream_t st) {
    const int nb = ffs / 32, n = ffs == FF ? 24 : 48;
    Slab gu(n, size_t(2) * ffs * KB, g), dn(n, size_t(N) * nb, g);
    // the shared expert: Q8_0 in the split layout
    const auto q8 = [&](size_t values, std::vector<int8_t>& q, std::vector<uint16_t>& d) {
        q.resize(values), d.resize(values / 32);
        for (auto& v : q) v = int8_t(g.below(255) - 127);
        for (auto& v : d) v = uint16_t(0x1400 + g.below(0x800));
    };
    std::vector<int8_t> q1, q2;
    std::vector<uint16_t> d1, d2;
    q8(size_t(2) * ffs * N, q1, d1), q8(size_t(N) * ffs, q2, d2);
    const Dev<int8_t> SGQ(q1), SDQ(q2);
    const Dev<uint16_t> SGD(d1), SDD(d2);
    cudaStream_t side;
    cudaEvent_t fork, join;
    cu(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking)), cu(cudaEventCreate(&fork)), cu(cudaEventCreate(&join));
    const Dev<const char*> NONE(std::vector<const char*>(size_t(n), nullptr));   // every expert cold: a launch whose blocks have no work
    for (int T : {1, 2, 3, 4, 5, 6, 8, 11, 12, 16, 32}) {
        for (int hot : {0, 7}) {
            const Picks p = picks(T, n, hot, g);
            const int cap = route_jobs_cap(T), np = T * TOPK;
            std::vector<float> x(size_t(T) * N);
            for (float& v : x) v = g.uni(-1, 1) * g.uni(0, 3);
            for (int i = 0; i < 64; ++i) x[size_t(g.below(T)) * N + i] = 0.f;   // zero blocks too
            std::vector<fnx::Job> jobs(size_t(cap), fnx::Job{});
            std::copy(p.jobs.begin(), p.jobs.end(), jobs.begin());
            Dev<float> X(x), W(p.w), D(size_t(T) * KB), GU(size_t(np) * 2 * ffs), GU2(GU.n), P(size_t(np) * N), P2(P.n);
            Dev<Q81> XQ(size_t(T) * KB), HQ(size_t(np) * nb), HQ2(HQ.n);
            Dev<int8_t> Q(size_t(T) * N);
            Dev<fnx::Job> J(jobs);
            Dev<int> NJ(std::vector<int>{(int) p.jobs.size()});
            quantize_rows(X.p, N, N, XQ.p, Q.p, D.p, T, st);
            auto old = [&] {
                experts_gu({nullptr, 0, gu.ep_file->p}, ffs, J.p, NJ.p, cap, XQ.p, W.p, LIM, GU.p, HQ.p, T, st);
                experts_down({nullptr, 0, dn.ep_file->p}, ffs, J.p, NJ.p, cap, HQ.p, P.p, N, T, st);
            };
            auto split = [&] {
                experts_split({nullptr, 0, gu.ep_planes->p}, {nullptr, 0, dn.ep_planes->p}, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU2.p, HQ2.p, P2.p, N, T, st);
            };
            old(), split();
            Dev<float> SG(size_t(T) * 2 * ffs), SO(size_t(T) * N), OUT(SO.n);
            Dev<Q81> SH(size_t(T) * nb);
            Dev<unsigned> MASK(std::vector<unsigned>(size_t(T), 63u));
            const fnx::Q8S sgu{SGQ.p, SGD.p, nullptr}, sdn{SDQ.p, SDD.p, nullptr};
            auto shared = [&](cudaStream_t on) { shared_expert(sgu, sdn, ffs, XQ.p, LIM, SG.p, SH.p, SO.p, N, T, on); };
            shared(st);
            // and the experts with their sums by halves (FNX_DS41_SUM_HALVES)
            Dev<float> GU4(GU.n), P4(P.n), SG3(SG.n), SO3(SO.n);
            Dev<Q81> HQ4(HQ.n), SH3(SH.n);
            auto halves = [&] {
                shared_expert(sgu, sdn, ffs, XQ.p, LIM, SG3.p, SH3.p, SO3.p, N, T, st, true);
                experts_split({nullptr, 0, gu.ep_planes->p}, {nullptr, 0, dn.ep_planes->p}, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU4.p, HQ4.p, P4.p, N, T, st, true);
            };
            halves();
            // and the shared one over x's split rows (FNX_DS41_SHARED_PLANES)
            Dev<float> SG5(SG.n), SO5(SO.n);
            Dev<Q81> SH5(SH.n);
            auto shared5 = [&] { shared_expert(sgu, sdn, ffs, XQ.p, LIM, SG5.p, SH5.p, SO5.p, N, T, st, true, Q.p, D.p); };
            shared5();
            // both with weights that leave the L2 first (FNX_DS41_WEIGHTS_ONCE)
            Dev<float> GU6(GU.n), P6(P.n), SG6(SG.n), SO6(SO.n);
            Dev<Q81> HQ6(HQ.n), SH6(SH.n);
            experts_split({nullptr, 0, gu.ep_planes->p}, {nullptr, 0, dn.ep_planes->p}, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU6.p, HQ6.p, P6.p, N, T, st, true, true);
            shared_expert(sgu, sdn, ffs, XQ.p, LIM, SG6.p, SH6.p, SO6.p, N, T, st, true, Q.p, D.p, true);
            // and gate, up and h in one launch (FNX_DS41_H_INSIDE), which leaves g and u's place alone
            Dev<float> GU7(GU.n), P7(P.n);
            Dev<Q81> HQ7(HQ.n);
            experts_split({nullptr, 0, gu.ep_planes->p}, {nullptr, 0, dn.ep_planes->p}, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU7.p, HQ7.p, P7.p, N, T, st, true, true, true);
            // that launch adding up only the rows that a job has (FNX_DS41_LIVE_SUMS), the down product with a lone row's h in registers (FNX_DS41_DOWN_REGS), and both
            std::vector<std::unique_ptr<Dev<float>>> P8;
            std::vector<std::unique_ptr<Dev<Q81>>> HQ8;
            for (const unsigned t : {unsigned(TRY_LIVE_SUMS), unsigned(TRY_DOWN_REGS), unsigned(TRY_LIVE_SUMS | TRY_DOWN_REGS)}) {
                P8.push_back(std::make_unique<Dev<float>>(P.n)), HQ8.push_back(std::make_unique<Dev<Q81>>(HQ.n));
                set_tries(t);
                experts_split({nullptr, 0, gu.ep_planes->p}, {nullptr, 0, dn.ep_planes->p}, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU7.p, HQ8.back()->p, P8.back()->p, N, T, st, true, true, true);
                set_tries(0);
            }
            cu(cudaStreamSynchronize(st));
            const std::string tag = "ffs " + std::to_string(ffs) + " T=" + std::to_string(T) + (hot ? " hot" : "");
            const auto h = HQ.get();
            std::vector<int8_t> h2(HQ2.n * 36);
            cu(cudaMemcpy(h2.data(), HQ2.p, h2.size(), cudaMemcpyDeviceToHost));
            bool hs = true;
            for (int i = 0; i < np && hs; ++i)
                for (int b = 0; b < nb && hs; ++b) {
                    float d;
                    std::memcpy(&d, &h2[size_t(np) * ffs + (size_t(i) * nb + b) * 4], 4);
                    hs = !std::memcmp(h[size_t(i) * nb + b].qs, &h2[size_t(i) * ffs + b * 32], 32) && d == __half2float(h[size_t(i) * nb + b].ds.x);
                }
            check(same(GU.get(), GU2.get()), tag + ": g and u");
            check(hs, tag + ": h");
            check(same(P.get(), P2.get()), tag + ": down");
            check(same(GU.get(), GU4.get()) && same(P.get(), P4.get()) && same(SO.get(), SO3.get()), tag + ": the experts and the shared one, sums by halves");
            check(same(SG.get(), SG5.get()) && same(SO.get(), SO5.get()), tag + ": the shared expert over split rows");
            check(same(GU.get(), GU6.get()) && same(P.get(), P6.get()) && same(SG.get(), SG6.get()) && same(SO.get(), SO6.get()), tag + ": weights read once");
            const auto h6 = HQ6.get(), h7 = HQ7.get();   // (compared as bytes: a block's two parts lie apart, and nobody writes the end)
            check(!std::memcmp(h6.data(), h7.data(), h6.size() * sizeof(Q81)) && same(P.get(), P7.get()), tag + ": gate, up and h in one launch");
            for (size_t i = 0; i < P8.size(); ++i) {
                const auto h8 = HQ8[i]->get();
                check(!std::memcmp(h6.data(), h8.data(), h6.size() * sizeof(Q81)) && same(P.get(), P8[i]->get()), tag + ": " + (i == 0 ? "only the sums that are there" : i == 1 ? "a lone row's h in registers" : "both of these"));
            }
            const auto g7 = GU7.get();
            check(std::all_of(g7.begin(), g7.end(), [](float v) { return std::isnan(v); }), tag + ": g and u's place left alone");
            if (!hot && T <= 8) {
                Dev<int4> O(OTHER / 16);
                cu(cudaMemset(O.p, 1, OTHER)), cu(cudaDeviceSynchronize());
                const auto routed = [&](bool once, bool inside = false) {
                    return behind_us(st, O.p, [&] { experts_split({nullptr, 0, gu.ep_planes->p}, {nullptr, 0, dn.ep_planes->p}, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU6.p, HQ6.p, P6.p, N, T, st, true, once, inside); });
                };
                const auto one = [&](bool planes, bool once) {
                    return behind_us(st, O.p, [&] { shared_expert(sgu, sdn, ffs, XQ.p, LIM, SG5.p, SH5.p, SO5.p, N, T, st, true, planes ? Q.p : nullptr, D.p, once); });
                };
                std::printf("  ffs %4d T=%-2d %3d experts, behind other reads: %.1f us, read once %.1f, h inside %.1f; the shared expert %.1f, over split rows %.1f, read once %.1f\n", ffs, T, p.distinct, routed(false), routed(true), routed(true, true), one(false, false),
                            one(true, false), one(true, true));
            }
            if (!hot && T >= 3 && T <= 12 && ffs < FF) {   // each of the two launches with the other's experts cold, without what two launches with no work take; off, on, on, off
                Dev<int4> O(OTHER / 16);
                cu(cudaMemset(O.p, 1, OTHER)), cu(cudaDeviceSynchronize());
                const auto us = [&](unsigned tries, bool up, bool down) {
                    set_tries(tries);
                    const double v = behind_us(st, O.p, [&] { experts_split({nullptr, 0, up ? gu.ep_planes->p : NONE.p}, {nullptr, 0, down ? dn.ep_planes->p : NONE.p}, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU6.p, HQ6.p, P6.p, N, T, st, true, true, true); });
                    set_tries(0);
                    return v;
                };
                const auto both = [&](unsigned t, bool up, bool down, double& was, double& is) {
                    const double a = us(0, up, down), b = us(t, up, down), c = us(t, up, down), d = us(0, up, down);
                    was = (a + d) / 2, is = (b + c) / 2;
                };
                double none, none8, up, up8, down, down8, all, all8;
                both(TRY_LIVE_SUMS | TRY_DOWN_REGS, false, false, none, none8), both(TRY_LIVE_SUMS, true, false, up, up8), both(TRY_DOWN_REGS, false, true, down, down8), both(TRY_LIVE_SUMS | TRY_DOWN_REGS, true, true, all, all8);
                int one = 0;
                for (const auto& j : p.jobs) one += j.n == 1;
                std::printf("  ffs %4d T=%-2d %3zu jobs, %3d of one row: gate, up and h %.1f us, only the sums that are there %.1f (%+.1f%%); down %.1f, a lone row's h in registers %.1f (%+.1f%%); all %.1f, both %.1f (%+.1f%%)\n", ffs, T, p.jobs.size(), one, up - none, up8 - none8,
                            100 * ((up8 - none8) / (up - none) - 1), down - none, down8 - none8, 100 * ((down8 - none8) / (down - none) - 1), all, all8, 100 * (all8 / all - 1));
            }
            if (!hot && (T == 1 || T == 5 || T == 6 || T == 16 || T == 32)) {
                const double a = graph_us(st, 40, old), b = graph_us(st, 40, split);
                const double bytes = double(p.distinct) * 3 * N * ffs / 32 * 17;
                std::printf("  ffs %4d T=%-2d %3d experts: blocks %7.1f us (%4.0f GB/s), planes %7.1f us (%4.0f GB/s), %.2fx\n", ffs, T, p.distinct, a,
                            bytes / a / 1e3, b, bytes / b / 1e3, a / b);
                const auto combine = [&](const float* part, const float* sh) { moe_combine(part, N, MASK.p, sh, N, OUT.p, N, T, st); };
                const double beside = graph_us(st, 40, [&] {
                    for (int l = 0; l < 4; ++l) {
                        cu(cudaEventRecord(fork, st)), cu(cudaStreamWaitEvent(side, fork, 0)), shared(side), cu(cudaEventRecord(join, side));
                        split(), cu(cudaStreamWaitEvent(st, join, 0)), combine(P2.p, SO.p);
                    }
                }) / 4;
                std::printf("            and the shared expert beside them, combined: %.1f us a layer; the experts alone %.1f, sums by halves %.1f\n", beside, b,
                            graph_us(st, 40, [&] { experts_split({nullptr, 0, gu.ep_planes->p}, {nullptr, 0, dn.ep_planes->p}, ffs, J.p, NJ.p, cap, np, Q.p, D.p, W.p, LIM, GU4.p, HQ4.p, P4.p, N, T, st, true); }));
            }
        }
    }
    cudaEventDestroy(fork), cudaEventDestroy(join), cudaStreamDestroy(side);
}
}  // namespace

int main() {
    try {
        cudaStream_t st;
        cu(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        Rng g;
        for (int ffs : {320, 384, 576, 608, 832, 928, 1152, FF}) run(ffs, g, st);
        cu(cudaStreamDestroy(st));
        std::printf("ds41_mxs_test: %d checks, %d failed\n", checks, fails);
        return fails ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ds41_mxs_test: %s\n", e.what());
        return 2;
    }
}
