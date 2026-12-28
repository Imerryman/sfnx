// One V100, no model file. Correctness before graph timings.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <functional>
#include <memory>
#include <tuple>
#include <mma.h>

#include "../src/ds41_bulk_kernels.hpp"
#include "../src/ds41_iq.hpp"
#include "ds41_vtq_test.hpp"

namespace fnx {
void vtq_dense_tiles(const __half*, int, int, const BigJob*, const int*, int, const __half*, float*, cudaStream_t);
}

namespace {
using namespace fnx::ds41;
using namespace vtq_test;
using fnx::BigJob;
using fnx::Job;
#include "../src/ds41_vtq.cuh"
#include "ds41_vtq_probe.cuh"
#include "ds41_vtq_bulk_arms.cuh"
#include "ds41_vtq_window_arms.cuh"

struct Slice { int first, width; };
constexpr Slice SLICES[] = {{0, 832}, {832, 832}, {1664, 320}, {1984, 320},
                            {0, 608}, {608, 928}, {1536, 384}, {1920, 384},
                            {0, 1152}, {1152, 1152}, {32, 32}};
constexpr int ROWS[] = {1, 2, 3, 4, 6, 8};
constexpr int TEST_ROWS = 8, PICKS = TEST_ROWS * TOPK;
constexpr int SENTINEL = 0xa5;

void cu(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool ok, const char* what, int row, int col) {
    if (!ok) throw std::runtime_error(std::string(what) + " at row " + std::to_string(row) + ", col " + std::to_string(col));
}
template <typename T> struct Dev {
    T* p = nullptr;
    size_t size;
    explicit Dev(size_t n) : size(n) { cu(cudaMalloc(&p, size * sizeof(T))); }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) {
        cu(cudaMemcpy(p, v.data(), size * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    void reset(cudaStream_t st) { cu(cudaMemsetAsync(p, SENTINEL, size * sizeof(T), st)); }
    std::vector<T> get() const {
        std::vector<T> v(size);
        cu(cudaMemcpy(v.data(), p, size * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

template <typename T> bool untouched(const T* item, size_t n) {
    const auto* p = reinterpret_cast<const unsigned char*>(item);
    return std::all_of(p, p + n * sizeof(T), [](unsigned char b) { return b == SENTINEL; });
}
float half(float x) { return __half2float(__float2half(x)); }

struct Inputs {
    std::vector<int8_t> x = std::vector<int8_t>(TEST_ROWS * N);
    std::vector<float> xd = std::vector<float>(TEST_ROWS * (N / 32));
    std::vector<float> pw = std::vector<float>(PICKS);
    explicit Inputs(Rng& rng) {
        for (auto& v : x) v = int8_t(rng.next() % 256 - 128);
        for (auto& d : xd) d = half(float(1 + rng.next() % 31) * .0005f);
        for (auto& w : pw) w = float(32 + rng.next() % 96) / 256.f;
        // A zero activation unit and an extreme unit exercise byte carries in H32.
        std::fill_n(x.begin(), 32, 0);
        std::fill_n(x.begin() + 32, 32, -128);
    }
};
struct Qh {
    std::vector<int8_t> q;
    std::vector<float> d;
};

Qh host_h(const float* gu, const Inputs& a, int width, int out) {
    Qh h{std::vector<int8_t>(width), std::vector<float>(width / 32)};
    for (int c = 0; c < width; c += 32) {
        float v[32], mx = 0.f;
        for (int i = 0; i < 32; ++i) {
            v[i] = swiglu(gu[c + i], gu[width + c + i], a.pw[out]);
            mx = std::max(mx, std::abs(v[i]));
        }
        const float d = mx / 127.f;
        for (int i = 0; i < 32; ++i) h.q[c + i] = mx == 0.f ? 0 : int8_t(std::round(v[i] / d));
        h.d[c / 32] = half(d);
    }
    return h;
}

enum class WindowWay { STOCK, PRE4, PRE4_SHARED, PRE8, DP2A, HMMA };
constexpr std::pair<const char*, WindowWay> WINDOW_CANDIDATES[] = {
    {"win-pre4", WindowWay::PRE4}, {"win-pre4s", WindowWay::PRE4_SHARED}, {"win-pre8", WindowWay::PRE8},
    {"win-dp2a", WindowWay::DP2A}, {"win-hmma", WindowWay::HMMA}
};

struct WindowTrial {
    WindowWay way;
    Dev<VtqAct> xr, hr;
    Dev<float> stage;
    WindowTrial(WindowWay kind, int width) :
        way(kind), xr(kind == WindowWay::STOCK ? 1 : TEST_ROWS * VTQ_KU),
        hr(kind == WindowWay::STOCK ? 1 : size_t(PICKS) * width / 32),
        stage(kind == WindowWay::HMMA ? size_t(PICKS) * 2 * width : 1) {}

    template <int CAP, VtqActForm FORM, bool SHARED>
    void product(VtqArgs a, const MxExperts& dn, int cap, int T, cudaStream_t st) {
        constexpr int gran = SHARED ? CAP * int(sizeof(VtqAct)) : 0;
        k_vtq_pre_x<FORM><<<dim3(T * VTQ_KU / 4), 128, 0, st>>>(xr.p, a.x, a.xd, T * VTQ_KU);
        k_vtq_window_pre<false, CAP, FORM, SHARED><<<dim3(a.ffs / 32, cap), VTQ_THREADS, gran * VTQ_KU, st>>>(a, xr.p, hr.p);
        a.w = dn;
        k_vtq_window_pre<true, CAP, FORM, SHARED><<<dim3(N / 64, cap), VTQ_THREADS, gran * (a.ffs / 32), st>>>(a, hr.p, nullptr);
    }

    template <VtqActForm FORM, bool SHARED>
    void pick_pass(VtqArgs a, const MxExperts& dn, int cap, int T, cudaStream_t st) {
        if (T == 1) product<1, FORM, SHARED>(a, dn, cap, T, st);
        else if (T == 2) product<2, FORM, SHARED>(a, dn, cap, T, st);
        else if constexpr (!SHARED && FORM == VtqActForm::SPLIT) {
            if (way == WindowWay::PRE8 && T > 4) product<8, FORM, SHARED>(a, dn, cap, T, st);
            else product<4, FORM, SHARED>(a, dn, cap, T, st);
        } else product<4, FORM, SHARED>(a, dn, cap, T, st);
    }

    void run(const MxExperts& gu, const MxExperts& dn, int fb0, int ffs, const Job* jobs, const int* njobs,
             int cap, int picks, const int8_t* x, const float* xd, const float* pw, float* debug_gu, int8_t* h,
             float* out, int ps, int T, cudaStream_t st, bool keep = false) {
        if (way == WindowWay::STOCK)
            return experts_vtq(gu, dn, fb0, ffs, jobs, njobs, cap, picks, x, xd, pw, LIM, debug_gu, h, out, ps, T, st, keep);
        auto* hd = reinterpret_cast<float*>(h + size_t(picks) * ffs);
        VtqArgs a{gu, fb0, ffs, jobs, njobs, x, xd, pw, LIM, keep ? debug_gu : nullptr, h, hd, out, ps};
        if (way == WindowWay::HMMA) {
            k_vtq_pre_x<VtqActForm::EVEN><<<dim3(T * VTQ_KU / 4), 128, 0, st>>>(xr.p, x, xd, T * VTQ_KU);
            k_vtq_window_hmma<false><<<dim3(2 * ffs / 32, cap), 128, 0, st>>>(a, reinterpret_cast<const VtqEven*>(xr.p), stage.p);
            k_vtq_even_h<<<dim3(ffs / 32, cap), 128, 0, st>>>(a, stage.p, hr.p);
            a.w = dn;
            k_vtq_window_hmma<true><<<dim3(N / 32, cap), 128, 0, st>>>(a, reinterpret_cast<const VtqEven*>(hr.p), nullptr);
        } else if (way == WindowWay::DP2A) pick_pass<VtqActForm::S16, false>(a, dn, cap, T, st);
        else if (way == WindowWay::PRE4_SHARED) pick_pass<VtqActForm::SPLIT, true>(a, dn, cap, T, st);
        else pick_pass<VtqActForm::SPLIT, false>(a, dn, cap, T, st);
        cu(cudaGetLastError());
    }
};

void check_window(Slice s, const std::vector<uint8_t>& bytes, const Weights& gate, const Weights& up, const Weights& dn,
                  const Inputs& a, cudaStream_t st, WindowWay way) {
    const int width = s.width, nb = width / 32;
    const auto slot = vtq::slot(s.first / 32, s.first / 32 + nb, N, N);
    Dev<uint8_t> weights(bytes);
    const auto* p = reinterpret_cast<const char*>(weights.p);
    Dev<const char*> wg({p, p, nullptr}), wd({p + slot.down, p + slot.down, nullptr});
    const MxExperts g{nullptr, 0, wg.p}, d{nullptr, 0, wd.p};
    Dev<int8_t> x(a.x);
    Dev<float> xd(a.xd), pw(a.pw);
    Dev<float> gu(size_t(PICKS) * 2 * width), out(size_t(PICKS) * (N + 16));
    Dev<int8_t> h(size_t(PICKS) * fnx::q8_1_bytes(width));
    WindowTrial trial(way, width);
    std::vector<float> expected(size_t(TEST_ROWS) * 2 * width);
    for (int t = 0; t < TEST_ROWS; ++t) {
        const auto* q = a.x.data() + t * N;
        const auto* sc = a.xd.data() + t * N / 32;
        for (int c = 0; c < width; ++c) {
            expected[t * 2 * width + c] = gate.dot(c, q, sc);
            expected[t * 2 * width + width + c] = up.dot(c, q, sc);
        }
    }
    std::vector<float> alone_down, alone_hd, alone_gu;
    std::vector<int8_t> alone_h;
    for (int t : ROWS) {
        Job warm{}, other{}, cold{}, dead{};
        other.w = 1;
        cold.w = 2;
        dead.w = 400;  // outside *njobs, deliberately invalid
        for (int y = t - 1; y >= 0; --y) {
            warm.y[warm.n] = y;
            warm.out[warm.n++] = y * TOPK;
            if (t > 1) {
                other.y[other.n] = y;
                other.out[other.n++] = y * TOPK + 1;
            }
        }
        cold.n = 1;
        cold.out[0] = 2;
        auto jobs = t == 1 ? std::vector<Job>{warm, cold, dead} : std::vector<Job>{other, cold, warm, dead};
        Dev<int> nj(std::vector<int>{int(jobs.size()) - 1});
        jobs.resize(t * TOPK, dead);
        Dev<Job> j(jobs);
        gu.reset(st);
        h.reset(st);
        out.reset(st);
        trial.run(g, d, s.first / 32, width, j.p, nj.p, t * TOPK, t * TOPK, x.p, xd.p, pw.p, gu.p, h.p, out.p, N + 16, t, st, true);
        cu(cudaStreamSynchronize(st));
        const auto got_gu = gu.get(), got_dn = out.get();
        const auto got_h = h.get();
        std::vector<float> got_hd(t * TOPK * nb);
        std::memcpy(got_hd.data(), got_h.data() + t * TOPK * width, got_hd.size() * sizeof(float));
        for (int y = 0; y < t; ++y) {
            for (int k = 0; k < (t == 1 ? 1 : 2); ++k) {
                const int o = y * TOPK + k;
                const float* ref_gu = expected.data() + y * 2 * width;
                require(std::memcmp(got_gu.data() + o * 2 * width, ref_gu, 2 * width * sizeof(float)) == 0, "gate/up", y, k);
                const auto ref_h = host_h(ref_gu, a, width, o);
                for (int c = 0; c < width; ++c) {
                    const float hd = got_hd[o * nb + c / 32], want = ref_h.d[c / 32];
                    // The device's exp and division can round across a q8 or f16 threshold.
                    const float tol = std::abs(want) * 0x1p-10f + 0x1p-24f;
                    require(std::abs(hd - want) <= tol && std::abs(int(got_h[o * width + c]) - int(ref_h.q[c])) <= 1, "h", o, c);
                }
                for (int r = 0; r < N; ++r) {
                    const float exact = dn.dot(r, got_h.data() + o * width, got_hd.data() + o * nb);
                    require(got_dn[o * (N + 16) + r] == exact, "down", o, r);
                }
                require(untouched(got_dn.data() + o * (N + 16) + N, 16), "down stride", o, N);
            }
        }
        require(untouched(got_gu.data() + 2 * 2 * width, size_t(2) * width) &&
                untouched(got_h.data() + 2 * width, width) && untouched(got_hd.data() + 2 * nb, nb) &&
                untouched(got_dn.data() + 2 * (N + 16), N + 16), "cold expert", 2, 0);
        if (t == 1) {
            alone_gu.assign(got_gu.begin(), got_gu.begin() + 2 * width);
            alone_h.assign(got_h.begin(), got_h.begin() + width);
            alone_hd.assign(got_hd.begin(), got_hd.begin() + nb);
            alone_down.assign(got_dn.begin(), got_dn.begin() + N);
        } else {
            require(std::memcmp(got_gu.data(), alone_gu.data(), 2 * width * sizeof(float)) == 0 &&
                    std::memcmp(got_h.data(), alone_h.data(), width) == 0 &&
                    std::memcmp(got_hd.data(), alone_hd.data(), nb * sizeof(float)) == 0 &&
                    std::memcmp(got_dn.data(), alone_down.data(), N * sizeof(float)) == 0, "row 0 changed with other rows/jobs", 0, t);
        }
    }
}

enum class BulkWay { STOCK, DECODE1, DECODE4, WIDE64, WIDE128, WIDE256 };

constexpr std::pair<const char*, BulkWay> BULK_CANDIDATES[] = {
    {"bulk-decode1", BulkWay::DECODE1}, {"bulk-decode4", BulkWay::DECODE4},
    {"bulk-wide64", BulkWay::WIDE64}, {"bulk-wide128", BulkWay::WIDE128}, {"bulk-wide256", BulkWay::WIDE256}
};

int decoded_group(BulkWay w) { return w == BulkWay::DECODE1 ? 1 : w == BulkWay::DECODE4 ? 4 : 0; }

struct BulkTrial {
    BulkWay way;
    Dev<__half> decoded;
    Dev<BigJob> remapped;
    Dev<int> live{1};
    Dev<unsigned> active{1};
    BulkTrial(BulkWay a, int row_weights, int cols, int jobs) :
        way(a), decoded(std::max<size_t>(1, size_t(decoded_group(a)) * row_weights * cols)),
        remapped(decoded_group(a) ? jobs : 1) {}

    void run(const bulk::Experts& w, const BigJob* jobs, const int* nj, int cap, const VtqBulkGroup* groups,
             int ng, int tokens, int experts, const uint16_t* x, float* out, cudaStream_t st) {
        if (way == BulkWay::STOCK) return bulk::experts(w, jobs, nj, cap, x, out, st);
        const bool down = w.form == bulk::ExpertForm::VTQ_COLS;
        const auto* xf = reinterpret_cast<const __half*>(x);
        const int batch = decoded_group(way);
        if (batch) {
            const int blocks = down ? vtq::dn_count(w.fb0, w.fb0 + w.cols / 32) : w.cols / 128;
            for (int first = 0; first < experts; first += batch) {
                const int count = std::min(experts - first, batch);
                cu(cudaMemsetAsync(active.p, 0, sizeof(unsigned), st));
                cu(cudaMemsetAsync(live.p, 0, sizeof(int), st));
                k_vtq_group_jobs<<<cap, 64, 0, st>>>(jobs, nj, first, count, bool(w.ep), w.ep, remapped.p, live.p, active.p);
                const dim3 grid(w.rows / 8, blocks, count);
                if (down) k_vtq_predecode<true><<<grid, 128, 0, st>>>(w, first, active.p, decoded.p);
                else k_vtq_predecode<false><<<grid, 128, 0, st>>>(w, first, active.p, decoded.p);
                fnx::vtq_dense_tiles(decoded.p, w.rows, w.cols, remapped.p, live.p, cap, xf, out, st);
            }
        } else if (way == BulkWay::WIDE64) {
            const dim3 grid((w.rows + 31) / 32, ng, (tokens + 63) / 64);
            if (down) k_vtq_bulk_wide<true, 64><<<grid, WIDE_BULK_THREADS, 0, st>>>(w, jobs, groups, xf, out);
            else k_vtq_bulk_wide<false, 64><<<grid, WIDE_BULK_THREADS, 0, st>>>(w, jobs, groups, xf, out);
        } else if (way == BulkWay::WIDE128) {
            const dim3 grid((w.rows + 31) / 32, ng, (tokens + 127) / 128);
            if (down) k_vtq_bulk_wide<true, 128><<<grid, WIDE_BULK_THREADS, 0, st>>>(w, jobs, groups, xf, out);
            else k_vtq_bulk_wide<false, 128><<<grid, WIDE_BULK_THREADS, 0, st>>>(w, jobs, groups, xf, out);
        } else {
            const dim3 grid((w.rows + 31) / 32, ng, (tokens + 255) / 256);
            if (down) k_vtq_bulk_wide<true, 256><<<grid, WIDE_BULK_THREADS, 0, st>>>(w, jobs, groups, xf, out);
            else k_vtq_bulk_wide<false, 256><<<grid, WIDE_BULK_THREADS, 0, st>>>(w, jobs, groups, xf, out);
        }
        cu(cudaGetLastError());
    }
};

void check_bulk_form(const bulk::Experts& resident, const bulk::Experts& copied, const Weights& w, int n,
                     cudaStream_t st, BulkWay way) {
    const int tokens = n + 2;
    const int rows = resident.rows, cols = resident.cols;
    std::vector<__half> x(size_t(tokens) * cols);
    Rng rng;
    for (auto& v : x) v = __float2half((int(rng.next() % 257) - 128) * 0x1p-9f);
    Dev<__half> dx(x);
    Dev<float> a(size_t(tokens) * rows), b(size_t(tokens) * rows);
    std::vector<BigJob> host;
    for (int first = 0; first < n; first += fnx::PF_JOB) {
        BigJob warm{};
        warm.n = std::min(fnx::PF_JOB, n - first);
        warm.w = 1;
        for (int i = 0; i < warm.n; ++i) {
            warm.y[i] = n - first - i;
            warm.out[i] = first + i + 1;
        }
        host.push_back(warm);
    }
    const int hot_jobs = int(host.size());
    BigJob cold{};
    cold.n = 1;
    host.push_back(cold);
    const Dev<BigJob> jobs(host);
    const Dev<int> all(std::vector<int>{int(host.size())}), hot(std::vector<int>{hot_jobs});
    const Dev<VtqBulkGroup> groups(std::vector<VtqBulkGroup>{{1, 0, n}, {0, hot_jobs, 1}});
    BulkTrial trial(way, rows, cols, int(host.size()));
    a.reset(st);
    b.reset(st);
    const auto* in = reinterpret_cast<const uint16_t*>(dx.p);
    trial.run(resident, jobs.p, all.p, int(host.size()), groups.p, 2, n, 2, in, a.p, st);
    trial.run(copied, jobs.p, hot.p, int(host.size()), groups.p, 1, n, 2, in, b.p, st);
    cu(cudaStreamSynchronize(st));
    const auto ra = a.get(), rb = b.get();
    require(std::memcmp(ra.data(), rb.data(), ra.size() * sizeof(float)) == 0, "bulk resident vs copied", n, 0);
    require(untouched(ra.data(), rows), "bulk null expert", n, 0);
    std::vector<float> wt(cols), xf(size_t(n) * cols);
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < cols; ++c) xf[i * cols + c] = __half2float(x[(n - i) * cols + c]);
    for (int r = 0; r < rows; ++r) {
        const size_t off = size_t(r) * cols;
        for (int c = 0; c < cols; ++c) wt[c] = half(float(w.coeff[off + c]) * w.scale[(off + c) / 32]);
        for (int i = 0; i < n; ++i) {
            double sum = 0.0, mass = 0.0;
            for (int c = 0; c < cols; ++c) {
                const double v = double(wt[c]) * xf[i * cols + c];
                sum += v;
                mass += std::abs(v);
            }
            const double error = std::abs(ra[(i + 1) * rows + r] - sum);
            require(error <= 1e-6 + mass * (cols * 0x1p-23), "bulk fp16 weight dot", i, r);
        }
    }
}

void check_bulk(Slice s, const std::vector<uint8_t>& packed_weights, const Weights& gu, const Weights& dn, cudaStream_t st, BulkWay way) {
    const int fb0 = s.first / 32, width = s.width;
    const auto slot = vtq::slot(fb0, fb0 + width / 32, N, N);
    Dev<uint8_t> resident(packed_weights), copy(2 * slot.bytes);
    uint8_t* pinned = nullptr;
    cu(cudaHostAlloc(&pinned, slot.bytes, cudaHostAllocMapped));
    void* mapped = nullptr;
    cu(cudaHostGetDevicePointer(&mapped, pinned, 0));
    std::memcpy(pinned, packed_weights.data(), slot.bytes);
    bulk::fetch(copy.p + slot.bytes, mapped, slot.bytes, st);
    cu(cudaStreamSynchronize(st));
    cu(cudaFreeHost(pinned));
    const char* src = reinterpret_cast<const char*>(resident.p);
    Dev<const char*> g({nullptr, src}), d({nullptr, src + slot.down});
    const bulk::Experts rg{nullptr, 0, g.p, 2 * width, N, bulk::ExpertForm::VTQ_ROWS, fnx::iq::Kind::MXFP4, fb0};
    const bulk::Experts rd{nullptr, 0, d.p, N, width, bulk::ExpertForm::VTQ_COLS, fnx::iq::Kind::MXFP4, fb0};
    const bulk::Experts cg{copy.p, slot.bytes, nullptr, rg.rows, rg.cols, rg.form, rg.kind, fb0};
    const bulk::Experts cd{copy.p + slot.down, slot.bytes, nullptr, rd.rows, rd.cols, rd.form, rd.kind, fb0};
    for (int n : {1, 37}) {
        check_bulk_form(rg, cg, gu, n, st, way);
        check_bulk_form(rd, cd, dn, n, st, way);
    }
    if (way != BulkWay::STOCK && s.first == 1984) check_bulk_form(rd, cd, dn, 257, st, way);

}

void correctness(Rng& rng, const Inputs& a, cudaStream_t st, const std::vector<BulkWay>& bulk_ways = {BulkWay::STOCK},
                 const std::vector<WindowWay>& window_ways = {WindowWay::STOCK}) {
    const auto fixture = samples();
    const auto g = matrix(FF, N, fixture, 0, rng);
    const auto u = matrix(FF, N, fixture, 1, rng);
    const auto d = matrix(N, FF, fixture, 2, rng);
    for (const auto s : SLICES) {
        const bool check_reads = !bulk_ways.empty() && (s.first == 832 || s.first == 1984);
        if (window_ways.empty() && !check_reads) continue;
        const auto pack = packed(N, FF, s.first, s.width, g.data(), u.data(), d.data());
        const auto* gs = g.data() + size_t(s.first) * vtq::row_bytes(N);
        const auto* us = u.data() + size_t(s.first) * vtq::row_bytes(N);
        const Weights dn(d.data(), N, FF, s.first, s.width);
        if (!window_ways.empty()) {
            const Weights gate(gs, s.width, N, 0, N), up(us, s.width, N, 0, N);
            for (WindowWay way : window_ways) check_window(s, pack, gate, up, dn, a, st, way);
        }
        if (check_reads) {
            std::vector<uint8_t> gu(gs, gs + size_t(s.width) * vtq::row_bytes(N));
            gu.insert(gu.end(), us, us + size_t(s.width) * vtq::row_bytes(N));
            const Weights wg(gu.data(), 2 * s.width, N, 0, N);
            for (BulkWay way : bulk_ways) check_bulk(s, pack, wg, dn, st, way);
        }
        std::printf("PASS VTQ first=%d width=%d\n", s.first, s.width);
        std::fflush(stdout);
    }
}

__global__ void fill_bench(unsigned* words, size_t n) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        unsigned v = unsigned(i) ^ 0x4f82837fu;
        v = (v ^ (v >> 16)) * 0x7feb352du;
        v = (v ^ (v >> 15)) * 0x846ca68bu;
        words[i] = (v ^ (v >> 16)) & 0x1f7f1f7fu;
    }
}
__global__ void evict_bench(const unsigned* words, size_t n, unsigned* sink) {
    unsigned v = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        v ^= words[i];
    if (v == 0xfbd82cd1u) atomicAdd(sink, v);
}

struct BenchArm {
    const char* name;
    std::function<void()> run;
};

std::vector<float> bench(const std::vector<BenchArm>& run, const std::function<void()>& flush, int reps, cudaStream_t st) {
    std::vector<cudaEvent_t> events(size_t(reps) * run.size() * 2);
    for (auto& e : events) cu(cudaEventCreate(&e));
    for (const auto& arm : run) arm.run();
    cu(cudaStreamSynchronize(st));
    cu(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    const auto mark = [&](cudaEvent_t e) {
        // A captured event needs an explicit record node to produce a timestamp.
        cudaStreamCaptureStatus status;
        cudaGraph_t capturing;
        const cudaGraphNode_t* after;
        size_t count;
        cu(cudaStreamGetCaptureInfo(st, &status, nullptr, &capturing, &after, &count));
        cudaGraphNode_t node;
        cu(cudaGraphAddEventRecordNode(&node, capturing, after, count, e));
        cu(cudaStreamUpdateCaptureDependencies(st, &node, 1, cudaStreamSetCaptureDependencies));
    };
    for (int r = 0; r < reps; ++r) {
        for (int i = 0; i < int(run.size()); ++i) {
            const size_t j = (size_t(r) * run.size() + i) * 2;
            flush();
            mark(events[j]);
            run[(i + r) % run.size()].run();
            mark(events[j + 1]);
        }
    }
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cu(cudaStreamEndCapture(st, &graph));
    cu(cudaGraphInstantiate(&exec, graph, 0));
    cu(cudaGraphLaunch(exec, st));
    cu(cudaGraphLaunch(exec, st));
    cu(cudaStreamSynchronize(st));
    cu(cudaGraphExecDestroy(exec));
    cu(cudaGraphDestroy(graph));
    std::vector<std::vector<float>> us(run.size());
    for (int r = 0; r < reps; ++r) {
        for (int i = 0; i < int(run.size()); ++i) {
            const size_t j = (size_t(r) * run.size() + i) * 2;
            float ms;
            cu(cudaEventElapsedTime(&ms, events[j], events[j + 1]));
            us[(i + r) % run.size()].push_back(1000.f * ms);
        }
    }
    for (auto e : events) cu(cudaEventDestroy(e));
    std::vector<float> med(run.size());
    for (size_t i = 0; i < med.size(); ++i) {
        std::sort(us[i].begin(), us[i].end());
        med[i] = us[i][reps / 2];
    }
    return med;
}

void bench_row(std::vector<BenchArm> arms, const std::string& selection, const std::function<void()>& flush,
               int reps, cudaStream_t st, Slice s, int rows, const char* stage = nullptr) {
    if (selection != "all") {
        arms.erase(std::remove_if(arms.begin(), arms.end(), [&](const BenchArm& arm) { return arm.name != selection; }), arms.end());
        if (arms.empty()) throw std::runtime_error("unknown timing arm: " + selection);
    }
    const auto us = bench(arms, flush, reps, st);
    std::printf("%5d %5d %4d", s.first, s.width, rows);
    if (stage) std::printf(" %4s", stage);
    for (size_t i = 0; i < arms.size(); ++i) std::printf("  %s=%.1f", arms[i].name, us[i]);
    std::putchar('\n');
    std::fflush(stdout);
}

using K = fnx::iq::Kind;
constexpr ExpertKinds IQ2_PAIR{K::IQ2_XXS, K::IQ3_XXS}, IQ3_PAIR{K::IQ3_XXS, K::IQ3_XXS};
constexpr int BENCH_WIDTH = 1152;
constexpr size_t BENCH_STRIDE = (size_t(3) * BENCH_WIDTH * N / 32 * 17 + 255) & ~size_t(255);

struct BenchStorage {
    Dev<unsigned> raw, evict{16 * 1024 * 1024 / sizeof(unsigned)}, sink{1};
    explicit BenchStorage(int experts, cudaStream_t st) : raw(experts * BENCH_STRIDE / 4) {
        sink.reset(st);
        fill_bench<<<1024, 256, 0, st>>>(raw.p, raw.size);
        fill_bench<<<256, 256, 0, st>>>(evict.p, evict.size);
    }
    const char* at(size_t off) const { return reinterpret_cast<const char*>(raw.p) + off; }
    void flush(cudaStream_t st) const { evict_bench<<<256, 256, 0, st>>>(evict.p, evict.size, sink.p); }
};

std::vector<BenchArm> breakdown_arms(VtqArgs g, VtqArgs d, unsigned* sink, int np, int t, cudaStream_t st) {
    const dim3 gg(g.ffs / 32, np), dg(N / 64, np);
    const size_t gs = sizeof(VtqAct) * std::min(t, VTQ_PASS) * VTQ_KU;
    const size_t ds = sizeof(VtqAct) * std::min(t, VTQ_PASS) * (d.ffs / 32);
    return {
        {"guh", [=] { k_vtq_window<false><<<gg, VTQ_THREADS, gs, st>>>(g); }},
        {"gu", [=] { k_vtq_probe<false, VtqProbe::GATE_UP><<<gg, VTQ_THREADS, gs, st>>>(g, sink); }},
        {"h", [=] { k_vtq_h_probe<<<gg, VTQ_THREADS, 0, st>>>(g); }},
        {"down", [=] { k_vtq_window<true><<<dg, VTQ_THREADS, ds, st>>>(d); }},
        {"gu-loads", [=] { k_vtq_probe<false, VtqProbe::LOADS><<<gg, VTQ_THREADS, gs, st>>>(g, sink); }},
        {"dn-loads", [=] { k_vtq_probe<true, VtqProbe::LOADS><<<dg, VTQ_THREADS, ds, st>>>(d, sink); }},
        {"gu-decode", [=] { k_vtq_probe<false, VtqProbe::DECODE><<<gg, VTQ_THREADS, gs, st>>>(g, sink); }},
        {"dn-decode", [=] { k_vtq_probe<true, VtqProbe::DECODE><<<dg, VTQ_THREADS, ds, st>>>(d, sink); }},
        {"gu-dots", [=] { k_vtq_probe<false, VtqProbe::DOTS><<<gg, VTQ_THREADS, gs, st>>>(g, sink); }},
        {"dn-dots", [=] { k_vtq_probe<true, VtqProbe::DOTS><<<dg, VTQ_THREADS, ds, st>>>(d, sink); }},
        {"gu-transform", [=] { k_vtq_probe<false, VtqProbe::TRANSFORM><<<gg, VTQ_THREADS, gs, st>>>(g, sink); }},
        {"dn-transform", [=] { k_vtq_probe<true, VtqProbe::TRANSFORM><<<dg, VTQ_THREADS, ds, st>>>(d, sink); }}
    };
}

void timing(const Inputs& a, int reps, const std::string& selection, bool breakdown, bool fixed, cudaStream_t st,
            const std::vector<WindowWay>& verified) {
    constexpr int EXPERTS = 48;
    BenchStorage storage(EXPERTS, st);
    Dev<unsigned> probe_sink(breakdown ? size_t(PICKS) * (N / 64) * VTQ_THREADS : 1);
    Dev<int8_t> q(a.x), h(size_t(PICKS) * fnx::q8_1_bytes(BENCH_WIDTH));
    Dev<float> qd(a.xd), pw(a.pw), gu(size_t(PICKS) * 2 * BENCH_WIDTH), out(size_t(PICKS) * N);
    std::printf("Median us, %d graph repetitions, synthetic resident experts, 16 MiB L2 sweep before each arm\n", reps);
    if (fixed) std::puts("Six experts, every activation visits all six, constant grid capacity");
    std::puts("start width rows  arms (mx=MXFP4, iq2=IQ2_XXS/IQ3_XXS, iq3=IQ3_XXS/IQ3_XXS)");
    for (const auto s : SLICES) {
        if (s.width == 32 || (breakdown && s.first != 0 && s.first != 1664) ||
            (breakdown && s.first == 0 && s.width != 832)) continue;
        const int nb = s.width / 32, fb0 = s.first / 32;
        const auto vt = vtq::slot(fb0, fb0 + nb, N, N);
        const auto a2 = fnx::iq::slot(IQ2_PAIR.gu, IQ2_PAIR.dn, fb0, fb0 + nb, N, N);
        const auto a3 = fnx::iq::slot(IQ3_PAIR.gu, IQ3_PAIR.dn, fb0, fb0 + nb, N, N);
        const size_t mx_dn = size_t(2) * s.width * N / 32 * 17;
        const auto expert = [&](size_t off) { return MxExperts{storage.at(off), BENCH_STRIDE, nullptr}; };
        require(std::max({vt.bytes, a2.bytes, a3.bytes, mx_dn + size_t(N) * nb * 17}) <= BENCH_STRIDE, "bench slot size", s.first, s.width);
        for (int t : ROWS) {
            const int np = t * TOPK, cap = fixed ? PICKS : np;
            std::vector<Job> jobs(cap);
            int at[EXPERTS], nj = 0;
            std::fill_n(at, EXPERTS, -1);
            for (int y = 0; y < t; ++y)
                for (int k = 0; k < TOPK; ++k) {
                    const int e = (fixed || k == 0) ? k : 1 + (y * 5 + k - 1) % (EXPERTS - 1);
                    if (at[e] == -1) at[e] = nj++;
                    Job& j = jobs[at[e]];
                    j.w = e;
                    j.y[j.n] = y;
                    j.out[j.n++] = y * TOPK + k;
                }
            Dev<Job> j(jobs);
            Dev<int> n(std::vector<int>{nj});
            std::vector<std::unique_ptr<WindowTrial>> trials;
            const auto vtq = [&](bool keep) {
                experts_vtq(expert(0), expert(vt.down), fb0, s.width, j.p, n.p, cap, np, q.p, qd.p, pw.p, LIM, gu.p, h.p, out.p, N, t, st, keep);
            };
            std::vector<BenchArm> arms;
            if (breakdown) {
                vtq(true);
                auto* hd = reinterpret_cast<float*>(h.p + size_t(np) * s.width);
                VtqArgs g{expert(0), fb0, s.width, j.p, n.p, q.p, qd.p, pw.p, LIM, gu.p, h.p, hd, out.p, N};
                VtqArgs d = g;
                d.w = expert(vt.down);
                arms = breakdown_arms(g, d, probe_sink.p, cap, t, st);
            } else {
                arms = {
                    {"mx", [&] { experts_split(expert(0), expert(mx_dn), s.width, j.p, n.p, np, np, q.p, qd.p, pw.p, LIM, gu.p, h.p, out.p, N, t, st); }},
                    {"iq2", [&] { experts_iq(IQ2_PAIR, expert(0), expert(a2.down), fb0, s.width, j.p, n.p, np, np, q.p, qd.p, pw.p, LIM, gu.p, h.p, out.p, N, t, st); }},
                    {"iq3", [&] { experts_iq(IQ3_PAIR, expert(0), expert(a3.down), fb0, s.width, j.p, n.p, np, np, q.p, qd.p, pw.p, LIM, gu.p, h.p, out.p, N, t, st); }},
                    {"vtq", [&] { vtq(false); }}
                };
            }
            {
                for (const auto& [name, kind] : WINDOW_CANDIDATES) {
                    if (std::find(verified.begin(), verified.end(), kind) == verified.end()) continue;
                    trials.push_back(std::make_unique<WindowTrial>(kind, s.width));
                    auto* trial = trials.back().get();
                    arms.push_back({name, [&, trial] {
                        trial->run(expert(0), expert(vt.down), fb0, s.width, j.p, n.p, cap, np, q.p, qd.p, pw.p, gu.p, h.p, out.p, N, t, st);
                    }});
                }
            }
            bench_row(std::move(arms), selection, [&] { storage.flush(st); }, reps, st, s, t);
        }
    }
}

void bulk_timing(int reps, const std::string& selection, cudaStream_t st,
                 const std::vector<BulkWay>& verified) {
    constexpr int EXPERTS = 8, MOST = 512;
    using F = bulk::ExpertForm;
    BenchStorage storage(EXPERTS, st);
    Dev<unsigned> activation(size_t(EXPERTS) * MOST * N / 2);
    Dev<float> out(size_t(EXPERTS) * MOST * N);
    fill_bench<<<1024, 256, 0, st>>>(activation.p, activation.size);
    const auto* x = reinterpret_cast<const uint16_t*>(activation.p);
    std::printf("Median us for %d resident experts, %d graph repetitions, 16 MiB L2 sweep before each arm\n", EXPERTS, reps);
    std::puts("start width rows/expert mat  arms (mx=MXFP4, iq2=IQ2_XXS/IQ3_XXS, iq3=IQ3_XXS/IQ3_XXS)");
    for (const Slice s : {Slice{0, 832}, Slice{1664, 320}}) {
        const int fb0 = s.first / 32, fb1 = fb0 + s.width / 32;
        const auto vt = vtq::slot(fb0, fb1, N, N);
        const auto a2 = fnx::iq::slot(IQ2_PAIR.gu, IQ2_PAIR.dn, fb0, fb1, N, N);
        const auto a3 = fnx::iq::slot(IQ3_PAIR.gu, IQ3_PAIR.dn, fb0, fb1, N, N);
        const size_t mx_dn = size_t(2) * s.width * N / 32 * 17;
        for (int n : {1, 8, 32, 128, 512}) {
            std::vector<BigJob> jobs;
            std::vector<VtqBulkGroup> groups;
            for (int e = 0; e < EXPERTS; ++e) {
                groups.push_back({e, int(jobs.size()), n});
                for (int start = 0; start < n; start += fnx::PF_JOB) {
                    BigJob job{};
                    job.w = e;
                    job.n = std::min(fnx::PF_JOB, n - start);
                    for (int i = 0; i < job.n; ++i) job.y[i] = job.out[i] = e * n + start + i;
                    jobs.push_back(job);
                }
            }
            Dev<BigJob> j(jobs);
            Dev<VtqBulkGroup> group(groups);
            const Dev<int> nj(std::vector<int>{int(jobs.size())});
            for (bool down : {false, true}) {
                const int rows = down ? N : 2 * s.width, cols = down ? s.width : N;
                const auto launch = [&](size_t offset, F form, K kind) {
                    const bulk::Experts w{storage.at(down ? offset : 0), BENCH_STRIDE, nullptr, rows, cols, form, kind, fb0};
                    bulk::experts(w, j.p, nj.p, int(jobs.size()), x, out.p, st);
                };
                std::vector<BenchArm> arms{
                    {"mx", [&] { launch(mx_dn, F::PLANES, K::MXFP4); }},
                    {"iq2", [&] { launch(a2.down, down ? F::IQ_COLS : F::IQ_ROWS, down ? IQ2_PAIR.dn : IQ2_PAIR.gu); }},
                    {"iq3", [&] { launch(a3.down, down ? F::IQ_COLS : F::IQ_ROWS, down ? IQ3_PAIR.dn : IQ3_PAIR.gu); }},
                    {"vtq", [&] { launch(vt.down, down ? F::VTQ_COLS : F::VTQ_ROWS, K::MXFP4); }}
                };
                const bulk::Experts w{storage.at(down ? vt.down : 0), BENCH_STRIDE, nullptr, rows, cols,
                                      down ? F::VTQ_COLS : F::VTQ_ROWS, K::MXFP4, fb0};
                std::vector<std::unique_ptr<BulkTrial>> trials;
                for (const auto& [name, kind] : BULK_CANDIDATES) {
                    if (std::find(verified.begin(), verified.end(), kind) == verified.end()) continue;
                    trials.push_back(std::make_unique<BulkTrial>(kind, rows, cols, int(jobs.size())));
                    auto* trial = trials.back().get();
                    arms.push_back({name, [&, trial] {
                        trial->run(w, j.p, nj.p, int(jobs.size()), group.p, EXPERTS, n, EXPERTS, x, out.p, st);
                    }});
                }
                bench_row(arms, selection, [&] { storage.flush(st); }, reps, st, s, n, down ? "down" : "gu");
            }
        }
    }
}
template <class KERNEL>
void kernel_resources(const char* arm, KERNEL fn, int threads, size_t dynamic = 0) {
    cudaFuncAttributes a{};
    int blocks = 0;
    cu(cudaFuncGetAttributes(&a, fn));
    cu(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, threads, dynamic));
    std::printf("resources %-15s regs=%d local=%zu shared=%zu max-CTAs/SM=%d\n",
                arm, a.numRegs, a.localSizeBytes, a.sharedSizeBytes + dynamic, blocks);
}

void trial_resources(const std::string& arm) {
    if (arm == "all" || arm == "win-pre4")
        kernel_resources("win-pre4 gu", k_vtq_window_pre<false, 4, VtqActForm::SPLIT, false>, VTQ_THREADS);
    if (arm == "all" || arm == "win-pre4s")
        kernel_resources("win-pre4s gu", k_vtq_window_pre<false, 4, VtqActForm::SPLIT, true>, VTQ_THREADS, 4 * VTQ_KU * sizeof(VtqAct));
    if (arm == "all" || arm == "win-pre8")
        kernel_resources("win-pre8 gu", k_vtq_window_pre<false, 8, VtqActForm::SPLIT, false>, VTQ_THREADS);
    if (arm == "all" || arm == "win-dp2a")
        kernel_resources("win-dp2a gu", k_vtq_window_pre<false, 4, VtqActForm::S16, false>, VTQ_THREADS);
    if (arm == "all" || arm == "win-hmma")
        kernel_resources("win-hmma gu", k_vtq_window_hmma<false>, 128);
    if (arm == "all" || arm == "bulk-wide64")
        kernel_resources("bulk-wide64 gu", k_vtq_bulk_wide<false, 64>, WIDE_BULK_THREADS);
    if (arm == "all" || arm == "bulk-wide128")
        kernel_resources("bulk-wide128 gu", k_vtq_bulk_wide<false, 128>, WIDE_BULK_THREADS);
    if (arm == "all" || arm == "bulk-wide256")
        kernel_resources("bulk-wide256 gu", k_vtq_bulk_wide<false, 256>, WIDE_BULK_THREADS);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "both", arm = argc > 2 ? argv[2] : "all";
        const bool breakdown = mode == "breakdown" || mode == "fixed-breakdown";
        const bool experiment = mode == "trial";
        const bool timing_mode = mode == "window" || breakdown || mode == "bulk" || experiment;
        if (argc > 3 || (!timing_mode && (argc > 2 || (mode != "both" && mode != "check"))))
            throw std::runtime_error("usage: bin/ds41_vtq_test [check|both|trial [arm]|window [arm]|breakdown [arm]|fixed-breakdown [arm]|bulk [arm]]");
        bool run_windows = mode == "both" || mode == "window" || breakdown || (experiment && arm == "all");
        bool run_bulk = mode == "bulk" || (experiment && arm == "all");
        if (experiment && arm != "all") {
            run_bulk = std::any_of(std::begin(BULK_CANDIDATES), std::end(BULK_CANDIDATES), [&](const auto& v) { return arm == v.first; });
            run_windows = std::any_of(std::begin(WINDOW_CANDIDATES), std::end(WINDOW_CANDIDATES), [&](const auto& v) { return arm == v.first; });
            if (!run_bulk && !run_windows) throw std::runtime_error("unknown candidate arm: " + arm);
        }
        cudaStream_t st;
        cu(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        Rng rng;
        const Inputs a(rng);
        Rng base_seed = rng;
        correctness(base_seed, a, st);
        std::vector<BulkWay> bulk_verified;
        std::vector<WindowWay> window_verified;
        int failures = 0;
        const auto verify = [&](const char* name, const std::vector<BulkWay>& bulk, const std::vector<WindowWay>& win) {
            Rng seed = rng;
            try {
                correctness(seed, a, st, bulk, win);
                std::printf("PASS %s correctness\n", name);
                return true;
            } catch (const std::exception& e) {
                ++failures;
                std::fprintf(stderr, "FAIL %s correctness: %s\n", name, e.what());
                return false;
            }
        };
        if (experiment && run_windows)
            for (const auto& [name, kind] : WINDOW_CANDIDATES)
                if ((arm == "all" || arm == name) && verify(name, {}, {kind})) window_verified.push_back(kind);
        if (run_bulk)
            for (const auto& [name, kind] : BULK_CANDIDATES)
                if ((arm == "all" || arm == name) && verify(name, {kind}, {})) bulk_verified.push_back(kind);
        if (arm == "all" || failures == 0) {
            if (experiment) trial_resources(arm);
            if (run_windows) timing(a, 20, arm, breakdown, mode == "fixed-breakdown", st, window_verified);
            if (run_bulk) bulk_timing(20, arm, st, bulk_verified);
        }
        cu(cudaStreamDestroy(st));
        std::puts(failures ? "FAIL ds41_vtq_test" : "PASS ds41_vtq_test");
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL ds41_vtq_test: %s\n", e.what());
        return 1;
    }
}
