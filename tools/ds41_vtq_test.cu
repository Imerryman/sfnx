// One V100, no model file. Correctness before graph timings.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <functional>

#include "../src/ds41_bulk_kernels.hpp"
#include "../src/ds41_iq.hpp"
#include "../src/ds41_vtq_jobs.hpp"
#include "ds41_vtq_test.hpp"

namespace {
using namespace fnx::ds41;
using namespace vtq_test;
using fnx::BigJob;
using fnx::Job;
#include "../src/ds41_vtq.cuh"
#include "ds41_vtq_baseline.cuh"
#include "ds41_vtq_probe.cuh"
#include "../src/ds41_vtq_pre.cuh"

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
    std::vector<int8_t> x;
    std::vector<float> xd, pw;
    explicit Inputs(Rng& rng, int rows = TEST_ROWS) : x(rows * N), xd(rows * (N / 32)), pw(rows * TOPK) {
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

// Historical control for the timing mode; the card check also exercises
// the actual production launcher through win-fast.
void window_baseline(const MxExperts& gu, const MxExperts& dn, int fb0, int ffs, const Job* jobs, const int* njobs,
                     int cap, int picks, const int8_t* x, const float* xd, const float* pw, float* debug_gu,
                     int8_t* h, float* out, int ps, int T, cudaStream_t st, bool keep = false) {
    auto* hd = reinterpret_cast<float*>(h + size_t(picks) * ffs);
    VtqArgs a{gu, fb0, ffs, jobs, njobs, x, xd, pw, LIM, keep ? debug_gu : nullptr, h, hd, out, ps};
    const int rows = std::min(T, VTQ_PASS);
    k_vtq_window<false><<<dim3(ffs / 32, cap), VTQ_THREADS, sizeof(VtqAct) * rows * VTQ_KU, st>>>(a);
    a.w = dn;
    k_vtq_window<true><<<dim3(N / 64, cap), VTQ_THREADS, sizeof(VtqAct) * rows * (ffs / 32), st>>>(a);
    cu(cudaGetLastError());
}

enum class WindowWay { STOCK, FAST };

struct WindowTrial {
    WindowWay way;
    Dev<VtqAct> xr, hr;
    WindowTrial(WindowWay kind, int width, int rows = TEST_ROWS) :
        way(kind), xr(kind == WindowWay::STOCK ? 1 : rows * VTQ_KU),
        hr(kind == WindowWay::STOCK ? 1 : size_t(rows * TOPK) * width / 32) {}

    void run(const MxExperts& gu, const MxExperts& dn, int fb0, int ffs, const Job* jobs, const int* njobs,
             int cap, int picks, const int8_t* x, const float* xd, const float* pw, float* debug_gu, int8_t* h,
             float* out, int ps, int T, cudaStream_t st, bool keep = false) {
        if (way == WindowWay::STOCK)
            return window_baseline(gu, dn, fb0, ffs, jobs, njobs, cap, picks, x, xd, pw, debug_gu, h, out, ps, T, st, keep);
        experts_vtq_pre4s(gu, dn, fb0, ffs, jobs, njobs, cap, picks, x, xd, pw, LIM, debug_gu, h, xr.p, hr.p, out, ps, T, st, keep);
    }
};

void check_window(Slice s, const std::vector<uint8_t>& bytes, const Weights& gate, const Weights& up, const Weights& dn,
                  const Inputs& a, cudaStream_t st, WindowWay way, const std::vector<int>& counts) {
    const int width = s.width, nb = width / 32;
    const int max_rows = counts.back(), max_picks = max_rows * TOPK;
    const auto slot = vtq::slot(s.first / 32, s.first / 32 + nb, N, N);
    Dev<uint8_t> weights(bytes);
    const auto* p = reinterpret_cast<const char*>(weights.p);
    Dev<const char*> wg({p, p, nullptr}), wd({p + slot.down, p + slot.down, nullptr});
    const MxExperts g{nullptr, 0, wg.p}, d{nullptr, 0, wd.p};
    Dev<int8_t> x(a.x);
    Dev<float> xd(a.xd), pw(a.pw);
    Dev<float> gu(size_t(max_picks) * 2 * width), out(size_t(max_picks) * (N + 16));
    Dev<int8_t> h(size_t(max_picks) * fnx::q8_1_bytes(width));
    WindowTrial trial(way, width, max_rows);
    std::vector<float> expected(size_t(max_rows) * 2 * width);
    for (int t = 0; t < max_rows; ++t) {
        const auto* q = a.x.data() + t * N;
        const auto* sc = a.xd.data() + t * N / 32;
        for (int c = 0; c < width; ++c) {
            expected[t * 2 * width + c] = gate.dot(c, q, sc);
            expected[t * 2 * width + width + c] = up.dot(c, q, sc);
        }
    }
    std::vector<float> alone_down, alone_hd, alone_gu;
    std::vector<int8_t> alone_h;
    for (int t : counts) {
        Job cold{}, dead{};
        cold.w = 2;
        cold.n = 1;
        cold.out[0] = 2;
        dead.w = 400;  // outside *njobs, deliberately invalid
        std::vector<Job> jobs{cold};
        // Short forced splits exercise multiple jobs even below MAXT. Row zero
        // moves from the first job to the tail when the expert has more rows.
        const int job_rows = way == WindowWay::FAST && (t == 5 || t == 7 || t == fnx::MAXT) ? 4 : JOB_ROWS;
        for (int left = t; left > 0; left -= job_rows) {
            for (int e = (t > 1 ? 1 : 0); e >= 0; --e) {
                Job job{};
                job.w = e;
                job.n = std::min(left, job_rows);
                for (int i = 0; i < job.n; ++i) {
                    job.y[i] = left - 1 - i;
                    job.out[i] = job.y[i] * TOPK + e;
                }
                jobs.push_back(job);
            }
        }
        Dev<int> nj(std::vector<int>{int(jobs.size())});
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

struct BulkTrial {
    Dev<uint16_t> decoded;
    Dev<BigJob> remapped;
    Dev<int> live{1};
    Dev<unsigned> active{1};
    BulkTrial(const bulk::Experts& w, int jobs) :
        decoded(size_t(bulk::VTQ_DECODE_GROUP) * w.rows * w.cols), remapped(jobs) {}

    void staged(const bulk::Experts& w, const BigJob* jobs, const int* nj, int cap, bulk::VtqBulkBatch group,
                const uint16_t* x, float* out, cudaStream_t st) {
        const bulk::VtqBulkScratch temp{decoded.p, decoded.size, remapped.p, int(remapped.size), live.p, active.p};
        bulk::experts_vtq_staged(w, jobs, nj, cap, group, temp, x, out, st);
    }

    void run(const bulk::Experts& w, const BigJob* jobs, const int* nj, int cap, int experts,
             const uint16_t* x, float* out, cudaStream_t st) {
        for (int first = 0; first < experts; first += bulk::VTQ_DECODE_GROUP) {
            bulk::VtqBulkBatch group;
            group.count = std::min(experts - first, bulk::VTQ_DECODE_GROUP);
            for (int i = 0; i < group.count; ++i) group.expert[i] = first + i;
            staged(w, jobs, nj, cap, group, x, out, st);
        }
    }
};

void same_bulk(const std::vector<float>& a, const std::vector<float>& b, const char* what, int n, int rows) {
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0) return;
    for (size_t i = 0; i < a.size(); ++i)
        require(std::memcmp(&a[i], &b[i], sizeof(float)) == 0, what, int(i / rows), int(i % rows));
    require(false, what, n, rows);
}

void check_bulk_reference(const Weights& w, const std::vector<__half>& x, const std::vector<float>& out,
                          const uint16_t* staged, int rows, int n) {
    const int cols = w.cols;
    std::vector<__half> decoded;
    if (staged) {
        decoded.resize(size_t(rows) * cols);
        cu(cudaMemcpy(decoded.data(), staged, decoded.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    }
    std::vector<float> xf(size_t(n) * cols);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = __half2float(x[cols + i]);
    double err2 = 0., ref2 = 0.;
    std::vector<float> wt(cols);
    for (int r = 0; r < rows; ++r) {
        const size_t off = size_t(r) * cols;
        for (int c = 0; c < cols; ++c) {
            const __half expected = __float2half(float(w.coeff[off + c]) * w.scale[(off + c) / 32]);
            if (staged)
                require(std::memcmp(&decoded[off + c], &expected, sizeof(__half)) == 0, "bulk staged fp16 weight bits", r, c);
            wt[c] = __half2float(expected);
        }
        for (int i = 0; i < n; ++i) {
            double sum = 0.0, mass = 0.0;
            for (int c = 0; c < cols; ++c) {
                const double v = double(wt[c]) * xf[i * cols + c];
                sum += v;
                mass += std::abs(v);
            }
            const double error = out[(i + 1) * rows + r] - sum;
            require(std::abs(error) <= 1e-6 + mass * (cols * 0x1p-23), "bulk fp16 weight dot", i, r);
            err2 += error * error;
            ref2 += sum * sum;
        }
    }
    require(err2 <= 1e-10 * ref2, "bulk matrix relative L2 exceeds 1e-5", n, rows);
}

void check_bulk_form(const bulk::Experts& resident, const bulk::Experts& copied, const Weights& w,
                     const std::vector<int>& counts, cudaStream_t st) {
    const int tokens = counts.back() + 2;
    const int rows = resident.rows, cols = resident.cols;
    std::vector<__half> x(size_t(tokens) * cols);
    Rng rng;
    for (auto& v : x) v = __float2half((int(rng.next() % 257) - 128) * 0x1p-9f);
    Dev<__half> dx(x);
    Dev<float> a(size_t(tokens) * rows), b(size_t(tokens) * rows);
    const auto* in = reinterpret_cast<const uint16_t*>(dx.p);
    BulkTrial stage(resident, (tokens + fnx::PF_JOB - 1) / fnx::PF_JOB + 1);
    std::vector<float> alone;
    for (int n : counts) {
        std::vector<BigJob> host;
        for (int first = 0; first < n; first += fnx::PF_JOB) {
            BigJob warm{};
            warm.n = std::min(fnx::PF_JOB, n - first);
            warm.w = 1;
            for (int i = 0; i < warm.n; ++i)
                warm.y[i] = warm.out[i] = first + i + 1;
            host.push_back(warm);
        }
        const int hot_jobs = int(host.size());
        BigJob cold{};
        cold.n = 1;
        host.push_back(cold);
        const int cap = int(host.size());
        const Dev<BigJob> jobs(host);
        const Dev<int> all(std::vector<int>{cap}), hot(std::vector<int>{hot_jobs});
        a.reset(st);
        b.reset(st);
        bulk::experts(resident, jobs.p, all.p, cap, in, a.p, st);
        bulk::experts(copied, jobs.p, hot.p, cap, in, b.p, st);
        cu(cudaStreamSynchronize(st));
        const auto stock = a.get();
        same_bulk(stock, b.get(), "bulk stock resident vs copied", n, rows);
        require(untouched(stock.data(), rows) && untouched(stock.data() + size_t(n + 1) * rows, size_t(tokens - n - 1) * rows),
                "bulk cold and unused outputs", n, 0);
        if (n == 1) alone.assign(stock.begin() + rows, stock.begin() + 2 * rows);
        else require(std::memcmp(stock.data() + rows, alone.data(), rows * sizeof(float)) == 0, "bulk row 0 changes with job size", n, 0);
        a.reset(st);
        b.reset(st);
        stage.run(resident, jobs.p, all.p, cap, 2, in, a.p, st);
        stage.run(copied, jobs.p, hot.p, cap, 2, in, b.p, st);
        cu(cudaStreamSynchronize(st));
        same_bulk(stock, a.get(), "bulk stock vs staged resident", n, rows);
        same_bulk(stock, b.get(), "bulk stock vs staged copied", n, rows);
        if (n == 1 || n == 33 || n == 37 || n == 257) {
            const auto* weight = n == 33 ? stage.decoded.p + size_t(rows) * cols : nullptr;
            check_bulk_reference(w, x, stock, weight, rows, n);
        }
        if (n == 130) {
            a.reset(st);
            const bulk::VtqBulkBatch batch{{1}, 1};
            stage.staged(resident, jobs.p, nullptr, 1, batch, in, a.p, st);
            stage.staged(resident, jobs.p + 1, nullptr, hot_jobs - 1, batch, in, a.p, st);
            cu(cudaStreamSynchronize(st));
            same_bulk(stock, a.get(), "bulk staged 130 vs 64 + 66", n, rows);
        }
    }
}

void check_bulk(Slice s, const std::vector<uint8_t>& packed_weights, const Weights* gu, const Weights& dn, cudaStream_t st) {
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
    const std::vector<int> counts{1, 2, 31, 32, 33, 37, 64, 127, 128, 130};
    if (gu) check_bulk_form(rg, cg, *gu, counts, st);
    auto down_counts = counts;
    if (s.first == 1984) down_counts.push_back(257);
    check_bulk_form(rd, cd, dn, down_counts, st);
}

void check_bulk_packing(const std::vector<uint8_t>& bytes, Slice s, cudaStream_t st) {
    // Mix short runs with multiple live experts in each staged batch. Give each
    // expert its own bytes so a wrong staged slot changes the result.
    constexpr int EXPERTS = 7;
    const auto slot = vtq::slot(s.first / 32, (s.first + s.width) / 32, N, N);
    std::vector<uint8_t> all;
    std::vector<BigJob> gu, dn;
    int tokens = 0;
    const int counts[EXPERTS] = {1, 34, 67, 32, 0, 33, 33};
    for (int e = 0; e < EXPERTS; ++e) {
        all.insert(all.end(), bytes.begin(), bytes.end());
        all[e * slot.bytes + vtq::high_offset(0, 0)] ^= uint8_t(e);
        all[e * slot.bytes + slot.down + vtq::high_offset(0, 0)] ^= uint8_t(e);
        for (int first = 0; first < counts[e]; first += fnx::PF_JOB) {
            BigJob g{}, d{};
            g.w = d.w = e;
            g.n = d.n = std::min(fnx::PF_JOB, counts[e] - first);
            for (int i = 0; i < g.n; ++i) {
                g.out[i] = d.out[i] = d.y[i] = tokens++;
                g.y[i] = g.out[i] % 47;
            }
            gu.push_back(g);
            dn.push_back(d);
        }
    }
    const Dev<uint8_t> storage(all);
    const Dev<BigJob> old_gu(gu), old_dn(dn);
    const auto runs = order_vtq_jobs(gu, dn);
    const int order[] = {2, 1, 5, 6, 3, 0};
    require(runs.size() == std::size(order), "packed VTQ run count", s.first, s.width);
    for (size_t i = 0; i < runs.size(); ++i) {
        const auto& r = runs[i];
        require(r.expert == order[i] && r.rows == counts[r.expert] && gu[r.first].w == r.expert && dn[r.first].w == r.expert,
                "packed VTQ run order", int(i), r.expert);
    }
    const Dev<BigJob> packed_gu(gu), packed_dn(dn);
    const int cap = int(gu.size());
    const Dev<int> live(std::vector<int>{cap});
    for (bool down : {false, true}) {
        const int cols = down ? s.width : N, rows = down ? N : 2 * s.width;
        const bulk::Experts w{storage.p + (down ? slot.down : 0), slot.bytes, nullptr, rows, cols,
                              down ? bulk::ExpertForm::VTQ_COLS : bulk::ExpertForm::VTQ_ROWS, fnx::iq::Kind::MXFP4, s.first / 32};
        Rng rng;
        std::vector<__half> x(size_t(down ? tokens : 47) * cols);
        for (auto& v : x) v = __float2half((int(rng.next() % 257) - 128) * 0x1p-9f);
        const Dev<__half> input(x);
        const auto* xp = reinterpret_cast<const uint16_t*>(input.p);
        Dev<float> a(size_t(tokens) * rows), b(size_t(tokens) * rows);
        BulkTrial stage(w, cap);
        a.reset(st);
        b.reset(st);
        bulk::experts(w, down ? old_dn.p : old_gu.p, live.p, cap, xp, a.p, st);
        const BigJob* jobs = down ? packed_dn.p : packed_gu.p;
        int first = 0;
        // Force staging for the five busy experts to exercise a group of four
        // and its tail. The short run still goes through the inline decoder.
        for (size_t i = 0; i + 1 < runs.size();) {
            bulk::VtqBulkBatch batch;
            int n = 0;
            while (i + 1 < runs.size() && batch.count < bulk::VTQ_DECODE_GROUP) {
                batch.expert[batch.count++] = runs[i].expert;
                n += runs[i++].jobs;
            }
            stage.staged(w, jobs + first, nullptr, n, batch, xp, b.p, st);
            first += n;
        }
        bulk::experts(w, jobs + first, live.p, cap - first, xp, b.p, st);
        cu(cudaStreamSynchronize(st));
        same_bulk(a.get(), b.get(), "bulk launch packing and staged expert groups", tokens, rows);
    }
    std::puts("PASS VTQ packed expert runs and mixed bulk paths");
}

void correctness(Rng& rng, cudaStream_t st) {
    const auto fixture = samples();
    const auto g = matrix(FF, N, fixture, 0, rng);
    const auto u = matrix(FF, N, fixture, 1, rng);
    const auto d = matrix(N, FF, fixture, 2, rng);
    const Inputs a(rng, TMAX);
    for (const auto s : SLICES) {
        const auto pack = packed(N, FF, s.first, s.width, g.data(), u.data(), d.data());
        const auto* gs = g.data() + size_t(s.first) * vtq::row_bytes(N);
        const auto* us = u.data() + size_t(s.first) * vtq::row_bytes(N);
        const Weights dn(d.data(), N, FF, s.first, s.width);
        const Weights gate(gs, s.width, N, 0, N), up(us, s.width, N, 0, N);
        check_window(s, pack, gate, up, dn, a, st, WindowWay::STOCK, {1, 2, 3, 4, 6, 8});
        auto counts = std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8};
        if (s.width == 320 && s.first == 1664) counts.insert(counts.end(), {16, 32, 64});
        check_window(s, pack, gate, up, dn, a, st, WindowWay::FAST, counts);
        if (s.first == 832 || s.first == 1984) {
            std::vector<uint8_t> gu(gs, gs + size_t(s.width) * vtq::row_bytes(N));
            gu.insert(gu.end(), us, us + size_t(s.width) * vtq::row_bytes(N));
            const Weights wg(gu.data(), 2 * s.width, N, 0, N);
            check_bulk(s, pack, &wg, dn, st);
        } else if (s.first == 608) {
            check_bulk(s, pack, nullptr, dn, st);
        }
        if (s.width == 320 && s.first == 1664) check_bulk_packing(pack, s, st);
        std::printf("PASS VTQ first=%d width=%d\n", s.first, s.width);
        std::fflush(stdout);
    }
    for (const Slice s : {Slice{0, 576}, Slice{576, 576}}) {
        const auto pack = packed(N, FF, s.first, s.width, g.data(), u.data(), d.data());
        const Weights dn(d.data(), N, FF, s.first, s.width);
        check_bulk(s, pack, nullptr, dn, st);
        std::printf("PASS VTQ bulk down first=%d width=%d\n", s.first, s.width);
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
        {"gu-fastdecode", [=] { k_vtq_probe<false, VtqProbe::FAST_DECODE><<<gg, VTQ_THREADS, gs, st>>>(g, sink); }},
        {"dn-fastdecode", [=] { k_vtq_probe<true, VtqProbe::FAST_DECODE><<<dg, VTQ_THREADS, ds, st>>>(d, sink); }},
        {"gu-dots", [=] { k_vtq_probe<false, VtqProbe::DOTS><<<gg, VTQ_THREADS, gs, st>>>(g, sink); }},
        {"dn-dots", [=] { k_vtq_probe<true, VtqProbe::DOTS><<<dg, VTQ_THREADS, ds, st>>>(d, sink); }},
        {"gu-transform", [=] { k_vtq_probe<false, VtqProbe::TRANSFORM><<<gg, VTQ_THREADS, gs, st>>>(g, sink); }},
        {"dn-transform", [=] { k_vtq_probe<true, VtqProbe::TRANSFORM><<<dg, VTQ_THREADS, ds, st>>>(d, sink); }}
    };
}

void timing(const Inputs& a, int reps, const std::string& selection, bool breakdown, bool fixed, cudaStream_t st) {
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
            if (selection == "decoder" && t != 1 && t != 4 && t != 8) continue;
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
            WindowTrial fast(WindowWay::FAST, s.width);
            const auto vtq = [&](bool keep) {
                window_baseline(expert(0), expert(vt.down), fb0, s.width, j.p, n.p, cap, np, q.p, qd.p, pw.p, gu.p, h.p, out.p, N, t, st, keep);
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
                    {"vtq-old", [&] { vtq(false); }},
                    {"win-fast", [&] {
                        fast.run(expert(0), expert(vt.down), fb0, s.width, j.p, n.p, cap, np, q.p, qd.p, pw.p, gu.p, h.p, out.p, N, t, st);
                    }}
                };
            }
            if (selection == "decoder")
                arms.erase(std::remove_if(arms.begin(), arms.end(), [](const BenchArm& a) {
                    return std::string(a.name).find("decode") == std::string::npos;
                }), arms.end());
            bench_row(std::move(arms), selection == "decoder" ? "all" : selection,
                      [&] { storage.flush(st); }, reps, st, s, t);
        }
    }
}

void bulk_timing(int reps, const std::string& selection, cudaStream_t st) {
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
        for (int n : {1, 8, 32, 33, 48, 64, 96, 128, 512}) {
            std::vector<BigJob> jobs;
            for (int e = 0; e < EXPERTS; ++e) {
                for (int start = 0; start < n; start += fnx::PF_JOB) {
                    BigJob job{};
                    job.w = e;
                    job.n = std::min(fnx::PF_JOB, n - start);
                    for (int i = 0; i < job.n; ++i) job.y[i] = job.out[i] = e * n + start + i;
                    jobs.push_back(job);
                }
            }
            Dev<BigJob> j(jobs);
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
                    {"bulk-inline", [&] { launch(vt.down, down ? F::VTQ_COLS : F::VTQ_ROWS, K::MXFP4); }}
                };
                const bulk::Experts w{storage.at(down ? vt.down : 0), BENCH_STRIDE, nullptr, rows, cols,
                                      down ? F::VTQ_COLS : F::VTQ_ROWS, K::MXFP4, fb0};
                BulkTrial stage(w, int(jobs.size()));
                arms.push_back({"bulk-decode4", [&] { stage.run(w, j.p, nj.p, int(jobs.size()), EXPERTS, x, out.p, st); }});
                bench_row(arms, selection, [&] { storage.flush(st); }, reps, st, s, n, down ? "down" : "gu");
            }
        }
    }
}

__global__ void quantize_short_bulk(const __half* x, int8_t* q, float* d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = __half2float(x[i]);
    float maxv = fabsf(v);
    for (int o = 16; o; o /= 2) maxv = fmaxf(maxv, __shfl_xor_sync(VTQ_WARP, maxv, o));
    const float scale = maxv / 127.f;
    q[i] = scale == 0.f ? 0 : int8_t(roundf(v / scale));
    if (!(threadIdx.x & 31)) d[i / 32] = __half2float(__float2half(scale));
}

void short_bulk_timing(int reps, cudaStream_t st) {
    constexpr int EXPERTS = 8;
    using F = bulk::ExpertForm;
    BenchStorage storage(EXPERTS, st);
    std::puts("Median us for eight experts, full gate/up, h and down. bulk-window includes FP16-to-q8 input conversion.");
    std::puts("start width rows/expert     relative-L2 measures the output change from window rounding");
    for (const Slice s : {Slice{0, 832}, Slice{1664, 320}}) {
        const int fb0 = s.first / 32;
        const auto vt = vtq::slot(fb0, fb0 + s.width / 32, N, N);
        const bulk::Experts gu{storage.at(0), BENCH_STRIDE, nullptr, 2 * s.width, N, F::VTQ_ROWS, K::MXFP4, fb0};
        const bulk::Experts dn{storage.at(vt.down), BENCH_STRIDE, nullptr, N, s.width, F::VTQ_COLS, K::MXFP4, fb0};
        const MxExperts wg{storage.at(0), BENCH_STRIDE, nullptr}, wd{storage.at(vt.down), BENCH_STRIDE, nullptr};
        for (int n : {1, 2, 4}) {
            const int rows = EXPERTS * n;
            std::vector<BigJob> bulk_jobs(EXPERTS);
            std::vector<Job> window_jobs(EXPERTS);
            for (int e = 0; e < EXPERTS; ++e) {
                auto& b = bulk_jobs[e];
                auto& w = window_jobs[e];
                b.w = w.w = e;
                b.n = w.n = n;
                for (int i = 0; i < n; ++i) b.y[i] = b.out[i] = w.y[i] = w.out[i] = e * n + i;
            }
            Dev<BigJob> bj(bulk_jobs);
            Dev<Job> wj(window_jobs);
            const Dev<int> nj(std::vector<int>{EXPERTS});
            Rng rng;
            std::vector<__half> input(size_t(rows) * N);
            for (auto& v : input) v = __float2half((int(rng.next() % 257) - 128) * 0x1p-9f);
            Dev<__half> x(input);
            Dev<float> pw(std::vector<float>(rows, 0.25f));
            Dev<float> gated(size_t(rows) * 2 * s.width), stock(size_t(rows) * N), candidate(stock.size);
            Dev<uint16_t> h16(size_t(rows) * s.width);
            Dev<int8_t> q(x.size), hq(size_t(rows) * fnx::q8_1_bytes(s.width));
            Dev<float> d(x.size / 32);
            WindowTrial window(WindowWay::FAST, s.width, rows);
            const auto inline_path = [&] {
                bulk::experts(gu, bj.p, nj.p, EXPERTS, reinterpret_cast<const uint16_t*>(x.p), gated.p, st);
                bulk::swiglu(gated.p, s.width, rows, pw.p, LIM, h16.p, st);
                bulk::experts(dn, bj.p, nj.p, EXPERTS, h16.p, stock.p, st);
            };
            const auto window_path = [&] {
                quantize_short_bulk<<<x.size / 128, 128, 0, st>>>(x.p, q.p, d.p);
                window.run(wg, wd, fb0, s.width, wj.p, nj.p, rows, rows, q.p, d.p, pw.p, nullptr, hq.p, candidate.p, N, rows, st);
            };
            const std::vector<BenchArm> arms{{"bulk-inline", inline_path}, {"bulk-window", window_path}};
            inline_path();
            window_path();
            cu(cudaStreamSynchronize(st));
            const auto a = stock.get(), b = candidate.get();
            double err2 = 0., ref2 = 0.;
            for (size_t i = 0; i < a.size(); ++i) {
                const double ref = a[i], err = double(b[i]) - ref;
                err2 += err * err;
                ref2 += ref * ref;
            }
            require(std::isfinite(err2) && ref2 > 0. && std::isfinite(ref2), "short bulk finite outputs", n, s.width);
            const auto us = bench(arms, [&] { storage.flush(st); }, reps, st);
            std::printf("%5d %5d %4d  bulk-inline=%.1f  bulk-window=%.1f  relative-L2=%.6g\n",
                        s.first, s.width, n, us[0], us[1], std::sqrt(err2 / ref2));
            std::fflush(stdout);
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
    if (arm == "all" || arm == "win-fast")
        kernel_resources("win-fast gu", k_vtq_window_pre<false, 4>, VTQ_THREADS, 4 * VTQ_KU * sizeof(VtqAct));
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
        const bool short_arm = arm == "bulk-window";
        const bool short_reads = experiment && arm == "short-reads";
        const bool run_windows = mode == "both" || mode == "window" || breakdown ||
            (experiment && (arm == "all" || arm == "win-fast" || arm == "vtq-old"));
        const bool run_bulk = (mode == "bulk" && !short_arm) ||
            (experiment && (arm == "all" || short_reads || arm == "bulk-inline" || arm == "bulk-decode4"));
        const bool run_short = ((mode == "bulk" || experiment) && short_arm) ||
            (experiment && (arm == "all" || short_reads));
        if (experiment && !run_windows && !run_bulk && !run_short)
            throw std::runtime_error("unknown candidate arm: " + arm);
        cudaStream_t st;
        cu(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        Rng rng;
        const Inputs a(rng);
        correctness(rng, st);
        if (experiment) trial_resources(arm);
        if (experiment && arm == "all") timing(a, 12, "decoder", true, false, st);
        if (run_windows) timing(a, 20, arm, breakdown, mode == "fixed-breakdown", st);
        if (run_bulk) bulk_timing(20, short_reads ? "all" : arm, st);
        if (run_short) short_bulk_timing(20, st);
        cu(cudaStreamDestroy(st));
        std::puts("PASS ds41_vtq_test");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL ds41_vtq_test: %s\n", e.what());
        return 1;
    }
}
