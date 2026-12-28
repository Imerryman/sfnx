// One V100, no model file. Correctness before graph timings.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <functional>

#include "../src/cpu_pool.hpp"
#include "../src/ds41_bulk_kernels.hpp"
#include "../src/ds41_iq.hpp"
#include "../src/gguf.hpp"
#include "ds41_vtq_test.hpp"

namespace {
using namespace fnx::ds41;
using namespace vtq_test;
using fnx::BigJob;
using fnx::Job;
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

void check_window(Slice s, const std::vector<uint8_t>& bytes, const Weights& gate, const Weights& up, const Weights& dn,
                  const Inputs& a, cudaStream_t st) {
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
        experts_vtq(g, d, s.first / 32, width, j.p, nj.p, t * TOPK, t * TOPK, x.p, xd.p, pw.p, LIM, gu.p, h.p, out.p, N + 16, t, st, true);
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

void check_bulk_form(const bulk::Experts& resident, const bulk::Experts& copied, const Weights& w, int n,
                     cudaStream_t st) {
    constexpr int tokens = 39;
    const int rows = resident.rows, cols = resident.cols;
    std::vector<__half> x(size_t(tokens) * cols);
    Rng rng;
    for (auto& v : x) v = __float2half((int(rng.next() % 257) - 128) * 0x1p-9f);
    Dev<__half> dx(x);
    Dev<float> a(size_t(tokens) * rows), b(size_t(tokens) * rows);
    BigJob warm{}, cold{};
    warm.n = n;
    warm.w = 1;
    for (int i = 0; i < n; ++i) {
        warm.y[i] = n - i;
        warm.out[i] = i + 1;
    }
    cold.n = 1;
    const Dev<BigJob> jobs(std::vector<BigJob>{warm, cold});
    const Dev<int> two(std::vector<int>{2}), one(std::vector<int>{1});
    a.reset(st);
    b.reset(st);
    bulk::experts(resident, jobs.p, two.p, 2, reinterpret_cast<const uint16_t*>(dx.p), a.p, st);
    bulk::experts(copied, jobs.p, one.p, 2, reinterpret_cast<const uint16_t*>(dx.p), b.p, st);
    cu(cudaStreamSynchronize(st));
    const auto ra = a.get(), rb = b.get();
    require(std::memcmp(ra.data(), rb.data(), ra.size() * sizeof(float)) == 0, "bulk resident vs copied", n, 0);
    require(untouched(ra.data(), rows), "bulk null expert", n, 0);
    std::vector<float> wt(cols), xf(size_t(n) * cols);
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < cols; ++c) xf[i * cols + c] = __half2float(x[warm.y[i] * cols + c]);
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
            const double error = std::abs(ra[warm.out[i] * rows + r] - sum);
            require(error <= 1e-6 + mass * (cols * 0x1p-23), "bulk fp16 weight dot", i, r);
        }
    }
}

void check_bulk(Slice s, const std::vector<uint8_t>& packed_weights, const Weights& gu, const Weights& dn,
                cudaStream_t st, std::array<int, 2> rows = {1, 37}) {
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
    for (int n : rows) {
        check_bulk_form(rg, cg, gu, n, st);
        check_bulk_form(rd, cd, dn, n, st);
    }
}

void correctness(Rng& rng, const Inputs& a, cudaStream_t st) {
    const auto fixture = samples();
    const auto g = matrix(FF, N, fixture, 0, rng);
    const auto u = matrix(FF, N, fixture, 1, rng);
    const auto d = matrix(N, FF, fixture, 2, rng);
    for (const auto s : SLICES) {
        const auto pack = packed(N, FF, s.first, s.width, g.data(), u.data(), d.data());
        const auto* gs = g.data() + size_t(s.first) * vtq::row_bytes(N);
        const auto* us = u.data() + size_t(s.first) * vtq::row_bytes(N);
        const Weights gate(gs, s.width, N, 0, N), up(us, s.width, N, 0, N), dn(d.data(), N, FF, s.first, s.width);
        check_window(s, pack, gate, up, dn, a, st);
        if (s.first == 832 || s.first == 1984) {
            std::vector<uint8_t> gu(gs, gs + size_t(s.width) * vtq::row_bytes(N));
            gu.insert(gu.end(), us, us + size_t(s.width) * vtq::row_bytes(N));
            check_bulk(s, pack, Weights(gu.data(), 2 * s.width, N, 0, N), dn, st);
        }
        std::printf("PASS VTQ first=%d width=%d\n", s.first, s.width);
        std::fflush(stdout);
    }
}

struct Gap {
    double relative_l2, max_abs;
};

Gap gap(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0, norm = 0, max_abs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double diff = std::abs(double(a[i]) - b[i]);
        if (!std::isfinite(diff)) throw std::runtime_error("nonfinite output in real expert comparison");
        max_abs = std::max(max_abs, diff);
        sum += diff * diff;
        norm += double(a[i]) * a[i];
    }
    return {std::sqrt(sum / std::max(norm, 1e-30)), max_abs};
}

// The FP16 activation inputs are exactly the dequantized Q8 inputs. The
// window and pool requantize h, while bulk keeps h and weights in FP16.
void matched_real(const uint8_t* gate, const uint8_t* up, const uint8_t* down, const Inputs& a,
                  int layer, int expert, cudaStream_t st) {
    using namespace fnx::cpu;
    AllocOpts alloc;
    alloc.pack8 = true;
    alloc.touch_threads = 2;
    LayerKinds kinds;
    kinds.t2p5 = true;
    NumaArena arena({N, FF, N, NEXP}, {0, 1}, {1}, alloc, {kinds});
    arena.fill(0, 0, gate, up, down);
    arena.set_slot(0, expert, 0);
    PoolOpts pool_opts;
    pool_opts.threads = 2;
    CpuPool pool(arena, pool_opts);

    std::vector<uint8_t> packed_x(Q8_ROW, 0);
    std::vector<float> scales(N / 32);
    std::vector<__half> half_x(N);
    for (int b = 0; b < N / 32; ++b) {
        scales[b] = std::ldexp(1.0f, -7 - (b % 4));
        const __half d = __float2half(scales[b]);
        std::memcpy(packed_x.data() + b * 36, &d, sizeof d);
        std::memcpy(packed_x.data() + b * 36 + 4, a.x.data() + b * 32, 32);
        for (int c = 0; c < 32; ++c) half_x[b * 32 + c] = __float2half(scales[b] * a.x[b * 32 + c]);
    }
    std::array<std::vector<float>, 2> cold{std::vector<float>(N), std::vector<float>(N)};
    MbEnt ent{};
    ent.expert = expert;
    ent.n = 1;
    ent.w[0] = 1;
    const int slot = 0;
    Batch batch;
    batch.nrows = 1;
    batch.xq = packed_x.data();
    batch.xq_row = Q8_ROW;
    batch.ent = &ent;
    batch.slot = &slot;
    batch.nent = 1;
    batch.lim = LIM;
    batch.out[0] = cold[0].data();
    batch.out[1] = cold[1].data();
    batch.out_stride = N;
    if (pool.run(batch) != 1) throw std::runtime_error("real expert CPU pool did not write row zero");

    const Dev<int8_t> x(a.x);
    const Dev<float> xd(scales), pw(std::vector<float>{1});
    const Dev<__half> xf(half_x);
    Job single{};
    single.n = 1;
    BigJob wide{};
    wide.n = 1;
    const Dev<Job> j(std::vector<Job>{single});
    const Dev<BigJob> bj(std::vector<BigJob>{wide});
    const Dev<int> one(std::vector<int>{1});
    for (int p = 0; p < arena.parts(); ++p) {
        const int fb0 = arena.b0(p), fb1 = arena.b1(p), width = (fb1 - fb0) * 32;
        const auto at = vtq::slot(fb0, fb1, N, N);
        const Dev<uint8_t> w(packed(N, FF, fb0 * 32, width, gate, up, down));
        const auto* ptr = reinterpret_cast<const char*>(w.p);
        Dev<int8_t> h(fnx::q8_1_bytes(width));
        Dev<float> window(N), bulk_out(N), gu(2 * width);
        Dev<uint16_t> hf(width);
        experts_vtq({ptr, at.bytes, nullptr}, {ptr + at.down, at.bytes, nullptr}, fb0, width,
                    j.p, one.p, 1, 1, x.p, xd.p, pw.p, LIM, nullptr, h.p, window.p, N, 1, st);
        const bulk::Experts bg{w.p, at.bytes, nullptr, 2 * width, N, bulk::ExpertForm::VTQ_ROWS, fnx::iq::Kind::MXFP4, fb0};
        const bulk::Experts bd{w.p + at.down, at.bytes, nullptr, N, width, bulk::ExpertForm::VTQ_COLS, fnx::iq::Kind::MXFP4, fb0};
        bulk::experts(bg, bj.p, one.p, 1, reinterpret_cast<const uint16_t*>(xf.p), gu.p, st);
        bulk::swiglu(gu.p, width, 1, nullptr, LIM, hf.p, st);
        bulk::experts(bd, bj.p, one.p, 1, hf.p, bulk_out.p, st);
        cu(cudaStreamSynchronize(st));
        const auto gpu = window.get(), bulk = bulk_out.get();
        const auto wc = gap(gpu, cold[p]), wb = gap(gpu, bulk), cb = gap(cold[p], bulk);
        std::printf("real_vtq_match layer=%d expert=%d fb0=%d fb1=%d window_cpu_rel_l2=%.8g window_cpu_max_abs=%.8g "
                    "window_bulk_rel_l2=%.8g window_bulk_max_abs=%.8g cpu_bulk_rel_l2=%.8g cpu_bulk_max_abs=%.8g\n",
                    layer, expert, fb0, fb1, wc.relative_l2, wc.max_abs, wb.relative_l2, wb.max_abs, cb.relative_l2, cb.max_abs);
        std::fflush(stdout);
    }
}

// Exercise the card launchers on canonical expert bytes from both sides of
// the pipeline cut, including slices that share one down-weight block.
void check_real(const char* path, const Inputs& a, cudaStream_t st) {
    const fnx::Gguf g(path);
    const auto expert = [&](int l, int e, const char* matrix) {
        const auto& t = g.t("blk." + std::to_string(l) + ".ffn_" + matrix + "_exps.weight");
        const bool down = std::strcmp(matrix, "down") == 0;
        if (t.type != fnx::T_VTQ_T2P5 || t.ne[0] != (down ? FF : N) || t.ne[1] != (down ? N : FF) ||
            t.ne[2] != NEXP || t.ne[3] != 1)
            throw std::runtime_error("real VTQ check requires a complete T2.5 layer");
        return t.data + size_t(e) * (t.nbytes / NEXP);
    };
    constexpr Slice slices[] = {{832, 832}, {1152, 1152}, {1984, 320}};
    for (const int l : {0, 19, 20, 39})
        for (const int e : {0, NEXP - 1}) {
            const auto* gbytes = expert(l, e, "gate");
            const auto* ubytes = expert(l, e, "up");
            const auto* dbytes = expert(l, e, "down");
            matched_real(gbytes, ubytes, dbytes, a, l, e, st);
            for (const auto s : slices) {
                const auto bytes = packed(N, FF, s.first, s.width, gbytes, ubytes, dbytes);
                const auto* gs = gbytes + size_t(s.first) * vtq::row_bytes(N);
                const auto* us = ubytes + size_t(s.first) * vtq::row_bytes(N);
                const Weights gate(gs, s.width, N, 0, N), up(us, s.width, N, 0, N);
                const Weights dn(dbytes, N, FF, s.first, s.width);
                std::vector<uint8_t> gu(gs, gs + size_t(s.width) * vtq::row_bytes(N));
                gu.insert(gu.end(), us, us + size_t(s.width) * vtq::row_bytes(N));
                try {
                    check_window(s, bytes, gate, up, dn, a, st);
                    check_bulk(s, bytes, Weights(gu.data(), 2 * s.width, N, 0, N), dn, st, {1, 8});
                } catch (const std::exception& err) {
                    throw std::runtime_error("layer " + std::to_string(l) + ", expert " + std::to_string(e) +
                                             ", first " + std::to_string(s.first) + ": " + err.what());
                }
                std::printf("PASS real VTQ layer=%d expert=%d first=%d width=%d\n", l, e, s.first, s.width);
                std::fflush(stdout);
            }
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

using BenchFns = std::array<std::function<void()>, 4>;
std::array<float, 4> bench(const BenchFns& run, const std::function<void()>& flush, int reps, cudaStream_t st) {
    std::vector<cudaEvent_t> events(size_t(reps) * run.size() * 2);
    for (auto& e : events) cu(cudaEventCreate(&e));
    for (const auto& f : run) f();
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
            run[(i + r) % run.size()]();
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
    std::array<std::vector<float>, 4> us;
    for (int r = 0; r < reps; ++r) {
        for (int i = 0; i < int(run.size()); ++i) {
            const size_t j = (size_t(r) * run.size() + i) * 2;
            float ms;
            cu(cudaEventElapsedTime(&ms, events[j], events[j + 1]));
            us[(i + r) % run.size()].push_back(1000.f * ms);
        }
    }
    for (auto e : events) cu(cudaEventDestroy(e));
    std::array<float, 4> med{};
    for (size_t i = 0; i < med.size(); ++i) {
        std::sort(us[i].begin(), us[i].end());
        med[i] = us[i][reps / 2];
    }
    return med;
}

void timing(const Inputs& a, int reps, cudaStream_t st) {
    constexpr int EXPERTS = 48, WIDTH = 1152;
    using K = fnx::iq::Kind;
    const ExpertKinds i2{K::IQ2_XXS, K::IQ3_XXS}, i3{K::IQ3_XXS, K::IQ3_XXS};
    constexpr size_t max_stride = (size_t(3) * WIDTH * N / 32 * 17 + 255) & ~size_t(255);
    Dev<unsigned> raw(EXPERTS * max_stride / 4), evict(16 * 1024 * 1024 / sizeof(unsigned)), sink(1);
    sink.reset(st);
    fill_bench<<<1024, 256, 0, st>>>(raw.p, raw.size);
    fill_bench<<<256, 256, 0, st>>>(evict.p, evict.size);
    const auto* weights = reinterpret_cast<const char*>(raw.p);
    Dev<int8_t> q(a.x), h(size_t(PICKS) * fnx::q8_1_bytes(WIDTH));
    Dev<float> qd(a.xd), pw(a.pw), gu(size_t(PICKS) * 2 * WIDTH), out(size_t(PICKS) * N);
    std::printf("Median us, %d graph repetitions, synthetic resident experts, 16 MiB L2 sweep before each arm\n", reps);
    std::puts("   FF start   width    rows      MXFP4   IQ2/3 XXS   IQ3/3 XXS    VTQ T2.5");
    for (const auto s : SLICES) {
        if (s.width == 32) continue;
        const int nb = s.width / 32, fb0 = s.first / 32;
        const auto vt = vtq::slot(fb0, fb0 + nb, N, N);
        const auto a2 = fnx::iq::slot(i2.gu, i2.dn, fb0, fb0 + nb, N, N);
        const auto a3 = fnx::iq::slot(i3.gu, i3.dn, fb0, fb0 + nb, N, N);
        const size_t mx_dn = size_t(2) * s.width * N / 32 * 17;
        const auto expert = [&](size_t off) { return MxExperts{weights + off, max_stride, nullptr}; };
        require(std::max({vt.bytes, a2.bytes, a3.bytes, mx_dn + size_t(N) * nb * 17}) <= max_stride, "bench slot size", s.first, s.width);
        for (int t : ROWS) {
            std::vector<Job> jobs(t * TOPK);
            int at[EXPERTS], nj = 0;
            std::fill_n(at, EXPERTS, -1);
            for (int y = 0; y < t; ++y)
                for (int k = 0; k < TOPK; ++k) {
                    const int e = k == 0 ? 0 : 1 + (y * 5 + k - 1) % (EXPERTS - 1);
                    if (at[e] == -1) at[e] = nj++;
                    Job& j = jobs[at[e]];
                    j.w = e;
                    j.y[j.n] = y;
                    j.out[j.n++] = y * TOPK + k;
                }
            Dev<Job> j(jobs);
            Dev<int> n(std::vector<int>{nj});
            const int np = t * TOPK;
            const BenchFns run{
                [&] { experts_split(expert(0), expert(mx_dn), s.width, j.p, n.p, np, np, q.p, qd.p, pw.p, LIM, gu.p, h.p, out.p, N, t, st); },
                [&] { experts_iq(i2, expert(0), expert(a2.down), fb0, s.width, j.p, n.p, np, np, q.p, qd.p, pw.p, LIM, gu.p, h.p, out.p, N, t, st); },
                [&] { experts_iq(i3, expert(0), expert(a3.down), fb0, s.width, j.p, n.p, np, np, q.p, qd.p, pw.p, LIM, gu.p, h.p, out.p, N, t, st); },
                [&] { experts_vtq(expert(0), expert(vt.down), fb0, s.width, j.p, n.p, np, np, q.p, qd.p, pw.p, LIM, gu.p, h.p, out.p, N, t, st); }};
            const auto us = bench(run, [&] { evict_bench<<<256, 256, 0, st>>>(evict.p, evict.size, sink.p); }, reps, st);
            std::printf("%11d %7d %7d %10.1f %11.1f %11.1f %11.1f\n", s.first, s.width, t, us[0], us[1], us[2], us[3]);
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const bool real = argc == 3 && std::string(argv[1]) == "--real";
        if (!real && (argc > 2 || (argc == 2 && std::string(argv[1]) != "check")))
            throw std::runtime_error("usage: bin/ds41_vtq_test [check | --real MODEL.gguf]");
        cudaStream_t st;
        cu(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        Rng rng;
        const Inputs a(rng);
        if (real) check_real(argv[2], a, st);
        else {
            correctness(rng, a, st);
            if (argc == 1) timing(a, 20, st);
        }
        cu(cudaStreamDestroy(st));
        std::puts("PASS ds41_vtq_test");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL ds41_vtq_test: %s\n", e.what());
        return 1;
    }
}
