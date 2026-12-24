// The bulk read's kernels (src/ds41_bulk_kernels.cu) on one card without a model, each against the same sums in double precision on the
// host: the experts from all the places their weights can lie, among them the CPU pool's arena itself, copied as the engine copies them;
// the matrices as fp16; the picks against route()'s; a lane's rings and records; the attention against the windows'. Then what a chunk's experts take (printed, not checked).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/ds41_bulk_kernels.hpp"
#include "../src/ds41_bulk_plan.hpp"
#include "../src/ds41_kernels.hpp"
#include "../src/numa_arena.hpp"

#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

namespace {
using namespace fnx::ds41;
void cu(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t n_) : n(n_) { cu(cudaMalloc(&p, n * sizeof(T))); cu(cudaMemset(p, 0xff, n * sizeof(T))); }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { cu(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); cu(cudaDeviceSynchronize()); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    std::vector<T> get() const { cu(cudaDeviceSynchronize()); std::vector<T> v(n); cu(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
struct Rng {
    unsigned s = 0x9e3779b9u;
    unsigned next() { return s = s * 1664525u + 1013904223u; }
    int below(int n) { return int((unsigned long long) (next() >> 4) * n >> 28); }
    float uni(float a, float b) { return a + (b - a) * float(next() >> 8) / 16777216.f; }
};
int checks = 0, fails = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) ++fails, std::printf("  FAIL %s\n", what.c_str());
}
// |a - b| over |b| of a whole array, and that nothing is NaN
double apart(const std::vector<float>& a, const std::vector<double>& b) {
    double d = 0, s = 0;
    for (size_t i = 0; i < b.size(); ++i) d += (a[i] - b[i]) * (a[i] - b[i]), s += b[i] * b[i];
    return std::isfinite(d) ? std::sqrt(d / (s + 1e-300)) : 1e9;
}
constexpr float LIM = 10.f;
constexpr double M4[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
double code(unsigned c) { return c & 8 ? -M4[c & 7] : M4[c & 7]; }
float half(float v) { return __half2float(__float2half(v)); }
double silu(double g) { return g / (1 + std::exp(-g)); }

// a few whole experts in the GGUF's layout and as numbers
struct Expert {
    std::vector<uint8_t> gate, up, down;   // rows of 17-byte blocks: [FF][N / 32], [FF][N / 32], [N][FF / 32]
};
std::vector<uint8_t> blocks(size_t n, Rng& g) {
    std::vector<uint8_t> h(n * 17);
    for (size_t b = 0; b < h.size(); b += 17) {
        h[b] = uint8_t(118 + g.below(6));   // 2^-9 to 2^-4, as the model's
        for (int i = 0; i < 16; i += 4) { const unsigned r = g.next() ^ g.next() >> 13; std::memcpy(&h[b + 1 + i], &r, 4); }
    }
    return h;
}
double value(const uint8_t* block, int i) { return code(i < 16 ? block[1 + i] & 15 : block[1 + i - 16] >> 4) * std::ldexp(1., int(block[0]) - 127); }

void experts(Rng& g) {
    constexpr int NE = 3;
    std::vector<Expert> ex(NE);
    for (auto& e : ex) e.gate = blocks(size_t(FF) * N / 32, g), e.up = blocks(size_t(FF) * N / 32, g), e.down = blocks(size_t(N) * FF / 32, g);
    // the pool's arena with the three among empty slots, on whatever nodes this box has
    const auto topo = fnx::cpu::topology();
    fnx::cpu::AllocOpts o;
    o.hugetlb = false, o.pack8 = true;
    fnx::cpu::ExpertShape shape;
    shape.k_in = N, shape.ff = FF, shape.n_out = N, shape.nexp = NEXP;
    fnx::cpu::NumaArena arena(shape, {topo.nodes.front(), topo.nodes.back()}, {5}, o);
    const int slot[NE] = {3, 0, 4};
    for (int e = 0; e < NE; ++e) arena.fill(0, slot[e], ex[size_t(e)].gate.data(), ex[size_t(e)].up.data(), ex[size_t(e)].down.data());

    // rows that pick them: one with every size of job, some jobs of one row
    constexpr int C = 200;
    std::vector<int> pick(size_t(C) * TOPK);
    std::vector<float> w(pick.size());
    for (int t = 0; t < C; ++t)
        for (int k = 0; k < TOPK; ++k) pick[size_t(t * TOPK + k)] = k == 0 ? 0 : k == 1 && t % 9 == 0 ? 1 : k == 2 && t == 77 ? 2 : 10 + (t * 7 + k * 31) % 300, w[size_t(t * TOPK + k)] = g.uni(.05f, .5f);
    BulkPicks p;
    p.set(pick.data(), C);
    std::vector<float> x(size_t(C) * N);
    for (auto& v : x) v = half(g.uni(-1.f, 1.f) * (g.below(50) ? .3f : 4.f));
    std::vector<uint16_t> x16(x.size());
    for (size_t i = 0; i < x.size(); ++i) { const __half h = __float2half(x[i]); std::memcpy(&x16[i], &h, 2); }
    const Dev<uint16_t> dx(x16);

    struct Part { int fb0, blocks; };
    for (const Part part : {Part{0, 72}, Part{18, 18}, Part{36, 36}, Part{7, 29}, Part{30, 12}}) {
        const int nb = part.blocks, ffs = nb * 32;
        // the reference: every pick's down output over this slice, times its weight
        std::vector<double> want(size_t(C) * N, 0.);
        for (int e = 0; e < NE; ++e) {
            std::vector<double> gw(size_t(ffs) * N), uw(gw.size()), dw(size_t(N) * ffs);
            for (int r = 0; r < ffs; ++r)
                for (int k = 0; k < N; ++k) {
                    const size_t b = (size_t(part.fb0 * 32 + r) * (N / 32) + k / 32) * 17;
                    gw[size_t(r) * N + k] = value(&ex[size_t(e)].gate[b], k % 32), uw[size_t(r) * N + k] = value(&ex[size_t(e)].up[b], k % 32);
                }
            for (int r = 0; r < N; ++r)
                for (int k = 0; k < ffs; ++k) dw[size_t(r) * ffs + k] = value(&ex[size_t(e)].down[(size_t(r) * (FF / 32) + part.fb0 + k / 32) * 17], k % 32);
#pragma omp parallel for schedule(dynamic)
            for (int j = p.at[size_t(e)]; j < p.at[size_t(e) + 1]; ++j) {
                const int q = p.pick[size_t(j)], t = q / TOPK;
                std::vector<double> h(static_cast<size_t>(ffs));
                for (int r = 0; r < ffs; ++r) {
                    double a = 0, b = 0;
                    for (int k = 0; k < N; ++k) a += gw[size_t(r) * N + k] * x[size_t(t) * N + k], b += uw[size_t(r) * N + k] * x[size_t(t) * N + k];
                    h[size_t(r)] = silu(std::min<double>(a, LIM)) * std::clamp<double>(b, -LIM, LIM) * w[size_t(q)];
                }
                for (int r = 0; r < N; ++r) {
                    double a = 0;
                    for (int k = 0; k < ffs; ++k) a += dw[size_t(r) * ffs + k] * h[size_t(k)];
#pragma omp atomic
                    want[size_t(t) * N + r] += a;
                }
            }
        }
        const size_t slice = 3 * size_t(nb) * N * 17;
        // this slice in the file's blocks, then its planes
        std::vector<uint8_t> file(slice * NE);
        for (int e = 0; e < NE; ++e) {
            uint8_t* to = &file[size_t(e) * slice];
            std::memcpy(to, &ex[size_t(e)].gate[size_t(part.fb0) * 32 * N / 32 * 17], slice / 3), std::memcpy(to + slice / 3, &ex[size_t(e)].up[size_t(part.fb0) * 32 * N / 32 * 17], slice / 3);
            for (int r = 0; r < N; ++r) std::memcpy(to + slice / 3 * 2 + size_t(r) * nb * 17, &ex[size_t(e)].down[(size_t(r) * (FF / 32) + part.fb0) * 17], size_t(nb) * 17);
        }
        const Dev<uint8_t> dfile(file);
        Dev<uint8_t> planes(slice * NE + 256 * 2 * NE), packed(slice * NE);
        std::vector<const char*> gu_file, dn_file, gu_planes, dn_planes;
        for (int e = 0; e < NE; ++e) {
            const uint8_t* from = dfile.p + size_t(e) * slice;
            uint8_t* to = planes.p + size_t(e) * ((slice + 255) / 256 * 256);
            gu_file.push_back((const char*) from), dn_file.push_back((const char*) from + slice / 3 * 2);
            gu_planes.push_back((const char*) to), dn_planes.push_back((const char*) to + slice / 3 * 2);
            mx_split_planes(from, to, slice / 3 * 2 / 17, 0), mx_split_planes(from + slice / 3 * 2, to + slice / 3 * 2, slice / 3 / 17, 0);
            // and as Stage::copied() brings it from the arena
            constexpr size_t UNIT = size_t(N) * 17;
            for (int m = 0; m < 3; ++m)
                for (int q = 0; q < arena.parts(); ++q) {
                    const int first = std::max(part.fb0, arena.b0(q)), end = std::min(part.fb0 + nb, arena.b1(q));
                    if (first < end)
                        cu(cudaMemcpy2DAsync(packed.p + size_t(e) * slice + size_t(m * nb + first - part.fb0) * UNIT, UNIT, arena.unit(q, 0, m, first - arena.b0(q), slot[e]),
                                             arena.block_stride(0, m), UNIT, size_t(end - first), cudaMemcpyHostToDevice, 0));
                }
        }
        cu(cudaDeviceSynchronize());
        {   // the arena's experts turned to planes on the card: the bytes of the file's
            Dev<uint8_t> made(planes.n);
            for (int e = 0; e < NE; ++e) {
                uint8_t* to = made.p + size_t(e) * ((slice + 255) / 256 * 256);
                mx_unpack_planes(packed.p + size_t(e) * slice, nb, to, to + slice / 3 * 2, 0);
            }
            const auto a = planes.get(), b = made.get();
            bool same = true;
            for (int e = 0; e < NE; ++e) same &= !std::memcmp(&a[size_t(e) * ((slice + 255) / 256 * 256)], &b[size_t(e) * ((slice + 255) / 256 * 256)], slice);
            check(same, "planes of the arena's experts, FF blocks " + std::to_string(part.fb0) + "+" + std::to_string(nb));
        }
        const Dev<const char*> egf(gu_file), edf(dn_file), egp(gu_planes), edp(dn_planes);
        std::vector<float> first;
        for (int form = 0; form < 3; ++form)
            for (int most : {fnx::PF_JOB, 256}) {
                std::vector<float> zero(size_t(C) * N, 0.f);
                Dev<float> bo(zero), gu(size_t(most) * 2 * ffs), partial(size_t(most) * N);
                Dev<uint16_t> h(size_t(most) * ffs);
                for (const auto& l : bulk_launches(p, w.data(), {0, 1, 2}, most, [](int i) { return i; })) {
                    const std::vector<int> n{int(l.gu.size())};
                    const Dev<int> dn_(n), row(l.row), at(l.at), item(l.item);
                    const Dev<fnx::BigJob> jg(l.gu), jd(l.dn);
                    const Dev<float> pw(l.w);
                    bulk::Experts a{nullptr, 0, egf.p, 2 * ffs, N, bulk::ExpertForm::BLOCKS}, b{nullptr, 0, edf.p, N, ffs, bulk::ExpertForm::BLOCKS};
                    if (form == 1) a.ep = egp.p, b.ep = edp.p, a.form = b.form = bulk::ExpertForm::PLANES;
                    if (form == 2) a = {packed.p, slice, nullptr, 2 * ffs, N, bulk::ExpertForm::PACKED_ROWS}, b = {packed.p + slice / 3 * 2, slice, nullptr, N, ffs, bulk::ExpertForm::PACKED_COLS};
                    bulk::experts(a, jg.p, dn_.p, n[0], dx.p, gu.p, 0);
                    bulk::swiglu(gu.p, ffs, l.picks(), pw.p, LIM, h.p, 0);
                    bulk::experts(b, jd.p, dn_.p, n[0], h.p, partial.p, 0);
                    bulk::add_items(bo.p, partial.p, row.p, at.p, item.p, int(l.row.size()), 0);
                    cu(cudaDeviceSynchronize());
                }
                const auto got = bo.get();
                const double d = apart(got, want);
                const std::string what = "experts, FF blocks " + std::to_string(part.fb0) + "+" + std::to_string(nb) + (form == 0 ? ", the file's blocks" : form == 1 ? ", planes" : ", from the arena") +
                                         ", " + std::to_string(most) + " picks a launch: " + std::to_string(d);
                check(d < 2e-3, what);
                if (form == 0) { if (first.empty()) first = got, std::printf("  %s\n", what.c_str()); }
                // the same numbers in another place: the same bits
                else if (most == fnx::PF_JOB) check(!std::memcmp(first.data(), got.data(), got.size() * 4), what + ", other bits than the file's blocks");
            }
    }
}

// The experts in UD-Q2_K_XL's i-quants (ds41_iq_bulk.cuh's tiles): a slot in VRAM and the same bytes in page-locked RAM, every value
// D (2 s + 1) v rounded to fp16 once, against the sums of those on the host; and an MXFP4 half's planes behind i-quant units
namespace iqh {
namespace iq = fnx::iq;
using iq::Kind;
constexpr int KU = N / 32;
struct Rng {
    unsigned s;
    unsigned next() { return s = s * 1664525u + 1013904223u; }
    unsigned bits() { const unsigned a = next(); return a ^ next() >> 15; }
    int below(int n) { return int((unsigned long long) (next() >> 4) * n >> 28); }
    float uni(float a, float b) { return a + (b - a) * float(next() >> 8) / 16777216.f; }
};
struct Pair { Kind gu, dn; };
constexpr Pair PAIRS[7] = {{Kind::IQ2_XS, Kind::MXFP4}, {Kind::IQ2_XXS, Kind::IQ2_XXS}, {Kind::IQ2_XXS, Kind::IQ3_XXS}, {Kind::IQ2_S, Kind::MXFP4},
                           {Kind::IQ2_S, Kind::IQ3_S},  {Kind::IQ3_XXS, Kind::IQ3_S},   {Kind::IQ3_XXS, Kind::IQ3_XXS}};
const iq::Tabs& tabs() { static const iq::Tabs t{iq2xxs_grid, iq2xs_grid, iq2s_grid, iq3xxs_grid, iq3s_grid, ksigns_iq2xs}; return t; }
#include "ds41_iq_host.hpp"
}  // namespace iqh
void iq_experts(Rng& g0) {
    iqh::Rng g{g0.next()};
    constexpr int T = 24, NE = 2;
    const auto f16 = [&](size_t n, float scale) {
        std::vector<uint16_t> v(n);
        for (auto& h : v) { const __half x = __float2half(g.uni(-1.f, 1.f) * scale); std::memcpy(&h, &x, 2); }
        return v;
    };
    const auto x16 = f16(size_t(T) * N, 1.f);
    const auto num = [](const std::vector<uint16_t>& v) { std::vector<float> f(v.size()); for (size_t i = 0; i < v.size(); ++i) { __half h; std::memcpy(&h, &v[i], 2); f[i] = __half2float(h); } return f; };
    const auto xf = num(x16);
    const Dev<uint16_t> dx(x16);
    for (const auto& p : iqh::PAIRS)
        for (const auto& [fb0, nb] : {std::pair<int, int>{0, 19}, {19, 12}, {6, 3}}) {
            const int ffs = nb * 32;
            std::vector<iqh::Expert> ex;
            for (int e = 0; e < NE; ++e) ex.push_back(iqh::expert(p, fb0, nb, g));
            const auto& s = ex[0].s;
            const size_t step = (s.bytes + 255) / 256 * 256;
            uint8_t* ram = nullptr;
            cu(cudaHostAlloc(&ram, step * NE, cudaHostAllocDefault));
            Dev<uint8_t> vram(step * NE);
            for (int e = 0; e < NE; ++e) std::memcpy(ram + e * step, ex[e].bytes.data(), s.bytes);
            cu(cudaMemcpy(vram.p, ram, step * NE, cudaMemcpyHostToDevice));
            // the weights as the tiles make them: [expert][row][column]
            std::vector<float> gu(size_t(NE) * 2 * ffs * N), dn(size_t(NE) * N * ffs);
            const auto put = [](const iqh::Unit& u, float* to) { for (int j = 0; j < 32; ++j) to[j] = half(u.D * float((j < 16 ? u.w0 : u.w1) * u.v[j])); };
#pragma omp parallel for collapse(2) schedule(dynamic)
            for (int e = 0; e < NE; ++e)
                for (int r = 0; r < 2 * ffs; ++r) {
                    const uint8_t* band = ex[e].bytes.data() + size_t(r / 32) * iqh::iq::gu_unit(p.gu, N) + size_t(r % 32 / 8) * iqh::iq::band_bytes(p.gu, N);
                    const uint8_t *rest = band + size_t(N / 32) * iqh::iq::A_BYTES, *d = rest + size_t(N / 32) * iqh::iq::rest_bytes(p.gu);
                    for (int c = 0; c < N / 32; ++c)
                        put(iqh::unit_of(p.gu, band + size_t(c) * iqh::iq::A_BYTES, rest + size_t(c) * iqh::iq::rest_bytes(p.gu), d + c / 8 * iqh::iq::D_BYTES + r % 8 * 2, r % 8), &gu[(size_t(e) * 2 * ffs + r) * N + c * 32]);
                }
#pragma omp parallel for collapse(2) schedule(dynamic)
            for (int e = 0; e < NE; ++e)
                for (int n = 0; n < N; ++n)
                    for (int b = 0; b < nb; ++b) {
                        const uint8_t* m = ex[e].bytes.data() + s.down;
                        float* to = &dn[(size_t(e) * N + n) * ffs + b * 32];
                        if (p.dn == iqh::Kind::MXFP4) {
                            const size_t at = size_t(n) * nb + b;
                            for (int j = 0; j < 32; ++j) to[j] = half(float(code(m[at * 16 + j / 2] >> 4 * (j % 2) & 15) * std::ldexp(1., int(m[size_t(N) * nb * 16 + at]) - 127)));
                            continue;
                        }
                        const uint8_t* u = m + size_t(b) * iqh::iq::dn_unit(p.dn, N);
                        const uint8_t* d = m + size_t(nb) * iqh::iq::dn_unit(p.dn, N) + size_t((fb0 + b) / 8 - fb0 / 8) * iqh::iq::d_block(p.dn, N) + size_t(n) * 2;
                        put(iqh::unit_of(p.dn, u + size_t(n / 8) * iqh::iq::A_BYTES, u + size_t(N / 8) * iqh::iq::A_BYTES + size_t(n / 8) * iqh::iq::rest_bytes(p.dn), d, n % 8), to);
                    }
            const auto h16 = f16(size_t(T) * ffs, 1.f);
            const auto hf = num(h16);
            const Dev<uint16_t> dh(h16);
            std::vector<double> want_gu(size_t(T) * 2 * ffs), want_dn(size_t(T) * N);
#pragma omp parallel for schedule(dynamic)
            for (int t = 0; t < T; ++t) {
                const int e = t % NE;
                for (int r = 0; r < 2 * ffs; ++r) { double a = 0; for (int k = 0; k < N; ++k) a += double(gu[(size_t(e) * 2 * ffs + r) * N + k]) * xf[size_t(t) * N + k]; want_gu[size_t(t) * 2 * ffs + r] = a; }
                for (int n = 0; n < N; ++n) { double a = 0; for (int k = 0; k < ffs; ++k) a += double(dn[(size_t(e) * N + n) * ffs + k]) * hf[size_t(t) * ffs + k]; want_dn[size_t(t) * N + n] = a; }
            }
            std::vector<fnx::BigJob> jobs(NE);
            for (int t = 0; t < T; ++t) { auto& j = jobs[t % NE]; j.w = t % NE, j.y[j.n] = j.out[j.n] = t, ++j.n; }
            const Dev<fnx::BigJob> dj(jobs);
            const Dev<int> nj(std::vector<int>{NE});
            std::vector<const char*> gp, dp;
            for (int e = 0; e < NE; ++e) gp.push_back((const char*) vram.p + e * step), dp.push_back(gp.back() + s.down);
            const Dev<const char*> GP(gp), DP(dp);
            std::vector<float> first_gu, first_dn;
            for (int place = 0; place < 2; ++place) {   // VRAM, RAM
                Dev<float> out_gu(size_t(T) * 2 * ffs), out_dn(size_t(T) * N);
                bulk::Experts a{place ? ram : nullptr, step, place ? nullptr : GP.p, 2 * ffs, N, bulk::ExpertForm::IQ_ROWS, p.gu, fb0};
                bulk::Experts b{place ? ram + s.down : nullptr, step, place ? nullptr : DP.p, N, ffs, bulk::ExpertForm::IQ_COLS, p.dn, fb0};
                if (p.dn == iqh::Kind::MXFP4) b.form = bulk::ExpertForm::PLANES;
                bulk::experts(a, dj.p, nj.p, NE, dx.p, out_gu.p, 0);
                bulk::experts(b, dj.p, nj.p, NE, dh.p, out_dn.p, 0);
                const auto og = out_gu.get(), od = out_dn.get();
                const double eg = apart(og, want_gu), ed = apart(od, want_dn);
                const std::string what = std::string(fnx::iq::name(p.gu)) + " / " + fnx::iq::name(p.dn) + ", FF blocks " + std::to_string(fb0) + "+" + std::to_string(nb) + (place ? ", from RAM" : ", in VRAM");
                check(eg < 2e-3, what + ": gate and up " + std::to_string(eg)), check(ed < 2e-3, what + ": down " + std::to_string(ed));
                if (!place) first_gu = og, first_dn = od;
                else check(!std::memcmp(og.data(), first_gu.data(), og.size() * 4) && !std::memcmp(od.data(), first_dn.data(), od.size() * 4), what + ", other bits than in VRAM");
            }
            cudaFreeHost(ram);
        }
    std::printf("  the i-quants' tiles: %d checks, %d failed\n", checks, fails);
}
void matrices(Rng& g) {
    // Q8_0 in the split layout through fp16 and cuBLAS, rows in strides
    constexpr int R = 1024, K = 4096, T = 33, XS = 2 * K, OS = R + 40;
    std::vector<int8_t> q(size_t(R) * K);
    std::vector<uint16_t> d(q.size() / 32);
    for (auto& v : q) v = int8_t(g.below(255) - 127);
    std::vector<double> dv(d.size());
    for (size_t i = 0; i < d.size(); ++i) { const __half h = __float2half(g.uni(1e-4f, 3e-3f)); std::memcpy(&d[i], &h, 2), dv[i] = __half2float(h); }
    std::vector<float> x(size_t(T) * XS);
    for (auto& v : x) v = g.uni(-2.f, 2.f);
    const Dev<int8_t> dq(q);
    const Dev<uint16_t> dd(d);
    const Dev<float> dx(x);
    Dev<uint16_t> w16(size_t(R) * K), x16(size_t(T) * XS);
    Dev<unsigned> err(std::vector<unsigned>{0});
    std::vector<float> none(size_t(T) * OS, -7.f);
    Dev<float> y(none);
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate");
    bulk::to_f16(dx.p, XS, XS, T, x16.p, err.p, 0);
    for (int r = 0; r < R; r += 384) {   // in slices, as a matrix larger than its room goes
        const int n = std::min(384, R - r);
        bulk::q8_f16({dq.p, dd.p}, K, r, n, w16.p, 0);
        bulk::gemm(h, w16.p, n, K, x16.p + K, XS, T, y.p + r, OS);
    }
    const auto got = y.get();
    std::vector<float> a;
    std::vector<double> b;
    bool kept = true;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < R; r += 37) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += q[size_t(r) * K + k] * dv[(size_t(r) * K + k) / 32] * x[size_t(t) * XS + K + k];
            a.push_back(got[size_t(t) * OS + r]), b.push_back(s);
        }
        for (int r = R; r < OS; ++r) kept &= got[size_t(t) * OS + r] == -7.f;
    }
    check(apart(a, b) < 1e-3, "a Q8_0 matrix as fp16: " + std::to_string(apart(a, b)));
    check(kept, "a product wrote between its rows");
    check(err.get()[0] == 0, "values inside fp16's range reported");
    const Dev<float> big(std::vector<float>{1.f, -7e4f});
    bulk::to_f16(big.p, 2, 2, 1, x16.p, err.p, 0);
    check(err.get()[0] == 2, "a value past fp16's range not reported");
    cublasDestroy(h);
}

void picks(Rng& g) {
    // route() on 48 rows, and top_experts on the logits it left
    constexpr int T = 48;
    std::vector<float> W(size_t(NEXP) * N), x(size_t(T) * N), bias(NEXP);
    for (auto& v : W) v = g.uni(-.05f, .05f);
    for (auto& v : x) v = g.uni(-1.f, 1.f);
    for (auto& v : bias) v = g.uni(-.2f, .2f);
    const Dev<float> dW(W), dx(x), db(bias);
    Dev<float> lg(size_t(T) * NEXP), tw(size_t(T) * TOPK), tw2(size_t(T) * TOPK);
    Dev<int> ti(size_t(T) * TOPK), ti2(size_t(T) * TOPK), nj(1), nc(1);
    Dev<fnx::Job> jobs(size_t(T) * TOPK);
    Dev<unsigned> gm(T), counter(std::vector<unsigned>{0});
    route({dW.p, db.p, 1.5f, nullptr}, dx.p, {lg.p, ti.p, tw.p, jobs.p, nj.p, gm.p, nc.p, counter.p}, nullptr, T, 0, NEXP, TOPK);
    top_experts(lg.p, db.p, 1.5f, T, ti2.p, tw2.p, 0);
    const auto w1 = tw.get(), w2 = tw2.get();
    check(ti.get() == ti2.get() && !std::memcmp(w1.data(), w2.data(), w1.size() * 4), "the picks and weights of route()");
}

// A sum on its way round four cards, as fp16 and as it was, and the CPU's rows read from the host's memory.
void sums(Rng& g) {
    constexpr int G = 4, n = 3 * N + 77;
    std::vector<std::vector<float>> part(G, std::vector<float>(n));
    std::vector<double> want(n, 0.);
    for (auto& p : part)
        for (int i = 0; i < n; ++i) p[size_t(i)] = std::ldexp(g.uni(-1.f, 1.f), g.below(12) - 4), want[size_t(i)] += p[size_t(i)];
    Dev<unsigned> err(std::vector<unsigned>{0});
    Dev<uint16_t> way(n), next(n);
    Dev<float> out(n);
    for (int c = 0; c + 1 < G; ++c) {
        const Dev<float> p(part[size_t(c)]);
        bulk::add_f16(next.p, p.p, c ? way.p : nullptr, size_t(n), err.p, 0);
        cu(cudaMemcpy(way.p, next.p, size_t(n) * 2, cudaMemcpyDeviceToDevice));
    }
    const Dev<float> last(part[G - 1]);
    bulk::add_to(out.p, last.p, way.p, size_t(n), 0);
    check(apart(out.get(), want) < 1e-3 && err.get()[0] == 0, "a sum of four as fp16: " + std::to_string(apart(out.get(), want)));
    const Dev<float> big(std::vector<float>{4e4f, 1.f});
    bulk::add_f16(way.p, big.p, nullptr, 2, err.p, 0);
    bulk::add_f16(next.p, big.p, way.p, 2, err.p, 0);
    check(err.get()[0] == 2, "a sum past fp16's range not reported");

    constexpr int T = 37;
    float* host = nullptr;
    cu(cudaHostAlloc(&host, size_t(T + 1) * N * sizeof(float), cudaHostAllocPortable));
    std::vector<float> base(size_t(T) * N);
    auto* const on = reinterpret_cast<unsigned char*>(host + size_t(T) * N);   // (read where they lie, too)
    for (auto& v : base) v = g.uni(-1.f, 1.f);
    for (int t = 0; t < T; ++t) {
        on[size_t(t)] = (unsigned char) (t % 3 == 1);
        for (int i = 0; i < N; ++i) host[size_t(t) * N + size_t(i)] = on[size_t(t)] ? g.uni(-1.f, 1.f) : NAN;   // (what is not marked is not read)
    }
    Dev<float> rows(base);
    bulk::add_rows(rows.p, host, on, T, 0);
    const auto got = rows.get();
    bool ok = true;
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < N; ++i) {
            const size_t at = size_t(t) * N + size_t(i);
            ok &= got[at] == (on[size_t(t)] ? base[at] + host[at] : base[at]);
        }
    check(ok, "the CPU's rows from where they lie");
    {   // all of it, then 9 rows of 1,000 words, 3,000 apart, and nothing written past them
        Dev<float> whole(size_t(T) * N), some(size_t(9) * 1000 + 1);
        cu(cudaMemset(some.p + 9000, 0, 4));
        bulk::fetch(whole.p, host, size_t(T) * N * 4, 0);
        bulk::fetch(some.p, host + 7, 4000, 0, 9, 12000);
        const auto a = whole.get(), b = some.get();
        bool same = !std::memcmp(a.data(), host, a.size() * 4) && b[9000] == 0.f;
        for (int r = 0; r < 9; ++r) same &= !std::memcmp(&b[size_t(r) * 1000], host + 7 + r * 3000, 4000);
        check(same, "host memory fetched by a kernel");
    }
    cudaFreeHost(host);
}

void rings(Rng& g) {
    using namespace fnx::ds41_attn;
    // 300 rows of a ring of 1,024 to a lane's of 256 and back: the last 256 are there
    constexpr int LONG = 1024, pos0 = 2000, C = 300;
    std::vector<float> a(size_t(LONG) * 512);
    for (auto& v : a) v = g.uni(-1.f, 1.f);
    const Dev<float> from(a);
    Dev<float> lane(size_t(256) * 512), back(size_t(LONG) * 512);
    bulk::ring_move(from.p, LONG, lane.p, 256, pos0 + C - 256, 256, 2048, 0);
    bulk::ring_move(lane.p, 256, back.p, LONG, pos0 + C - 128, 128, 2048, 0);
    const auto l = lane.get(), b = back.get();
    bool ok = true;
    for (int p = pos0 + C - 256; p < pos0 + C; ++p) ok &= !std::memcmp(&l[size_t(p % 256) * 512], &a[size_t(p % LONG) * 512], 2048);
    for (int p = pos0 + C - 128; p < pos0 + C; ++p) ok &= !std::memcmp(&b[size_t(p % LONG) * 512], &a[size_t(p % LONG) * 512], 2048);
    check(ok, "rows moved between rings");
    // records out of one lane's pages and into another's
    std::vector<uint8_t> v(size_t(4) * PAGE * sizeof(Compressed)), k(size_t(4) * PAGE * sizeof(IndexKey));
    for (auto* s : {&v, &k})
        for (auto& c : *s) c = uint8_t(g.next() >> 9);
    const Dev<uint8_t> v0(v), k0(k);
    Dev<uint8_t> v1(std::vector<uint8_t>(v.size(), 0)), k1(std::vector<uint8_t>(k.size(), 0));
    Dev<char> packed(size_t(C) * (sizeof(Compressed) + sizeof(IndexKey)));
    const auto table = [](auto* base) { std::vector<std::remove_const_t<decltype(base)>> t; for (int i = 0; i < 4; ++i) t.push_back(base + i * PAGE); return t; };
    const Dev<Compressed*> pv0(table((Compressed*) v0.p)), pv1(table((Compressed*) v1.p));
    const Dev<IndexKey*> pk0(table((IndexKey*) k0.p)), pk1(table((IndexKey*) k1.p));
    for (int ratio : {1, 2}) {
        const int first = ratio == 1 ? 130 : 131;
        bulk::records(packed.p, pv0.p, pk0.p, first, ratio, C, false, 0);
        bulk::records(packed.p, pv1.p, pk1.p, first, ratio, C, true, 0);
        const auto gv = v1.get(), gk = k1.get();
        bool same = true;
        for (int p = first; p < first + C; ++p)
            if ((p + 1) % ratio == 0) same &= !std::memcmp(&gv[size_t(p / ratio) * sizeof(Compressed)], &v[size_t(p / ratio) * sizeof(Compressed)], sizeof(Compressed)) &&
                                               !std::memcmp(&gk[size_t(p / ratio) * sizeof(IndexKey)], &k[size_t(p / ratio) * sizeof(IndexKey)], sizeof(IndexKey));
        check(same, "records at ratio " + std::to_string(ratio));
    }
    Dev<Row> rows(C);
    Dev<int> seen(C);
    bulk::rows_of(rows.p, seen.p, {(Window*) from.p, from.p, back.p, pv0.p, pk0.p}, pos0, 2, C, 0);
    const auto r = rows.get();
    const auto n = seen.get();
    ok = true;
    for (int t = 0; t < C; ++t) ok &= r[size_t(t)].pos == pos0 + t && r[size_t(t)].ring == (Window*) from.p && r[size_t(t)].raw_g == back.p && r[size_t(t)].keys == pk0.p && n[size_t(t)] == (pos0 + t + 1) / 2;
    check(ok, "a chunk's rows");
}

// The attention against the windows' (held to the reference by ds41_attn_test): queries at the start of a text, across the ring's end and
// with fewer picks than there is room for; then its speed.
void attention(Rng& g) {
    using namespace fnx::ds41_attn;
    fnx::ds41_attn::init();
    constexpr int SLOTS = 1024, HEADS = 32, PAGES = 9, DIM = fnx::ds41_attn::HD;
    std::vector<Window> ring(SLOTS);
    for (auto& w : ring) {
        for (auto& c : w.code) c = uint8_t(g.below(127) | g.below(2) << 7);
        for (auto& s : w.scale) s = int16_t(-9 + g.below(4));
    }
    std::vector<Compressed> packed(size_t(PAGES) * PAGE);
    for (auto& w : packed) {
        for (auto& c : w.code) c = uint8_t(g.below(256));
        for (auto& s : w.scale) s = uint8_t((5 + g.below(3)) << 3 | g.below(8));
    }
    const Dev<Window> dring(ring);
    const Dev<Compressed> dpacked(packed);
    std::vector<Compressed*> table;
    for (int i = 0; i < PAGES; ++i) table.push_back(dpacked.p + i * PAGE);
    const Dev<Compressed*> dtable(table);
    std::vector<float> sinks(HEADS);
    for (auto& v : sinks) v = g.uni(-3.f, 6.f);
    const Dev<float> dsinks(sinks);
    for (int ratio : {0, 1, 2}) {
        const std::vector<int> at{0, 1, 14, 31, 32, 63, 126, 127, 128, 300, 511, 512, 1000, 1023, 1024, 1100, 1500, 2047, 2048, 2300};
        const int T = int(at.size());
        std::vector<Row> rows;
        std::vector<int> picks(size_t(T) * TOP, -1);
        std::vector<float> q(size_t(T) * HEADS * DIM);
        for (auto& v : q) v = g.uni(-3.f, 3.f);
        for (int t = 0; t < T; ++t) {
            Row r{};
            r.pos = at[size_t(t)], r.ring = dring.p, r.compressed = dtable.p;
            rows.push_back(r);
            if (!ratio) continue;
            const int seen = (r.pos + 1) / ratio, want = t % 3 == 2 ? std::min(seen, 40) : std::min(seen, int(TOP));
            std::vector<int> ids(static_cast<size_t>(seen));
            std::iota(ids.begin(), ids.end(), 0);
            for (int i = 0; i < want; ++i) std::swap(ids[size_t(i)], ids[size_t(i + g.below(seen - i))]);
            std::sort(ids.begin(), ids.begin() + want);
            std::copy(ids.begin(), ids.begin() + want, picks.begin() + long(t) * TOP);
        }
        const Dev<Row> drows(rows);
        const Dev<int> dpicks(picks);
        const Dev<float> dq(q);
        Dev<float> part(part_floats(T, HEADS / 8)), a(q.size()), b(q.size());
        fnx::ds41_attn::attention(dq.p, dsinks.p, drows.p, SLOTS, ratio, ratio ? dpicks.p : nullptr, part.p, a.p, HEADS / 8, T, 0);
        attention_many(dq.p, dsinks.p, drows.p, SLOTS, ratio, ratio ? dpicks.p : nullptr, b.p, HEADS, T, 0);
        // and as a window has it, the keys split over ten blocks (FNX_DS41_ATTN_MMA)
        Dev<float> split(q.size());
        set_fast(true), set_mma(true);
        fnx::ds41_attn::attention(dq.p, dsinks.p, drows.p, SLOTS, ratio, ratio ? dpicks.p : nullptr, part.p, split.p, HEADS / 8, T, 0);
        set_fast(false), set_mma(false);
        const auto x = a.get(), y = b.get(), z = split.get();
        {
            std::vector<double> want(x.begin(), x.end());
            check(apart(z, want) < 3e-3, "attention at ratio " + std::to_string(ratio) + " in ten blocks: " + std::to_string(apart(z, want)));
        }
        double worst = 0;
        for (int t = 0; t < T; ++t) {
            const size_t n = size_t(HEADS) * DIM;
            const std::vector<float> yt(y.begin() + long(t * n), y.begin() + long((t + 1) * n));
            const std::vector<double> xt(x.begin() + long(t * n), x.begin() + long((t + 1) * n));
            const double d = apart(yt, xt);
            worst = std::max(worst, d);
            check(d < 3e-3, "attention at ratio " + std::to_string(ratio) + ", position " + std::to_string(at[size_t(t)]) + ": " + std::to_string(d));
        }
        std::printf("  attention at ratio %d: at most %.2g apart from the windows'\n", ratio, worst);
        // 1,024 queries of a full window and 512 picks
        const int C = 1024;
        std::vector<Row> many(size_t(C), rows.back());
        std::vector<int> all;
        for (int t = 0; t < C; ++t) all.insert(all.end(), picks.end() - TOP, picks.end());
        const Dev<Row> dm(many);
        const Dev<int> da(all);
        for (const int heads : {16, 32}) {
            Dev<float> big(size_t(C) * size_t(heads) * DIM), to(size_t(C) * size_t(heads) * DIM), parts(part_floats(64, heads / 8));
            cu(cudaMemset(big.p, 0, big.n * 4));
            double ms[2] = {1e9, 1e9};
            for (int rep = 0; rep < 3; ++rep)
                for (int way = 0; way < 2; ++way) {
                    cu(cudaDeviceSynchronize());
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int t = 0; t < C; t += 64) {
                        const size_t at_ = size_t(t) * size_t(heads) * DIM;
                        const int* p = ratio ? da.p + size_t(t) * TOP : nullptr;
                        set_fast(true);
                        if (way) attention_many(big.p + at_, dsinks.p, dm.p + t, SLOTS, ratio, p, to.p + at_, heads, 64, 0);
                        else fnx::ds41_attn::attention(big.p + at_, dsinks.p, dm.p + t, SLOTS, ratio, p, parts.p, to.p + at_, heads / 8, 64, 0);
                        set_fast(false);
                    }
                    cu(cudaDeviceSynchronize());
                    ms[way] = std::min(ms[way], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
            {   // a window's: how long one launch takes, a hundred in a row
                std::string line = "  " + std::to_string(heads) + " heads, ratio " + std::to_string(ratio) + ", a window of";
                for (const int rows_ : {1, 3, 6, 16, 32}) {
                    double us[2];
                    for (int way = 0; way < 2; ++way) {
                        set_fast(true), set_mma(way == 1);
                        cu(cudaDeviceSynchronize());
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < 100; ++i) fnx::ds41_attn::attention(big.p, dsinks.p, dm.p, SLOTS, ratio, ratio ? da.p : nullptr, parts.p, to.p, heads / 8, rows_, 0);
                        cu(cudaDeviceSynchronize());
                        us[way] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100;
                        set_fast(false), set_mma(false);
                    }
                    char text[80];
                    std::snprintf(text, sizeof text, " %d: %.0f us, on the tensor cores %.0f;", rows_, us[0], us[1]);
                    line += text;
                }
                std::printf("%s\n", line.c_str());
            }
            std::printf("  %d queries, %d heads, ratio %d: the windows' fast attention %.2f us a query, on the tensor cores %.2f\n", C, heads, ratio, ms[0] * 1e3 / C, ms[1] * 1e3 / C);
        }
    }
}

// what a chunk's experts take on a card: 2,048 rows on 120 experts as a layer's picks fall, a few with hundreds of rows
__global__ void k_bits(unsigned* p, size_t words) {   // any bits: every table entry of the i-quants, any scale
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += size_t(gridDim.x) * blockDim.x) {
        unsigned x = unsigned(i) * 0x9e3779b1u ^ unsigned(i >> 32);
        x ^= x >> 15, x *= 0x85ebca6bu, x ^= x >> 13, x *= 0xc2b2ae35u, x ^= x >> 16;
        p[i] = x;
    }
}
// A chunk's experts in MXFP4's planes, then in each pair of UD-Q2_K_XL's kinds, the same jobs over random bits: a chunk of a long read on the hot
// experts, and a short read on all of them, some four rows each, whose time is mostly the weights' tiles
void speed(Rng& g) {
    using iqh::Kind;
    struct Read { int rows, experts, reps; };
    for (const Read read : {Read{2048, 120, 3}, Read{192, 384, 15}})
    for (int ffs : {832, 320, 928, 1152}) {
        const int nb = ffs / 32, C = read.rows, NE = read.experts;
        const size_t most = (3 * size_t(ffs) * N / 32 * 17 + 255) / 256 * 256;   // MXFP4's slot, the largest
        Dev<uint8_t> w(most * NE);
        k_bits<<<1280, 256>>>(reinterpret_cast<unsigned*>(w.p), w.n / 4);
        cu(cudaDeviceSynchronize());
        std::vector<int> pick(size_t(C) * TOPK);
        std::vector<float> pw(pick.size(), .2f);
        for (int t = 0; t < C; ++t)
            for (int k = 0; k < TOPK; ++k) { const float u = g.uni(0.f, 1.f); pick[size_t(t * TOPK + k)] = std::min(NE - 1, int(NE * u * u * u)); }
        // (a row may meet an expert twice here; nothing measured depends on it)
        BulkPicks p;
        p.set(pick.data(), C);
        int met = 0;
        for (int e = 0; e < NE; ++e) met += p.at[size_t(e) + 1] > p.at[size_t(e)];
        std::vector<int> all(NE);
        std::iota(all.begin(), all.end(), 0);
        const auto launches = bulk_launches(p, pw.data(), all, 2048, [](int i) { return i; });
        Dev<uint16_t> x(size_t(C) * N), h(size_t(2048) * ffs);
        Dev<float> gu(size_t(2048) * 2 * ffs), part(size_t(2048) * N), bo(size_t(C) * N);
        cu(cudaMemset(x.p, 0x2e, x.n * 2));
        double mx = 0;
        for (int way = -1; way < 7; ++way) {   // -1: MXFP4 in its planes
            const iqh::Pair kinds = way < 0 ? iqh::Pair{Kind::MXFP4, Kind::MXFP4} : iqh::PAIRS[way];
            const auto s = fnx::iq::slot(kinds.gu, kinds.dn, 0, nb, N, N);
            const size_t down = way < 0 ? size_t(2 * ffs) * N / 32 * 17 : s.down;
            std::vector<const char*> eg, ed;
            for (int e = 0; e < NE; ++e) eg.push_back((const char*) w.p + size_t(e) * most), ed.push_back(eg.back() + down);
            const Dev<const char*> dg(eg), dd(ed);
            const auto planes = bulk::ExpertForm::PLANES;
            const bulk::Experts gu_{nullptr, 0, dg.p, 2 * ffs, N, way < 0 ? planes : bulk::ExpertForm::IQ_ROWS, kinds.gu, 0};
            const bulk::Experts dn_{nullptr, 0, dd.p, N, ffs, kinds.dn == Kind::MXFP4 ? planes : bulk::ExpertForm::IQ_COLS, kinds.dn, 0};
            std::vector<double> took;
            for (int rep = 0; rep < read.reps; ++rep) {
                std::vector<std::unique_ptr<Dev<int>>> ints;
                std::vector<std::unique_ptr<Dev<fnx::BigJob>>> jobs;
                std::vector<std::unique_ptr<Dev<float>>> ws;
                for (const auto& l : launches) {
                    ints.push_back(std::make_unique<Dev<int>>(std::vector<int>{int(l.gu.size())}));
                    for (const auto* v : {&l.row, &l.at, &l.item}) ints.push_back(std::make_unique<Dev<int>>(*v));
                    for (const auto* v : {&l.gu, &l.dn}) jobs.push_back(std::make_unique<Dev<fnx::BigJob>>(*v));
                    ws.push_back(std::make_unique<Dev<float>>(l.w));
                }
                cu(cudaDeviceSynchronize());
                const auto t0 = std::chrono::steady_clock::now();
                for (size_t i = 0; i < launches.size(); ++i) {
                    const auto& l = launches[i];
                    bulk::experts(gu_, jobs[2 * i]->p, ints[4 * i]->p, int(l.gu.size()), x.p, gu.p, 0);
                    bulk::swiglu(gu.p, ffs, l.picks(), ws[i]->p, LIM, h.p, 0);
                    bulk::experts(dn_, jobs[2 * i + 1]->p, ints[4 * i]->p, int(l.gu.size()), h.p, part.p, 0);
                    bulk::add_items(bo.p, part.p, ints[4 * i + 1]->p, ints[4 * i + 2]->p, ints[4 * i + 3]->p, int(l.row.size()), 0);
                }
                cu(cudaDeviceSynchronize());
                took.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(took.begin(), took.end());
            const double ms = took[took.size() / 2];
            if (way < 0) mx = ms;
            std::printf("  %d rows on %d experts of %d FF values, %s: %.2f ms, %.2f us a row, %.1f T products/s, %.2f of MXFP4's time\n", C, met, ffs,
                        way < 0 ? "MXFP4" : (std::string(fnx::iq::name(kinds.gu)) + " / " + fnx::iq::name(kinds.dn)).c_str(), ms, ms * 1e3 / C, double(C) * TOPK * 3 * ffs * N / ms / 1e9, ms / mx);
        }
    }
}
}  // namespace

int main() {
    try {
        Rng g;
        experts(g);
        iq_experts(g);
        matrices(g);
        picks(g);
        sums(g);
        rings(g);
        attention(g);
        speed(g);
    } catch (const std::exception& e) {
        std::printf("ds41_bulk_test: %s\n", e.what());
        return 1;
    }
    std::printf("ds41_bulk_test: %d checks, %d failed\n", checks, fails);
    return fails ? 1 : 0;
}
