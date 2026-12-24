// FNX_DS41_SHORT_JOBS (src/ds41_moe_short.cuh) against k_moe_mma, on one card and without a model: every byte (check), then times by turns (time) for the jobs of recorded reads.
#include "../src/ds41_bulk_kernels.cu"
#include "../src/ds41_bulk_plan.hpp"
#include "ds41_tries_test.hpp"
#include <memory>

using namespace tries;
using namespace fnx;
namespace K = fnx::ds41;
namespace B = fnx::ds41::bulk;
namespace {
// `count` experts' slices of one matrix, any codes, scales as the model's: in the two planes, or in the arena's groups of eight rows
struct Slab {
    int rows, cols;
    B::ExpertForm form;
    size_t stride;
    Buf<uint8_t> w;
    static std::vector<uint8_t> make(int rows, int cols, B::ExpertForm form, int count) {
        const size_t blocks = size_t(rows) * cols / 32;
        auto v = any_bytes<uint8_t>(blocks * 17 * size_t(count));
        for (int e = 0; e < count; ++e) {
            uint8_t* p = v.data() + blocks * 17 * size_t(e);
            for (size_t b = 0; b < blocks; ++b) p[form == B::ExpertForm::PLANES ? blocks * 16 + b : b / 8 * 136 + b % 8] = uint8_t(b % 97 == 5 ? 0 : 118 + rng() % 6);
        }
        return v;
    }
    Slab(int r, int c, B::ExpertForm f, int count) : rows(r), cols(c), form(f), stride(size_t(r) * c / 32 * 17), w(make(r, c, f, count)) {}
    B::Experts experts() const { return {w.p, stride, nullptr, rows, cols, form}; }
};
struct Jobs {
    Buf<BigJob> all;
    Buf<int> count, longs;
    K::BulkSizes size;
    int n, picks = 0;
    static std::vector<BigJob> make(const std::vector<int>& of, int experts, int rows) {   // of: each job's rows
        std::vector<BigJob> v;
        int place = 0;
        for (size_t i = 0; i < of.size(); ++i) {
            BigJob j{};
            j.w = int(i * 7 % size_t(experts)), j.n = of[i];
            for (int k = 0; k < j.n; ++k) j.y[k] = int(rng() % unsigned(rows)), j.out[k] = place++;
            for (int k = j.n; k < PF_JOB; ++k) j.y[k] = -1000000, j.out[k] = -1000000;   // (nobody may look)
            v.push_back(j);
        }
        return v;
    }
    static K::BulkLaunch sorted(std::vector<BigJob> v, K::BulkSizes& s) { K::BulkLaunch l; l.gu = v, l.dn = std::move(v), s = K::bulk_by_size(l); return l; }
    Jobs(const std::vector<BigJob>& v, K::BulkSizes s = {}) : all(v), count(std::vector<int>{int(v.size())}), longs(std::vector<int>{s.longs}), size(s), n(int(v.size())) { for (const auto& j : v) picks += j.n; }
};
void today(const Slab& w, const Jobs& j, const Buf<uint16_t>& x, Buf<float>& out, cudaStream_t st) { B::experts(w.experts(), j.all.p, j.count.p, j.n, x.p, out.p, st); }
void by_size(const Slab& w, const Jobs& j, const Buf<uint16_t>& x, Buf<float>& out, cudaStream_t st) {   // (Bulk's launch)
    const auto& s = j.size;
    if (s.longs) B::experts(w.experts(), j.all.p, j.longs.p, s.longs, x.p, out.p, st);
    if (s.middle) B::experts_short(w.experts(), j.all.p + s.longs, s.middle, 2, x.p, out.p, st);
    if (s.shorts) B::experts_short(w.experts(), j.all.p + s.longs + s.middle, s.shorts, 1, x.p, out.p, st);
}
std::vector<uint16_t> rows_f16(int rows, int cols) {
    std::vector<uint16_t> v(size_t(rows) * cols);
    std::normal_distribution<float> d(0, .4f);
    for (auto& x : v) { const __half h = __float2half(rng() % 40 ? d(rng) : rng() % 3 ? 0.f : 30.f * d(rng)); std::memcpy(&x, &h, 2); }
    return v;
}
void bytes_same(cudaStream_t st) {
    constexpr int ROWS = 64, EXPERTS = 5;
    for (const auto form : {B::ExpertForm::PLANES, B::ExpertForm::PACKED_ROWS, B::ExpertForm::PACKED_COLS})
        for (const int nb : {10, 12, 18, 19, 26, 29, 72})
            for (const bool down : {false, true}) {
                if (form == B::ExpertForm::PACKED_ROWS ? down : form == B::ExpertForm::PACKED_COLS && !down) continue;   // (gate and up lie by rows there, down by columns)
                const int ffs = nb * 32, cols = down ? ffs : N, rows = down ? N : 2 * ffs;
                const Slab w(rows, cols, form, EXPERTS);
                const Buf<uint16_t> x(rows_f16(ROWS, cols));
                const std::string at = "layout " + std::to_string(int(form)) + ", " + std::to_string(nb) + " blocks, " + (down ? "down" : "gate and up");
                const auto compare_jobs = [&](const std::vector<int>& of, int tiles, const std::string& what) {
                    K::BulkSizes s;
                    const auto v = Jobs::make(of, EXPERTS, ROWS);
                    const Jobs a(v), b(Jobs::sorted(v, s).gu, s);
                    Buf<float> o0(size_t(a.picks + 2) * rows), o1(o0.n);
                    today(w, a, x, o0, st);
                    if (tiles) B::experts_short(w.experts(), a.all.p, a.n, tiles, x.p, o1.p, st);
                    else by_size(w, b, x, o1, st);
                    ck(cudaStreamSynchronize(st)), same(o0, o1, at + ", " + what);
                    o1.zero(), K::set_tries(K::TRY_WHOLE_LINES), today(w, a, x, o1, st), K::set_tries(0);
                    ck(cudaStreamSynchronize(st)), same(o0, o1, at + ", " + what + ": k_moe_mma with another reading");
                };
                compare_jobs({1, 2, 3, 4, 5, 6, 7, 8}, 1, "jobs of 1 to 8 rows");
                compare_jobs({1, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 2, "jobs of up to 16 rows by two tiles");
                compare_jobs({3, 64, 1, 17, 8, 9, 2, 33, 1, 16, 5, 32, 8, 12, 31, 1, 64, 10, 4, 15}, 0, "all sizes, by size");
                compare_jobs({64, 40, 2, 20, 8}, 0, "two short ones, which stay with the others");
                compare_jobs({9, 2, 13, 30, 8, 16}, 0, "short ones by two tiles");
            }
}
// the jobs that the experts in VRAM have in a layer of a read, by their rows: 1, 2 .. 8, then 9 to 16, 17 to 32, 33 to 63 and 64 (means over two recorded sessions; longer reads are neighbouring ones together)
struct Mix { int rows; double n[12]; };
const Mix MIXES[] = {{96, {18.5, 11.6, 8.3, 6.2, 4.6, 3.5, 2.7, 2.2, 8.7, 4.9, 1.8, .4}}, {160, {16.7, 10.8, 8.3, 6.6, 5.3, 4.3, 3.7, 3.0, 13.0, 8.0, 4.0, 1.8}}, {512, {6.6, 9.9, 5.7, 6.1, 4.3, 4.7, 3.5, 3.6, 18.9, 17.5, 13.3, 16.1}},
                     {1024, {3.4, 8.4, 3.5, 5.5, 3.2, 4.7, 2.9, 3.6, 20.1, 24.2, 22.9, 44.5}}, {4096, {1.7, 6.1, 1.7, 4.8, 1.9, 3.8, 1.6, 3.6, 17.6, 28.4, 43.2, 255.8}}};
std::vector<int> draw(const Mix& m, int most = 64) {
    std::vector<int> v;
    double left = 0;
    for (int k = 0; k < 12; ++k)
        for (left += m.n[k]; left >= 1; --left) {
            const int n = k < 8 ? k + 1 : k == 8 ? 9 + int(rng() % 8) : k == 9 ? 17 + int(rng() % 16) : k == 10 ? 33 + int(rng() % 31) : 64;
            if (n <= most) v.push_back(n);
        }
    std::shuffle(v.begin(), v.end(), rng);   // (by expert, not by size)
    return v;
}
void times(cudaStream_t st) {
    Other other;
    constexpr int EXPERTS = 40, ROWS = 4096;
    for (const int nb : {26, 10}) {   // the widest and the narrowest slice of the first stage
        const int ffs = nb * 32;
        const Slab gu(2 * ffs, N, B::ExpertForm::PLANES, EXPERTS), dn(N, ffs, B::ExpertForm::PLANES, EXPERTS);
        const Buf<uint16_t> x(rows_f16(ROWS, N)), h(rows_f16(ROWS, ffs));
        std::printf("FNX_DS41_SHORT_JOBS, %d blocks\n", nb);
        for (const int n : {1, 4, 8, 16}) {   // 60 jobs of one size: what a job costs
            const Jobs j(Jobs::make(std::vector<int>(60, n), EXPERTS, ROWS));
            Buf<float> a(size_t(j.picks) * 2 * ffs), b(size_t(j.picks) * N);
            for (const int tiles : {1, 2}) {
                if (n > 8 * tiles) continue;
                compare<4, 5>(st, other, "60 jobs of " + std::to_string(n) + ", gate up, " + std::to_string(tiles) + " tile", n, [&](bool fresh) { fresh ? B::experts_short(gu.experts(), j.all.p, j.n, tiles, x.p, a.p, st) : today(gu, j, x, a, st); });
                compare<4, 5>(st, other, "60 jobs of " + std::to_string(n) + ", down, " + std::to_string(tiles) + " tile", n, [&](bool fresh) { fresh ? B::experts_short(dn.experts(), j.all.p, j.n, tiles, h.p, b.p, st) : today(dn, j, h, b, st); });
            }
        }
        for (const Mix& m : MIXES)
            for (const bool alone : {true, false}) {   // the short jobs of a layer, up to 8 rows; then all of its jobs, by size
                const auto v = Jobs::make(draw(m, alone ? 8 : 64), EXPERTS, std::min(ROWS, m.rows));
                K::BulkSizes s;
                const Jobs a(v), b(Jobs::sorted(v, s).gu, s);
                Buf<float> o(size_t(a.picks) * std::max(N, 2 * ffs));
                const std::string name = std::string(alone ? "short jobs of " : "all jobs of ") + std::to_string(m.rows) + " rows, " + std::to_string(a.n) + " jobs";
                Pair both;
                both.add(compare<3, 5>(st, other, name + ", gu", m.rows, [&](bool fresh) { fresh ? by_size(gu, b, x, o, st) : today(gu, a, x, o, st); }), 1);
                both.add(compare<3, 5>(st, other, name + ", down", m.rows, [&](bool fresh) { fresh ? by_size(dn, b, h, o, st) : today(dn, a, h, o, st); }), 1);
                a_check((std::string(alone ? "SHORT " : "LAYER ") + std::to_string(nb) + " blocks").c_str(), m.rows, both);
                if (alone) continue;
                for (const bool sizes : {false, true}) {   // the other reading for k_moe_mma, alone and with the short jobs in kernels of their own
                    Pair lines;
                    const auto with = [&](const Slab& w, const Buf<uint16_t>& in, bool fresh) {
                        K::set_tries(fresh ? unsigned(K::TRY_WHOLE_LINES) : 0u);
                        fresh && sizes ? by_size(w, b, in, o, st) : today(w, a, in, o, st);
                        K::set_tries(0);
                    };
                    const std::string how = sizes ? ", both" : ", whole lines";
                    lines.add(compare<3, 5>(st, other, name + how + ", gu", m.rows, [&](bool fresh) { with(gu, x, fresh); }), 1);
                    lines.add(compare<3, 5>(st, other, name + how + ", down", m.rows, [&](bool fresh) { with(dn, h, fresh); }), 1);
                    a_check((std::string(sizes ? "BOTH " : "LINES ") + std::to_string(nb) + " blocks").c_str(), m.rows, lines);
                }
            }
    }
    // copied experts, a card's quarter as the arena packs it, few at a time
    const Slab gu(2 * 18 * 32, N, B::ExpertForm::PACKED_ROWS, 4), dn(N, 18 * 32, B::ExpertForm::PACKED_COLS, 4);
    const Buf<uint16_t> x(rows_f16(512, N)), h(rows_f16(512, 18 * 32));
    for (const int n : {2, 8, 16}) {
        K::BulkSizes s;
        const auto v = Jobs::make(std::vector<int>(4, n), 4, 512);
        const Jobs a(v), b(Jobs::sorted(v, s).gu, s);
        Buf<float> o(size_t(a.picks) * N);
        compare(st, other, "4 copied experts, gate and up", n, [&](bool fresh) { fresh ? by_size(gu, b, x, o, st) : today(gu, a, x, o, st); });
        compare(st, other, "4 copied experts, down", n, [&](bool fresh) { fresh ? by_size(dn, b, h, o, st) : today(dn, a, h, o, st); });
    }
}
// How many blocks an SM works on at a time, by the shared memory that a launch asks for: each block goes along 64 rows of a matrix, a sector of 32 bytes of each a step, so twice the blocks are twice
// the places in memory that are read by turns. us of 60 jobs, for k_moe_mma (0) and k_moe_short with one and two tiles, at up to 1, 2 .. blocks
void sweep(cudaStream_t st) {
    constexpr int EXPERTS = 40, ROWS = 4096, MOST[] = {1, 2, 3, 4, 5, 6, 8, 12};
    const auto room = [](int blocks) { return size_t(96 * 1024 / blocks - 1024) / 256 * 256; };
    ck(cudaFuncSetAttribute((k_moe_mma<T_MX_PLANES, MM_BM>), cudaFuncAttributeMaxDynamicSharedMemorySize, 95 * 1024));
    ck(cudaFuncSetAttribute((k_moe_short<T_MX_PLANES, 1>), cudaFuncAttributeMaxDynamicSharedMemorySize, 95 * 1024));
    ck(cudaFuncSetAttribute((k_moe_short<T_MX_PLANES, 2>), cudaFuncAttributeMaxDynamicSharedMemorySize, 95 * 1024));
    ck(cudaFuncSetAttribute((k_moe_short<T_MX_PLANES, 1, 4>), cudaFuncAttributeMaxDynamicSharedMemorySize, 95 * 1024));
    ck(cudaFuncSetAttribute((k_moe_short<T_MX_PLANES, 2, 4>), cudaFuncAttributeMaxDynamicSharedMemorySize, 95 * 1024));
    ck(cudaFuncSetAttribute((k_moe_mma<T_MX_PLANES, MM_BM, 4>), cudaFuncAttributeMaxDynamicSharedMemorySize, 95 * 1024));
    int fit[6];
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit[5], k_moe_mma<T_MX_PLANES, MM_BM, 4>, MM_THREADS, mm_smem<MM_BM>()));
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit[0], k_moe_mma<T_MX_PLANES, MM_BM>, MM_THREADS, mm_smem<MM_BM>()));
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit[1], k_moe_short<T_MX_PLANES, 1>, MM_THREADS, short_smem<1>()));
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit[2], k_moe_short<T_MX_PLANES, 2>, MM_THREADS, short_smem<2>()));
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit[3], k_moe_short<T_MX_PLANES, 1, 4>, MM_THREADS, short_smem<1>()));
    ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit[4], k_moe_short<T_MX_PLANES, 2, 4>, MM_THREADS, short_smem<2>()));
    std::printf("blocks an SM has room for: k_moe_mma %d, k_moe_short %d with one tile, %d with two; %d and %d with four steps at once, k_moe_mma %d\n", fit[0], fit[1], fit[2], fit[3], fit[4], fit[5]);
    for (const int nb : {26, 10, 29}) {
        const int ffs = nb * 32;
        const Slab gu(2 * ffs, N, B::ExpertForm::PLANES, EXPERTS), dn(N, ffs, B::ExpertForm::PLANES, EXPERTS);
        const Buf<uint16_t> x(rows_f16(ROWS, N)), h(rows_f16(ROWS, ffs));
        for (const bool down : {false, true})
            for (const int n : {1, 8, 16, 64}) {
                const Slab& w = down ? dn : gu;
                const Jobs j(Jobs::make(std::vector<int>(60, n), EXPERTS, ROWS));
                Buf<float> o(size_t(j.picks) * w.rows);
                const MoeW m{(const char*) w.w.p, w.stride, size_t(w.cols) / 2, w.rows, w.cols, nullptr};
                const auto* in = reinterpret_cast<const __half*>(down ? h.p : x.p);
                const dim3 grid((w.rows + MM_BM - 1) / MM_BM, j.n);
                std::vector<float> today_out;
                for (const int way : {0, 5, 1, 3, 2, 4}) {
                    if (((way == 1 || way == 3) && n > 8) || (way && way < 5 && n > 16)) continue;
                    const size_t least = way == 0 || way == 5 ? mm_smem<MM_BM>() : way % 2 ? short_smem<1>() : short_smem<2>();
                    std::string line;
                    std::vector<std::pair<int, std::unique_ptr<Graph>>> g;
                    for (const int blocks : MOST) {
                        if (blocks > fit[way]) continue;
                        const size_t sm = std::max(least, room(blocks));
                        g.emplace_back(blocks, std::make_unique<Graph>(st, [&] {
                            for (int i = 0; i < 2; ++i)
                                if (way == 0) k_moe_mma<T_MX_PLANES, MM_BM><<<grid, MM_THREADS, sm, st>>>(m, j.all.p, j.count.p, in, w.cols, o.p);
                                else if (way == 5) k_moe_mma<T_MX_PLANES, MM_BM, 4><<<grid, MM_THREADS, sm, st>>>(m, j.all.p, j.count.p, in, w.cols, o.p);
                                else if (way == 1) k_moe_short<T_MX_PLANES, 1><<<grid, MM_THREADS, sm, st>>>(m, j.all.p, in, w.cols, o.p);
                                else if (way == 2) k_moe_short<T_MX_PLANES, 2><<<grid, MM_THREADS, sm, st>>>(m, j.all.p, in, w.cols, o.p);
                                else if (way == 3) k_moe_short<T_MX_PLANES, 1, 4><<<grid, MM_THREADS, sm, st>>>(m, j.all.p, in, w.cols, o.p);
                                else k_moe_short<T_MX_PLANES, 2, 4><<<grid, MM_THREADS, sm, st>>>(m, j.all.p, in, w.cols, o.p);
                        }));
                    }
                    std::vector<double> us(g.size(), 0);
                    for (size_t i = 0; i < g.size(); ++i) us[i] += g[i].second->us(st, 3) / 4;
                    for (size_t i = g.size(); i-- > 0;) us[i] += g[i].second->us(st, 3) / 4;   // (there and back)
                    {   // (and the same bytes, whatever the way)
                        const auto got = o.get();
                        if (!way) today_out = got;
                        else same(today_out, got, "the sweep's outputs");
                    }
                    for (size_t i = 0; i < g.size(); ++i) { char s[32]; std::snprintf(s, sizeof s, "  %d: %.0f", g[i].first, us[i]); line += s; }
                    std::printf("SWEEP %d blocks, %s, 60 jobs of %-2d, %s:%s\n", nb, down ? "down       " : "gate and up", n, way == 0 ? "k_moe_mma  " : way == 5 ? "k_moe_mma, 4 steps" : way == 1 ? "short, 1 tile" : way == 2 ? "short, 2 tiles" : way == 3 ? "short, 1 tile, 4 steps" : "short, 2 tiles, 4 steps", line.c_str());
                    std::fflush(stdout);
                }
            }
    }
}
}  // namespace
int main(int argc, char** argv) {
    try {
        const std::string what = argc > 1 ? argv[1] : "check";
        if ((argc != 2 && argc != 1 && argc != 10) || (what != "check" && what != "time" && what != "sweep")) throw std::runtime_error("usage: ds41_tries_bulk_test [check|time|sweep] [steps and blocks for short jobs by rows, by columns, for the others by rows, by columns]");
        cudaStream_t st;
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        if (argc == 10) {
            Reading* const of[] = {&SHORT_ROWS, &SHORT_COLS, &LONG_ROWS, &LONG_COLS};
            for (int i = 0; i < 4; ++i) *of[i] = {std::atoi(argv[2 + 2 * i]), std::atoi(argv[3 + 2 * i])};
        }
        std::printf("steps fetched together and blocks an SM: short jobs, gate and up %d %d, down %d %d; k_moe_mma's %d %d, %d %d\n", SHORT_ROWS.steps, SHORT_ROWS.blocks, SHORT_COLS.steps, SHORT_COLS.blocks,
                    LONG_ROWS.steps, LONG_ROWS.blocks, LONG_COLS.steps, LONG_COLS.blocks);
        Parts part;
        if (what == "check") part("short jobs", [&] { bytes_same(st); });
        else if (what == "sweep") part("sweep", [&] { sweep(st); });
        else part("times", [&] { times(st); });
        ck(cudaStreamDestroy(st));
        std::printf("ds41_tries_bulk_test %s: %s\n", what.c_str(), part.failed ? "FAILED" : "PASS");
        return part.failed;
    } catch (const std::exception& e) {
        std::printf("ds41_tries_bulk_test: FAILED: %s\n", e.what());
        return 2;
    }
}
