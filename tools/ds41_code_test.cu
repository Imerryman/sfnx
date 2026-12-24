// What a kernel costs for coming after others: a window's larger kernels each over and over, and one after the other as a layer has them, on one card and
// without a model. A layer runs through 280 KB of code with one row and 408 KB with six (ds41_kernels.o, ds41_attn.o), an SM keeps 128 KB of it, and the
// weights a layer reads pass the rest out of the L2: alone in a loop a kernel finds its code there, in a window it may not. Prints, checks nothing.
#include "../src/ds41_attn.hpp"
#include "../src/ds41_kernels.hpp"
#include "../src/ds41_weights.cuh"
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace fnx;
namespace da = fnx::ds41_attn;
namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
std::mt19937 rng(7);
template <class T> struct Buf {
    T* p = nullptr;
    size_t n = 0;
    explicit Buf(size_t count) : n(count) { ck(cudaMalloc(&p, n * sizeof(T))), ck(cudaMemset(p, 0, n * sizeof(T))), ck(cudaDeviceSynchronize()); }
    Buf(size_t count, float scale) : Buf(count) {
        std::normal_distribution<float> d(0, scale);
        std::vector<T> v(n);
        for (auto& x : v) x = T(d(rng));
        ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)), ck(cudaDeviceSynchronize());
    }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
};
double graph_us(cudaStream_t st, int reps, const std::function<void()>& body) {
    cudaGraph_t g;
    cudaGraphExec_t x;
    cudaEvent_t a, b;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    body();
    ck(cudaStreamEndCapture(st, &g)), ck(cudaGraphInstantiate(&x, g, 0)), ck(cudaEventCreate(&a)), ck(cudaEventCreate(&b));
    for (int i = 0; i < 2; ++i) ck(cudaGraphLaunch(x, st));
    ck(cudaEventRecord(a, st));
    for (int i = 0; i < reps; ++i) ck(cudaGraphLaunch(x, st));
    ck(cudaEventRecord(b, st)), ck(cudaEventSynchronize(b));
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a), cudaEventDestroy(b), cudaGraphExecDestroy(x), cudaGraphDestroy(g);
    return 1000. * ms / reps;
}
// KB kilobytes of straight code and next to no data: eight chains of products, 16 bytes each. Blocks before `first` return at once
template <int KB>
__global__ void k_filler(float b, float c, float* out, int first = 0) {
    if (int(blockIdx.x) < first) return;
    float a[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = float(threadIdx.x + k);
#pragma unroll
    for (int i = 0; i < KB * 8; ++i)
#pragma unroll
        for (int k = 0; k < 8; ++k) a[k] = __fmaf_rn(a[k], b, c);
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) s += a[k];
    if (s == 12345.f) *out = s;
}
// n numbers read by next to no code: what else is in the L2 goes
__global__ void k_reads(const float* p, int n, float* out) {
    float s = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) s += p[i];
    if (s == 12345.f) *out = s;
}
// the same 16 bytes at a time, as the weights are read, and as lines that the L2 may give up first (ds41_weights.cuh, FNX_DS41_WEIGHTS_ONCE)
__global__ void k_reads16(const float* p, int n, float* out, bool once) {
    int s = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n / 4; i += gridDim.x * blockDim.x) {
        const int4 v = ds41::weight16<int4>(p + size_t(4) * i, once);
        s += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (s == 0x7fffff01) *out = 1.f;
}
// the SM a block runs on
__global__ void k_where(int* out) {
    int sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    if (!threadIdx.x) out[blockIdx.x] = sm;
}
constexpr int ROWS = 16, HEADS = 16, LAYERS = 12;
// Do a launch's first blocks go to the same SMs every time? An SM keeps its own code: launches of a few blocks that always meet on the same ones push each other's out there
void where() {
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    constexpr int GRIDS[] = {1, 1, 2, 3, 6, 16, 80, 160, 3, 1}, ALL = 10, MOST = 160;
    Buf<int> at(size_t(ALL) * MOST);
    for (int again = 0; again < 2; ++again) {
        (void) graph_us(st, 1, [&] { for (int i = 0; i < ALL; ++i) k_where<<<GRIDS[i], 256, 0, st>>>(at.p + size_t(i) * MOST); });
        std::vector<int> v(at.n);
        ck(cudaMemcpy(v.data(), at.p, v.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < ALL; ++i) {
            std::printf("  a launch of %3d blocks, on SMs", GRIDS[i]);
            for (int b = 0; b < GRIDS[i] && b < 20; ++b) std::printf(" %d", v[size_t(i) * MOST + b]);
            std::printf("\n");
        }
    }
    ck(cudaStreamDestroy(st));
}
void run() {
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    da::init(), da::set_fast(true), da::set_mma(true);
    const size_t R16 = ROWS;
    Buf<float> R(R16 * D, 1.f), mix(R16 * ds41::HC_MIX, .3f), y(R16 * N, .1f), fn(size_t(ds41::HC_MIX) * D, .02f), scale(3, 1.f), base(ds41::HC_MIX, .5f), norm(N, .2f), x(R16 * N, 1.f), td(R16 * N / 32);
    Buf<float> scratch(ds41::hc_scratch_floats(ROWS)), W(size_t(NEXP) * N, .03f), bias(NEXP, .3f), logits(R16 * NEXP), topw(R16 * TOPK);
    Buf<char> xq(R16 * ds41::Q8_ROW);
    Buf<int8_t> tq(R16 * N);
    Buf<unsigned> err(1), gmask(ROWS), counter(1);
    Buf<int> topi(R16 * TOPK), njobs(1), ncpu(1);
    Buf<Job> jobs(R16 * TOPK);
    ds41::hc_prepare(scratch.p);
    // the attention of a layer that has the window alone, by the separate kernels
    Buf<float> qr(R16 * 1280, 1.f), qnorm(1280, 1.f), kv(R16 * 512, 1.f), knorm(512, 1.f), q(R16 * HEADS * 512, .3f), sinks(HEADS, 1.f), part(da::part_floats(ROWS, HEADS / 8)), att(R16 * HEADS * 512), ad(R16 * HEADS * 16);
    Buf<int8_t> aq(R16 * HEADS * 512);
    Buf<da::Window> ring(256);
    Buf<da::Row> rows(ROWS);
    {
        std::vector<da::Row> r;
        for (int t = 0; t < ROWS; ++t) r.push_back({3000 + t, ring.p, nullptr, nullptr, nullptr, nullptr});
        ck(cudaMemcpy(rows.p, r.data(), r.size() * sizeof(da::Row), cudaMemcpyHostToDevice)), ck(cudaDeviceSynchronize());
    }
    for (const int T : {1, 6}) {
        bool small = false;   // the boundary's 20 rounds as a loop (FNX_DS41_SMALL_CODE)
        const std::pair<const char*, std::function<void()>> steps[] = {
            {"boundary", [&] { ds41::hc_boundary(R.p, mix.p, {y.p, N}, {fn.p, scale.p, base.p}, {norm.p, x.p, xq.p, tq.p, td.p}, nullptr, scratch.p, err.p, T, 1e-5f, 1e-8f, st, small); }},
            {"norms and stores", [&] { da::rms(qr.p, qnorm.p, 1280, T, 1e-5f, st), ds41::quantize_rows(qr.p, 1280, 1280, nullptr, aq.p, ad.p, T, st), da::rms(kv.p, knorm.p, 512, T, 1e-5f, st), da::window_store(kv.p, rows.p, 256, T, false, st); }},
            {"attention", [&] { da::rope(q.p, rows.p, 512, HEADS, T, false, false, st), da::attention(q.p, sinks.p, rows.p, 256, 0, nullptr, part.p, att.p, HEADS / 8, T, st), da::output_input(att.p, rows.p, HEADS / 8, T, false, st); }},
            {"quantize", [&] { ds41::quantize_rows(att.p, HEADS * 512, HEADS * 512, nullptr, aq.p, ad.p, T, st); }},
            {"router", [&] { ds41::route({W.p, bias.p, 1.5f, nullptr}, x.p, {logits.p, topi.p, topw.p, jobs.p, njobs.p, gmask.p, ncpu.p, counter.p}, nullptr, T, st); }},
        };
        double alone = 0;
        std::string line;
        for (const auto& s : steps) {
            const double us = graph_us(st, 12, [&] { for (int l = 0; l < LAYERS; ++l) s.second(); }) / LAYERS;
            alone += us;
            char t[80];
            std::snprintf(t, sizeof t, "%s %.1f, ", s.first, us);
            line += t;
        }
        const double all = graph_us(st, 12, [&] { for (int l = 0; l < LAYERS; ++l) for (const auto& s : steps) s.second(); }) / LAYERS;
        std::printf("  T=%d, us in a loop of its own: %stogether %.1f; one after the other, as in a layer: %.1f\n", T, line.c_str(), alone, all);
        // and which of them pays: each behind the router (50 KB of code and 7.9 MB of weights) in every other place
        const double router = graph_us(st, 12, [&] { for (int l = 0; l < LAYERS; ++l) steps[4].second(); }) / LAYERS;
        line.clear();
        for (int i = 0; i < 4; ++i) {
            const double us = graph_us(st, 12, [&] { for (int l = 0; l < LAYERS; ++l) steps[i].second(), steps[4].second(); }) / LAYERS - router;
            char t[80];
            std::snprintf(t, sizeof t, "%s %.1f%s", steps[i].first, us, i < 3 ? ", " : "");
            line += t;
        }
        std::printf("  T=%d, us each behind a router, the router's own taken off: %s\n", T, line.c_str());
        small = true;
        const double loop = graph_us(st, 12, [&] { for (int l = 0; l < LAYERS; ++l) steps[0].second(); }) / LAYERS, behind = graph_us(st, 12, [&] { for (int l = 0; l < LAYERS; ++l) steps[0].second(), steps[4].second(); }) / LAYERS - router;
        Buf<float> soft(R16 * NEXP);
        const auto compact = [&] { ds41::route({W.p, bias.p, 1.5f, nullptr}, x.p, {logits.p, topi.p, topw.p, jobs.p, njobs.p, gmask.p, ncpu.p, counter.p, soft.p}, nullptr, T, st); };
        const double alone2 = graph_us(st, 12, [&] { for (int l = 0; l < LAYERS; ++l) compact(); }) / LAYERS;
        const double all2 = graph_us(st, 12, [&] { for (int l = 0; l < LAYERS; ++l) { for (int i = 0; i < 4; ++i) steps[i].second(); compact(); } }) / LAYERS;
        // how much code may pass before the next launch of a boundary finds its own gone: at once at some length, or little by little
        for (const int reads : {0, 1, 2, 3}) {
            line.clear();
            const auto behind_code = [&](auto filler) {
                const auto between = [&] {
                    filler();
                    if (reads == 1) k_reads<<<640, 256, 0, st>>>(W.p, NEXP * N, logits.p);
                    if (reads == 2 || reads == 3) k_reads16<<<640, 256, 0, st>>>(W.p, NEXP * N, logits.p, reads == 3);
                };
                const double both = graph_us(st, 12, [&] { for (int l = 0; l < LAYERS; ++l) steps[0].second(), between(); }), only = graph_us(st, 12, [&] { for (int l = 0; l < LAYERS; ++l) between(); });
                char t[40];
                std::snprintf(t, sizeof t, " %.1f", (both - only) / LAYERS);
                line += t;
            };
            behind_code([&] { k_filler<1><<<160, 32, 0, st>>>(1.0001f, .001f, logits.p); }), behind_code([&] { k_filler<16><<<160, 32, 0, st>>>(1.0001f, .001f, logits.p); });
            behind_code([&] { k_filler<32><<<160, 32, 0, st>>>(1.0001f, .001f, logits.p); }), behind_code([&] { k_filler<64><<<160, 32, 0, st>>>(1.0001f, .001f, logits.p); });
            behind_code([&] { k_filler<96><<<160, 32, 0, st>>>(1.0001f, .001f, logits.p); }), behind_code([&] { k_filler<128><<<160, 32, 0, st>>>(1.0001f, .001f, logits.p); });
            std::printf("  T=%d, the compact boundary behind 1, 16, 32, 64, 96 and 128 KB of other code%s, us:%s\n", T, reads == 0 ? "" : reads == 1 ? " and 7.9 MB of reads" : reads == 2 ? " and 7.9 MB of 16-byte reads" : " and 7.9 MB of them read once (.cs)", line.c_str());
        }
        // the same code in six blocks only: on the SMs that the boundary's own first blocks run on, one of which makes the mixing numbers, or on others
        {
            const auto beside = [&](int first) {
                const auto few = [&] { k_filler<96><<<first + 6, 32, 0, st>>>(1.0001f, .001f, logits.p, first), k_reads<<<640, 256, 0, st>>>(W.p, NEXP * N, logits.p); };
                const double both = graph_us(st, 12, [&] { for (int l = 0; l < LAYERS; ++l) steps[0].second(), few(); }), only = graph_us(st, 12, [&] { for (int l = 0; l < LAYERS; ++l) few(); });
                return (both - only) / LAYERS;
            };
            const auto alone_us = [&](int first) { return graph_us(st, 12, [&] { for (int l = 0; l < LAYERS; ++l) k_filler<1><<<first + 6, 32, 0, st>>>(1.0001f, .001f, logits.p, first); }) / LAYERS; };
            std::printf("  T=%d, the compact boundary behind 96 KB of other code in six blocks and 7.9 MB of reads, us: from the first block on %.1f, from block 20 %.1f, from 40 %.1f, from 60 %.1f; six blocks of "
                        "nothing take %.1f, behind 40 that return at once %.1f\n", T, beside(0), beside(20), beside(40), beside(60), alone_us(0), alone_us(40));
        }
        std::printf("  T=%d, the boundary's 20 rounds as a loop: %.1f us in a loop of its own, %.1f behind a router; the compact router alone %.1f; the sequence with both %.1f\n", T, loop, behind, alone2, all2);
    }
    ck(cudaStreamDestroy(st));
}
}  // namespace
int main() {
    try {
        where();
        run();
        std::printf("ds41_code_test: ok\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("ds41_code_test: FAILED: %s\n", e.what());
        return 1;
    }
}
