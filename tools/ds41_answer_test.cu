// The CPU pool's answer on its way to a stage's cards, without a model: tier::wait_add as the engine launches it, on two or four visible cards of one socket at the same time. The answer in its two parts, as
// the pool's two sockets make them, and in one, added up by the pool (FNX_DS41_ANSWER_SUM): then the second part's place holds other numbers, and nobody may read them.
//   1. every row bit for bit: (x + part 0) + part 1, or x + (part 0 + part 1). Three layers behind each other over one buffer, a row without a cold expert, a layer without any, a card whose own sum comes
//      200 us after the answer, whole rows and each card its own columns alone (the shared layers, FNX_DS41_SHARE); and an abort is seen
//   2. us from the number to the last column on the last card, at 1, 3, 6 and 10 rows
#include "../src/cpu_mailbox.hpp"
#include "../src/model.hpp"
#include "../src/tier_kernels.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
using namespace fnx;
namespace {
constexpr int LAYERS = 3, SLOTS = 64;
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
__device__ __forceinline__ unsigned long long card_ns() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void k_sum(const float* x, float* out, int T, float plus, unsigned wait_us) {   // what the card has of the layer already
    for (const unsigned long long t0 = card_ns(); card_ns() - t0 < wait_us * 1000ull;);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < T * N; i += gridDim.x * 256) out[i] = x[i] + plus;
}
float value(int l, int p, int t, int j, int tag) { return float((j * 7 + t * 131 + (tag * LAYERS + l) * 29 + p * 517) % 4093 - 2046) * (p ? .0017f : .0031f); }

struct Card {
    float *x = nullptr, *out = nullptr, *kept = nullptr;
    int *ctl = nullptr, *nent = nullptr;
    unsigned* err = nullptr;
    cudaStream_t st = nullptr;
};
struct Mailbox {
    cpu::MbLayout L;
    void* base = nullptr;
    Mailbox() {
        L.k_in = N, L.n_out = N, L.parts = 2, L.max_ent = 192, L.slots = SLOTS;
        ck(cudaHostAlloc(&base, L.bytes(), cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(base, 0, L.bytes());
    }
    ~Mailbox() { cudaFreeHost(base); }
};
struct Test {
    std::vector<Card> c;
    std::vector<float> x;
    Mailbox m;
    int tag = 0;
    long rows = 0;

    tier::CallDev call(int k, int l, int parts) const {
        tier::CallDev d;
        d.box = m.base, d.L = m.L, d.ctl = c[size_t(k)].ctl, d.call = l, d.layer = l, d.nent = c[size_t(k)].nent + l, d.parts = parts == 1 ? 1 : 0;
        return d;
    }
    void begin(int k, const int* nent) const {   // a window's tag, and which layers ask (all if null)
        const int ctl[2] = {0, tag}, all[LAYERS] = {1, 1, 1};
        ck(cudaSetDevice(k)), ck(cudaMemcpy(c[size_t(k)].ctl, ctl, 8, cudaMemcpyHostToDevice)), ck(cudaMemcpy(c[size_t(k)].nent, nent ? nent : all, sizeof all, cudaMemcpyHostToDevice)), ck(cudaDeviceSynchronize());
    }
    cpu::MbRespHead* write(int l, int T, int parts, uint32_t mask) {
        cpu::MbRespHead* a = m.L.resp(m.base, m.L.slot_of(tier::call_seq(uint32_t(tag), l)));
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < N; ++j) {
                const float v0 = value(l, 0, t, j, tag), v1 = value(l, 1, t, j, tag);
                m.L.part(a, 0, t)[j] = parts == 1 ? v0 + v1 : v0, m.L.part(a, 1, t)[j] = parts == 1 ? 1e9f : v1;
            }
        a->rows = mask, a->err = cpu::MB_ERR_LIMIT;
        return a;
    }
    // late: a card whose own sum comes after the answer; empty: a layer that asks for nothing. -1: none
    void window(bool own, int parts, int T, int late, int empty, bool abort) {
        const int n = int(c.size()), columns = N / n, nent[LAYERS] = {empty != 0, empty != 1, empty != 2};
        const uint32_t mask = T > 2 ? ~2u : ~0u;   // (row 1 has nothing from the CPU)
        ++tag;
        for (int k = 0; k < n; ++k) {
            const Card& d = c[size_t(k)];
            begin(k, nent);
            for (int l = 0; l < LAYERS; ++l) {
                k_sum<<<20, 256, 0, d.st>>>(d.x, d.out, T, float(l), late == k ? 200u : 0u);
                tier::wait_add(call(k, l, parts), T, d.out, N, d.err, 2000000000ull, d.st, own ? k * columns : 0, own ? columns : 0);
                ck(cudaGetLastError()), ck(cudaMemcpyAsync(d.kept + size_t(l) * cpu::MB_ROWS * N, d.out, size_t(T) * N * 4, cudaMemcpyDeviceToDevice, d.st));
            }
        }
        for (int l = 0; l < LAYERS; ++l) {
            if (l == empty) continue;
            const uint32_t seq = tier::call_seq(uint32_t(tag), l);
            __atomic_store_n(&write(l, T, parts, mask)->seq, abort && l == 1 ? seq ^ cpu::MB_ABORT : seq, __ATOMIC_RELEASE);
        }
        const std::string what = std::string(own ? "its own columns" : "whole rows") + ", " + std::to_string(parts) + " parts, T=" + std::to_string(T) + ", card " + std::to_string(late) + " late: card ";
        for (int k = 0; k < n; ++k) {
            const Card& d = c[size_t(k)];
            unsigned err = 0;
            ck(cudaSetDevice(k)), ck(cudaStreamSynchronize(d.st)), ck(cudaMemcpy(&err, d.err, 4, cudaMemcpyDeviceToHost));
            if (abort ? !(err & unsigned(tier::ERR_ABORT)) : err != 0) throw std::runtime_error(what + std::to_string(k) + " flagged " + std::to_string(err));
            if (abort) continue;
            std::vector<float> got(size_t(LAYERS) * cpu::MB_ROWS * N);
            ck(cudaMemcpy(got.data(), d.kept, got.size() * 4, cudaMemcpyDeviceToHost));
            for (int l = 0; l < LAYERS; ++l)
                for (int t = 0; t < T; ++t, ++rows)
                    for (int j = 0; j < N; ++j) {
                        const float mine = x[size_t(t) * N + size_t(j)] + float(l), v0 = value(l, 0, t, j, tag), v1 = value(l, 1, t, j, tag);
                        const bool none = l == empty || !(mask >> t & 1u) || (own && j / columns != k);
                        const float want = none ? mine : parts == 1 ? mine + (v0 + v1) : (mine + v0) + v1, is = got[(size_t(l) * cpu::MB_ROWS + size_t(t)) * N + size_t(j)];
                        if (std::memcmp(&want, &is, 4)) throw std::runtime_error(what + std::to_string(k) + ", layer " + std::to_string(l) + ", row " + std::to_string(t) + ", column " + std::to_string(j) + ": " + std::to_string(is) + ", not " + std::to_string(want));
                    }
        }
    }
    double us(int parts, int T) {   // median of 40: every card stands at the number, then it comes
        std::vector<double> took;
        for (int rep = 0; rep < 44; ++rep) {
            ++tag;
            cpu::MbRespHead* a = write(0, T, parts, ~0u);
            for (int k = 0; k < int(c.size()); ++k) begin(k, nullptr);
            for (int k = 0; k < int(c.size()); ++k) ck(cudaSetDevice(k)), tier::wait_add(call(k, 0, parts), T, c[size_t(k)].out, N, c[size_t(k)].err, 2000000000ull, c[size_t(k)].st), ck(cudaGetLastError());
            for (const double t0 = now_us(); now_us() - t0 < 60;);
            const double t0 = now_us();
            __atomic_store_n(&a->seq, tier::call_seq(uint32_t(tag), 0), __ATOMIC_RELEASE);
            for (const Card& d : c) while (cudaStreamQuery(d.st) == cudaErrorNotReady);   // (the end of a launch included, the same for both)
            if (rep >= 4) took.push_back(now_us() - t0);
        }
        std::nth_element(took.begin(), took.begin() + 20, took.end());
        return took[20];
    }
    void run() {
        int n = 0;
        ck(cudaGetDeviceCount(&n));
        if (n != 2 && n != 4) throw std::runtime_error("two or four visible cards of one socket");
        for (size_t i = 0; i < size_t(cpu::MB_ROWS) * N; ++i) x.push_back(float((i * 48271) % 9973) * .0007f - 3.f);
        c.resize(size_t(n));
        for (int k = 0; k < n; ++k) {
            Card& d = c[size_t(k)];
            ck(cudaSetDevice(k)), ck(cudaMalloc(&d.x, x.size() * 4)), ck(cudaMalloc(&d.out, x.size() * 4)), ck(cudaMalloc(&d.kept, x.size() * 4 * LAYERS)), ck(cudaMalloc(&d.ctl, 8)), ck(cudaMalloc(&d.nent, 4 * LAYERS)), ck(cudaMalloc(&d.err, 4));
            ck(cudaMemcpy(d.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice)), ck(cudaMemset(d.err, 0, 4)), ck(cudaMemset(d.out, 0, x.size() * 4)), ck(cudaDeviceSynchronize());
            ck(cudaStreamCreateWithFlags(&d.st, cudaStreamNonBlocking));
        }
        for (const bool own : {false, true})
            for (const int parts : {2, 1})
                for (const int T : {1, 2, 3, 6, 10, cpu::MB_ROWS})
                    for (int late = -1; late < n; ++late) window(own, parts, T, late, late < 0 ? -1 : late % LAYERS, false);
        std::printf("%d cards: %ld rows as they should be\n  us from the number to the last card's end  %8s %8s\n", n, rows, "2 parts", "1 part");
        for (const int T : {1, 3, 6, 10}) { const double two = us(2, T), one = us(1, T); std::printf("  T=%-2d %46.1f %8.1f\n", T, two, one); }
        window(false, 1, 6, -1, -1, true);   // (the last: it leaves the cards flagged)
        std::printf("ds41_answer_test: PASS (%ld rows, and an abort is seen)\n", rows);
    }
};
}  // namespace
int main() {
    try {
        Test().run();
        return 0;
    } catch (const std::exception& e) {
        std::printf("ds41_answer_test: FAILED: %s\n", e.what());
        return 1;
    }
}
